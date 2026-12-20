// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <atomic>
#include <bit>
#include <bitset>
#include <cctype>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <iterator>
#include <mutex>
#include <set>
#include <string>
#include <string_view>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>

#include <dlfcn.h>
#include <execinfo.h>

#include <boost/container/small_vector.hpp>
#include <fmt/ranges.h>

#include "common/alignment.h"
#include "common/nx2_host_fault.h"
#include "common/literals.h"
#include "common/logging.h"
#include "common/nx2_direct_hook.h"
#include "common/scope_exit.h"
#include "common/scratch_buffer.h"
#include "common/settings.h"
#include "core/core.h"
#include "shader_recompiler/exception.h"
#include "shader_recompiler/shader_info.h"
#include "video_core/control/channel_state.h"
#include "video_core/draw_prep.h"
#include "video_core/engines/engine_upload.h"
#include "video_core/engines/fermi_2d.h"
#include "video_core/engines/kepler_compute.h"
#include "video_core/engines/maxwell_3d.h"
#include "video_core/engines/maxwell_dma.h"
#include "video_core/gpu_split.h"
#include "video_core/memory_manager.h"
#include "video_core/nx2.h"
#include "video_core/shader_environment.h"
#include "video_core/nx2_coh.h"
#include "video_core/nx2_direct.h"
#include "video_core/nx2_gpu_census.h"
#include "video_core/nx2_inline_stats.h"
#include "video_core/nx2_perf_counters.h"
#include "video_core/nx2_profile.h"
#include "video_core/nx2_prov.h"

namespace VideoCommon {

using namespace Common::Literals;
using Tegra::Engines::KeplerCompute;
using Tegra::Engines::Maxwell3D;
using Tegra::Engines::MaxwellDMA;
using Counter = Nx2Perf::Counter;

PrepMode GetPrepMode() {
    static const PrepMode mode = [] {
        // Unset or empty: worker, the shipped and measured mode (and what PGO trains). Mode
        // names in any case.
        const char* value = std::getenv("EDEN_NX2_PREP");
        if (value == nullptr || value[0] == '\0') {
            return PrepMode::Worker;
        }
        const std::string_view text{value};
        const auto is = [text](std::string_view name) {
            return std::ranges::equal(text, name, [](char a, char b) {
                return std::tolower(static_cast<unsigned char>(a)) == b;
            });
        };
        if (is("verify")) {
            return PrepMode::Verify;
        }
        if (!is("worker")) {
            LOG_ERROR(HW_GPU, "EDEN_NX2_PREP={}: not verify or worker; draw prep stays worker",
                      text);
        }
        return PrepMode::Worker;
    }();
    return mode;
}

namespace {

/// The host's own counter (mach_absolute_time on Apple), cheaper than steady_clock.
u64 NowNs() {
    return Nx2Profile::Now();
}

u64 Mix(u64 hash, u64 value) {
    hash ^= value + 0x9E3779B97F4A7C15ULL + (hash << 6) + (hash >> 2);
    return hash * 0xBF58476D1CE4E5B9ULL;
}

/// Packets the ledger window spans (verify, run inline: as if a back thread lagged this far;
/// worker: the ring entries the front may run ahead, GpuSplit::SetLagCap, which bounds the ledger scans).
/// EDEN_NX2_PREP_LAG, default 256 (worker 1024).
u32 LagPackets() {
    static const u32 lag = [] {
        const char* value = std::getenv("EDEN_NX2_PREP_LAG");
        const u32 fallback = GetPrepMode() == PrepMode::Worker ? 1024U : 256U;
        const u32 parsed =
            value != nullptr ? static_cast<u32>(std::strtoul(value, nullptr, 10)) : fallback;
        return std::clamp<u32>(parsed, 1, 4096);
    }();
    return lag;
}

bool VerifyOn() {
    return GetPrepMode() == PrepMode::Verify;
}

/// BackCall / UrgentCall types (their perf counters).
constexpr u32 Site(Counter counter) {
    return static_cast<u32>(counter);
}
constexpr u32 SiteFlush = Site(Counter::PrepBackcallFlush);
constexpr u32 SiteUrgentFlush = Site(Counter::PrepUrgentFlush);
constexpr u32 SiteUrgentMustFlush = Site(Counter::PrepUrgentMustFlush);
constexpr u32 SiteReleaseFences = Site(Counter::PrepUrgentReleaseFences);
constexpr u32 SiteSemRelease = Site(Counter::PrepUrgentSemRelease);
constexpr u32 SiteQueryWait = Site(Counter::PrepUrgentQueryWait);
constexpr u32 SiteNativeRead = Site(Counter::PrepUrgentNativeRead);
constexpr u32 SiteNativeCan = Site(Counter::PrepBackcallNativeCan);
constexpr u32 SiteNativeCapture = Site(Counter::PrepBackcallNativeCapture);
constexpr u32 SiteCondRender = Site(Counter::PrepBackcallCondRender);
constexpr u32 SiteTfb = Site(Counter::PrepBackcallTfb);
constexpr u32 SiteSurfaceCopy = Site(Counter::PrepBackcallSurfaceCopy);
constexpr u32 SiteInvalidate = Site(Counter::PrepBackcallInvalidate);
constexpr u32 SiteOwner = Site(Counter::PrepBackcallOwner);

/// The wait-time counter of a call type (its site), or Count.
constexpr Counter WaitCounter(u32 site) {
    const auto offset = [site](Counter first, Counter last, Counter first_ns) {
        return site >= Site(first) && site <= Site(last)
                   ? static_cast<Counter>(Site(first_ns) + site - Site(first))
                   : Counter::Count;
    };
    if (const Counter c = offset(Counter::PrepUrgentNativeRead, Counter::PrepUrgentSemRelease,
                                 Counter::PrepUrgentNativeReadNs);
        c != Counter::Count) {
        return c;
    }
    if (const Counter c = offset(Counter::PrepBackcallNativeCan, Counter::PrepBackcallOther,
                                 Counter::PrepBackcallNativeCanNs);
        c != Counter::Count) {
        return c;
    }
    return offset(Counter::PrepBackcallCondRender, Counter::PrepBackcallOwner,
                  Counter::PrepBackcallCondRenderNs);
}
static_assert(WaitCounter(Site(Counter::PrepUrgentSemRelease)) == Counter::PrepUrgentSemReleaseNs);
static_assert(WaitCounter(Site(Counter::PrepUrgentMustFlush)) == Counter::PrepUrgentMustFlushNs);
static_assert(WaitCounter(Site(Counter::PrepBackcallOther)) == Counter::PrepBackcallOtherNs);
static_assert(WaitCounter(Site(Counter::PrepBackcallOwner)) == Counter::PrepBackcallOwnerNs);

/// MustFlush query counters and log names by caller (PrepCaller).
constexpr std::array<Counter, static_cast<size_t>(PrepCaller::Count)> caller_counters{
    Counter::PrepMfByOther,   Counter::PrepMfByNativeParams, Counter::PrepMfByMacroParams,
    Counter::PrepMfByStreamParams, Counter::PrepMfByEntry, Counter::PrepMfByMme,
    Counter::PrepMfByQmd,     Counter::PrepMfBySem,          Counter::PrepMfByCond,
};
constexpr std::array<const char*, static_cast<size_t>(PrepCaller::Count)> caller_names{
    "other", "native_params", "macro_params", "stream_params", "entry", "mme", "qmd", "sem", "cond",
};

/// FrontDirty's trace bits (the query log); the direct reasons (DirectQuiet*) from bit 8 on.
constexpr u32 TraceSummary = 1;
constexpr u32 TraceOutside = 2;
constexpr u32 TraceLockMiss = 4;
constexpr u32 TraceBufferDirty = 8;
constexpr u32 TraceCoarse = 16;
constexpr u32 TraceDirect = 32;
constexpr u32 TraceDirectPending = 64;
constexpr u32 TraceDirectUnsure = 128;
constexpr u32 TraceDirectShift = 8;

/// The worker's drain counter for a front read.
u32 DrainReason(PrepRead kind) {
    switch (kind) {
    case PrepRead::Gpfifo:
        return static_cast<u32>(Counter::PrepDrainGpfifo);
    case PrepRead::Sem:
        return static_cast<u32>(Counter::PrepDrainSem);
    case PrepRead::Mme:
        return static_cast<u32>(Counter::PrepDrainMme);
    case PrepRead::Qmd:
        return static_cast<u32>(Counter::PrepDrainQmd);
    default:
        return static_cast<u32>(Counter::PrepDrainOther);
    }
}

/// prep_capture_ns / prep_apply_ns (perf on): EDEN_NX2_PREP_TIMING=1 times every packet, else one
/// of 64, counted 64 times (a clock read per packet cost more than the packets). ~0: not timed.
u32 TimingMask() {
    static const u32 mask = [] {
        if (!Nx2Perf::enabled) {
            return ~0U;
        }
        const char* value = std::getenv("EDEN_NX2_PREP_TIMING");
        return value != nullptr && value[0] == '1' ? 0U : 63U;
    }();
    return mask;
}

/// EDEN_NX2_BURN_BACK_NS / EDEN_NX2_BURN_FRONT_NS (stage-slack diagnostic): busy-spins a fixed
/// time per draw packet (Draw, DrawIndirect, DrawTexture), on the back when it runs one (after its
/// call, inside the packet's timed span), on the front when Emit sends one (before it is built).
/// `N`: N ns always; `ab:N`: N ns in A/B phase 1 only; unset or 0: off. Counted in
/// prep_burn_back_n / prep_burn_front_n.
struct Burn {
    u64 ns;
    bool ab;
};

Burn ParseBurn(const char* name) {
    const char* const text = std::getenv(name);
    if (text == nullptr) {
        return {};
    }
    const bool ab = std::strncmp(text, "ab:", 3) == 0;
    return {std::strtoull(ab ? text + 3 : text, nullptr, 10), ab};
}

const Burn burn_back = ParseBurn("EDEN_NX2_BURN_BACK_NS");
const Burn burn_front = ParseBurn("EDEN_NX2_BURN_FRONT_NS");

void BurnDraw(const Burn& burn, bool draw, Counter counter) {
    if (burn.ns == 0 || !draw ||
        (burn.ab && Nx2Perf::ab_phase.load(std::memory_order_relaxed) == 0)) [[likely]] {
        return;
    }
    const u64 end = NowNs() + burn.ns;
    while (NowNs() < end) {
    }
    Nx2Perf::Add(counter);
}

/// The front's per-packet and per-read counts, added to the (atomic) perf counters in batches.
struct FrontCounts {
    u64 packets;
    u64 bytes;
    u64 store_records;
    u64 wildcard_packets;
    u64 front_reads;
    u64 forwarded_reads;
    u64 release_forwards;
} front_counts{};

void FlushFrontCounts() {
    auto& c = front_counts;
    const std::array<std::pair<Counter, u64>, 7> counts{{
        {Counter::PrepPackets, c.packets},
        {Counter::PrepBytes, c.bytes},
        {Counter::PrepStoreRecords, c.store_records},
        {Counter::PrepWildcardPackets, c.wildcard_packets},
        {Counter::PrepFrontReads, c.front_reads},
        {Counter::PrepForwardedReads, c.forwarded_reads},
        {Counter::PrepReleaseForwards, c.release_forwards},
    }};
    for (const auto& [counter, amount] : counts) {
        if (amount != 0) {
            Nx2Perf::Add(counter, amount);
        }
    }
    c = {};
}

// ---- Verify bookkeeping (totals logged; the Nx2Perf counters only count in perf mode) ----

enum class Mismatch : u32 { Regs, Draw, Cbuf, Launch, Forward, MissedWrite, Count };
constexpr std::array<const char*, static_cast<size_t>(Mismatch::Count)> mismatch_names{
    "register", "draw state", "constant buffer binding", "compute launch", "store forwarding",
    "missed write",
};
constexpr std::array<Counter, static_cast<size_t>(Mismatch::Count)> mismatch_counters{
    Counter::PrepMismatchRegs,   Counter::PrepMismatchDraw,    Counter::PrepMismatchCbuf,
    Counter::PrepMismatchLaunch, Counter::PrepMismatchForward, Counter::PrepMissedHazard,
};
std::array<u64, static_cast<size_t>(Mismatch::Count)> mismatch_totals{};
u64 verify_checks{};

// ---- Failure latch (verify mismatches, worker oracle under-answers, back exceptions) ----

/// The first failure: logged once, prep_verify_failed reads 1 in every frame line from then on
/// (the harness fails the run), EDEN_NX2_PREP_VERIFY_FATAL=1 aborts.
/// A back exception that is a host graphics fault (device lost, out of memory) ends the session:
/// reported once, the frontend stops the game. The back thread goes on taking packets meanwhile
/// (the front and the guest wait for it); a packet that fails again is dropped as before.
/// Out of line and noexcept: LatchPrepFailure's callers are profiled.
[[gnu::noinline]] void HostFaultFromPrep(std::string_view what) noexcept {
    Common::HostFault::ReportText(what);
}

void LatchPrepFailure(std::string_view what) {
    HostFaultFromPrep(what);
    static std::atomic<bool> latched{};
    if (latched.exchange(true, std::memory_order_relaxed)) {
        return;
    }
    Nx2Perf::counters.values[static_cast<size_t>(Counter::PrepVerifyFailed)].store(
        1, std::memory_order_relaxed);
    LOG_ERROR(HW_GPU, "Draw prep FAILED (first failure, prep_verify_failed=1 from now on): {}",
              what);
    static const bool fatal = [] {
        const char* value = std::getenv("EDEN_NX2_PREP_VERIFY_FATAL");
        return value != nullptr && value[0] == '1';
    }();
    if (fatal) {
        std::fprintf(stderr, "Draw prep FAILED: %.*s (EDEN_NX2_PREP_VERIFY_FATAL)\n",
                     static_cast<int>(what.size()), what.data());
        std::fflush(stderr);
        std::abort();
    }
}

template <typename Describe>
void NoteMismatch(Mismatch kind, Describe&& describe) {
    const size_t index = static_cast<size_t>(kind);
    Nx2Perf::Add(mismatch_counters[index]);
    if (mismatch_totals[index]++ < 32) {
        std::string text = describe();
        LOG_ERROR(HW_GPU, "Draw prep verify: {} mismatch #{}: {}", mismatch_names[index],
                  mismatch_totals[index], text);
        LatchPrepFailure(fmt::format("verify {} mismatch: {}", mismatch_names[index], text));
    }
}

void ReportVerify() {
    if ((++verify_checks & 0xffff) != 0) {
        return;
    }
    LOG_INFO(HW_GPU,
             "Draw prep verify: {} packets checked; mismatches: registers {}, draw state {}, "
             "constant buffers {}, launch {}, forwarding {}; missed writes {}",
             verify_checks, mismatch_totals[0], mismatch_totals[1], mismatch_totals[2],
             mismatch_totals[3], mismatch_totals[4], mismatch_totals[5]);
}

// ---- Write signatures: what a program set may write (published by the back) ----

struct Signature {
    struct Slot {
        u8 stage;
        u8 cbuf_index;
        u32 cbuf_offset;
        // Table offsets use 22 bits. Tag a direct bank-17 slot here so the common guest
        // path still reads the offset pair together and only tests against ~0U.
        static constexpr u32 RootDirect = ~1U;
        u32 indirect_offset;
        u32 written_size;
        auto operator<=>(const Slot&) const = default;
    };
    bool wildcard{};
    /// BRX targets can differ across captures. A first shared translation or watched
    /// writer must reach Publish even if the storage slots themselves did not change.
    bool shared_native_compute{};
    bool watched{};
    /// Graphics: the stages whose storage bindings the pipeline sets (its Spec).
    u8 configured{};
    /// Graphics: the stages whose storage bindings the draw replaces (set, or emptied where the
    /// Spec has no program). The others keep the bindings an earlier draw made, written ones
    /// included (the buffer cache updates all five stages at every draw).
    u8 replaced{};
    /// Kept with a wildcard too: the stale bindings they leave are still known.
    std::vector<Slot> slots;
    bool operator==(const Signature&) const = default;
};

struct SignatureEntry {
    /// The session (shader_generation) it was made in.
    u64 generation{};
    bool present{};
    /// Not present: why the back did not publish it in this generation (PrepSigMiss).
    PrepSigMiss miss{};
    Signature signature;
    /// The programs it was made from (their tokens, at the key's GPU addresses), and a mapping
    /// generation since which no mapping change reached them.
    PrepProgramDeps deps;
    u64 mapping_gen{};
    /// Front copy: removal_seq when its programs were last found in place (skips the checks
    /// while neither that nor the mapping changed), and whether they were not (it stays so).
    u64 checked_removals{~0ULL};
    bool stale{};
    /// Front copy: stale only for the mapping history (its programs not marked), and
    /// signature_refresh when it was copied (an in-place refresh of the table's records since:
    /// a copy stale for the mapping is taken again).
    bool stale_mapping{};
    u64 refresh_seen{};
    /// Front copy: the first ledger record not looked at for queued writes over its programs.
    u64 ledger_from{};
};

std::mutex signature_mutex;
std::unordered_map<u64, SignatureEntry> signature_table;
/// Bumped whenever the table changes (the front's copy is refilled).
std::atomic<u64> signature_version{1};
/// Bumped when a record's mapping generation moves in place in the table (no version bump:
/// only the front's copies that found theirs stale for the mapping take it again).
std::atomic<u64> signature_refresh{0};
/// Bumped when a session ends (the signatures are the old session's).
std::atomic<u64> shader_generation{1};
/// Bumped when shader cache entries are marked for removal or removed (after their tokens are
/// set): front checks of the tokens are kept while it stays the same.
std::atomic<u64> removal_seq{0};
/// The clock of ProgramToken::registered_seq (PrepProgramRegistered), read by the front.
std::atomic<u64> program_seq{0};

/// The front's copy of the table (front thread only).
struct FrontSignatures {
    u64 version{};
    std::unordered_map<u64, SignatureEntry> entries;
} front_signatures;

/// Whether no program of `deps` was marked for removal, and no mapping change of `memory`
/// after `since` up to `now` reached their GPU ranges.
bool DepsInPlace(const PrepProgramDeps& deps, const Tegra::MemoryManager& memory, u64 since,
                 u64 now) {
    for (const PrepProgramDep& dep : deps) {
        if (dep.token == nullptr || dep.token->removed.load(std::memory_order_acquire)) {
            return false;
        }
    }
    return since == now || std::ranges::all_of(deps, [&](const PrepProgramDep& dep) {
               return memory.MappingUnchangedSince(since, now, dep.gpu, dep.token->size);
           });
}

/// Whether a queued write with known ranges, or a copy (over its bound; one without a bound may
/// write anywhere), may change a program of `entry` before the draw (draws' and dispatches'
/// wildcards are not: a shader store over program code is no pattern; counted).
bool DepsQueued(SignatureEntry& entry);

/// The signature for `key` in address space `memory`, or null (unknown: a wildcard; `miss`, if
/// set, gets why).
const SignatureEntry* LookupSignature(u64 key, const Tegra::MemoryManager& memory,
                                      PrepSigMiss* miss = nullptr) {
    const u64 version = signature_version.load(std::memory_order_acquire);
    if (front_signatures.version != version) {
        front_signatures.entries.clear();
        front_signatures.version = version;
    }
    auto it = front_signatures.entries.find(key);
    if (it == front_signatures.entries.end()) {
        SignatureEntry copy{};
        // Before the copy: an in-place refresh after it changes it.
        const u64 refresh = signature_refresh.load(std::memory_order_acquire);
        {
            std::scoped_lock lock{signature_mutex};
            if (const auto found = signature_table.find(key); found != signature_table.end()) {
                copy = found->second;
            }
        }
        copy.refresh_seen = refresh;
        it = front_signatures.entries.emplace(key, std::move(copy)).first;
    }
    SignatureEntry& entry = it->second;
    const bool current = entry.generation == shader_generation.load(std::memory_order_acquire);
    if (!entry.present || !current) {
        if (miss != nullptr) {
            *miss = current ? entry.miss : PrepSigMiss::Other;
        }
        return nullptr;
    }
    // Its programs are still the ones at the key's addresses: none written (marked), none
    // remapped, none under a queued write. Read before the tokens: a mark after it changes it.
    const u64 removals = removal_seq.load(std::memory_order_acquire);
    const u64 mapping = memory.MappingGeneration();
    if (entry.stale && entry.stale_mapping &&
        entry.refresh_seen != signature_refresh.load(std::memory_order_acquire)) {
        // The back moved records' mapping generations since: take the table's again.
        SignatureEntry copy{};
        const u64 refresh = signature_refresh.load(std::memory_order_acquire);
        {
            std::scoped_lock lock{signature_mutex};
            if (const auto found = signature_table.find(key); found != signature_table.end()) {
                copy = found->second;
            }
        }
        entry = std::move(copy);
        entry.refresh_seen = refresh;
        if (!entry.present || entry.generation != shader_generation.load(std::memory_order_acquire)) {
            if (miss != nullptr) {
                *miss = entry.present ? PrepSigMiss::Other : entry.miss;
            }
            return nullptr;
        }
    }
    if (!entry.stale && (entry.checked_removals != removals || entry.mapping_gen != mapping)) {
        entry.stale = !DepsInPlace(entry.deps, memory, entry.mapping_gen, mapping);
        if (entry.stale) {
            // Not marked (only the mapping check failed): a later in-place refresh may hold.
            entry.stale_mapping = std::ranges::none_of(entry.deps, [](const PrepProgramDep& dep) {
                return dep.token == nullptr || dep.token->removed.load(std::memory_order_acquire);
            });
        }
        entry.checked_removals = removals;
        entry.mapping_gen = mapping;
    }
    if (entry.stale || DepsQueued(entry)) {
        if (miss != nullptr) {
            *miss = PrepSigMiss::Stale;
        }
        return nullptr;
    }
    return &entry;
}

/// The back's own record of what it published, by key (back thread only): most draws repeat it.
std::unordered_map<u64, SignatureEntry> back_published;
/// ... and of the misses it noted (PrepGraphicsMissed), with their generation.
std::unordered_map<u64, std::pair<u64, PrepSigMiss>> back_missed;
/// A published record this many mapping changes behind is made again (the front checks it
/// against the last 256 changes).
constexpr u64 MappingSlack = 64;

/// back trim bit 2 (back thread only): by key, the inputs of the last graphics
/// publish when it changed nothing (Publish kept the record). The same inputs again, with the
/// session, the removal clock and the mapping generation unchanged, keep it again: Publish's
/// outcome depends on nothing else (the record, which every Publish of the key drops this for,
/// and its programs' tokens, which removal_seq covers).
struct KeptPublish {
    const Tegra::MemoryManager* memory;
    u64 generation;
    u64 removals;
    u64 mapping_now;
    u64 mapping_gen;
    Signature signature; ///< before Publish's merge
    PrepProgramDeps deps;
    /// Bit 4: what the signature was built from, when its infos are a pipeline's (`stable`): the
    /// same pointer then holds the same infos, so the same inputs build the same signature.
    const Shader::Info* infos;
    size_t num_infos;
    bool stable;
    bool wildcard; ///< The call's wildcard, or transform feedback on
    u8 configured;
    u8 replaced;
    /// EDEN_NX2_CS_PUBLISH_SKIP: the key's back_published record (a node: stable until
    /// PrepSessionReset, which clears both), whose tokens a skip checks for removal.
    const SignatureEntry* record{};
};
std::unordered_map<u64, KeptPublish> back_kept;

/// Whether the back's record for `key` holds for the programs in place now (`fresh`: and is
/// not to be made again for its age).
bool BackPublished(u64 key, const Tegra::MemoryManager& memory, bool fresh) {
    const auto it = back_published.find(key);
    const u64 now = memory.MappingGeneration();
    return it != back_published.end() &&
           it->second.generation == shader_generation.load(std::memory_order_acquire) &&
           (!fresh || now - it->second.mapping_gen <= MappingSlack) &&
           DepsInPlace(it->second.deps, memory, it->second.mapping_gen, now);
}

// Back thread only. Workgroup size and shared allocation select different pipelines but
// not different prep keys. Keep the old native program identity across those translations,
// including replacements that have no unbound pointers left to watch.
struct ComputeFamily {
    PrepProgramDep program;
    boost::container::small_vector<u64, 2> keys;
    bool watched{};
    bool aliased{};
};
std::unordered_map<u64, ComputeFamily> back_compute_families;

bool ObserveComputeFamily(const KeplerCompute& compute, const Tegra::MemoryManager& memory,
                          const PrepProgramDeps& deps, u64 key, bool watched) {
    // PrepComputeDeps supplies one live token and the code address on a successful lookup.
    if (deps.size() != 1 || !deps.front().token ||
        deps.front().token->removed.load(std::memory_order_acquire)) {
        return true;
    }
    const u64 id = Mix(Mix(Mix(0x636eULL, memory.GetID()), compute.regs.code_loc.Address()),
                       compute.launch_description.program_start);
    auto& family = back_compute_families[id];
    if (family.program != deps.front()) {
        family = ComputeFamily{deps.front(), {}};
    }
    if (family.aliased) {
        return true;
    }
    family.watched |= watched;
    if (std::ranges::find(family.keys, key) == family.keys.end()) {
        family.keys.push_back(key);
    }
    if (!family.watched || family.keys.size() == 1) {
        return false;
    }
    // Invalidate every skip, including the incoming key's, before publishing it normally.
    // Promote only still-live rows, never copy a retired record over a replacement or miss.
    family.aliased = true;
    const u64 generation = shader_generation.load(std::memory_order_acquire);
    const u64 now = memory.MappingGeneration();
    {
        std::scoped_lock lock{signature_mutex};
        for (const u64 member : family.keys) {
            back_kept.erase(member);
            const auto back = back_published.find(member);
            if (back == back_published.end()) {
                continue;
            }
            auto& row = back->second;
            if (!row.present || row.generation != generation || row.deps != deps ||
                !DepsInPlace(row.deps, memory, row.mapping_gen, now)) {
                continue;
            }
            row.signature.wildcard = true;
            if (const auto it = signature_table.find(member);
                it != signature_table.end() && it->second.present &&
                it->second.generation == generation && it->second.deps == deps &&
                it->second.mapping_gen == row.mapping_gen) {
                it->second.signature.wildcard = true;
            }
        }
    }
    signature_version.fetch_add(1, std::memory_order_acq_rel);
    return true;
}

/// Whether it kept the record as it was (changed nothing).
bool Publish(u64 key, const Tegra::MemoryManager& memory, Signature&& signature,
             const PrepProgramDeps& deps, u64 mapping_gen,
             const KeplerCompute* shared_compute = nullptr) {
    if (!back_kept.empty()) {
        back_kept.erase(key);
    }
    const u64 generation = shader_generation.load(std::memory_order_acquire);
    const u64 now = memory.MappingGeneration();
    SignatureEntry& mine = back_published[key];
    // Sticky while the programs the record was made from stay in place (a key's draws may take
    // different paths): once a key wrote outside its storage buffers it stays a wildcard, its
    // slots are the union, its configured and replaced stages the ones every draw set; it
    // depends on the programs of every path.
    const bool merge = mine.generation == generation && mine.present &&
                       DepsInPlace(mine.deps, memory, mine.mapping_gen, now);
    if (merge) {
        signature.wildcard |= mine.signature.wildcard;
        signature.shared_native_compute |= mine.signature.shared_native_compute;
        signature.watched |= mine.signature.watched;
        signature.configured &= mine.signature.configured;
        signature.replaced &= mine.signature.replaced;
        signature.slots.insert(signature.slots.end(), mine.signature.slots.begin(),
                               mine.signature.slots.end());
    }
    std::ranges::sort(signature.slots);
    const auto [first, last] = std::ranges::unique(signature.slots);
    signature.slots.erase(first, last);
    // The record's programs stay the same: the lookup's are among them.
    const bool same_deps = merge && std::ranges::all_of(deps, [&](const PrepProgramDep& dep) {
                               return std::ranges::find(mine.deps, dep) != mine.deps.end();
                           });
    // As of now when the lookup's programs are still in place (the record's were checked), else
    // as of the lookup (the front finds it stale).
    const u64 since =
        same_deps || DepsInPlace(deps, memory, mapping_gen, now) ? now : mapping_gen;
    if (mine.generation == generation && mine.present && mine.signature == signature &&
        (same_deps || (!merge && mine.deps == deps))) {
        // The same record but for `since`. Not in place: kept while `since` is the same (every
        // draw of the programs makes it again), else published again (in place again: the
        // front's copies may have found it stale).
        if (!merge && since == mine.mapping_gen) {
            return true;
        }
        if (merge) {
            // In place: kept while recent; else only its generation moves, in place in the
            // table (the front's copies check from theirs; a refill takes the new one).
            if (now - mine.mapping_gen <= MappingSlack) {
                return true;
            }
            mine.mapping_gen = since;
            std::scoped_lock lock{signature_mutex};
            if (const auto it = signature_table.find(key);
                it != signature_table.end() && it->second.present &&
                it->second.generation == generation) {
                it->second.mapping_gen = since;
                signature_refresh.fetch_add(1, std::memory_order_acq_rel);
                return false;
            }
            // A miss was noted over it: published again below.
        }
    }
    // A new key or first watch cannot take the unchanged-record return above. Keep the
    // family lookup off repeated dispatches, including when publish skips are disabled.
    if (shared_compute) {
        signature.wildcard |= ObserveComputeFamily(*shared_compute, memory, deps, key,
                                                   signature.watched);
    }
    if (!same_deps) {
        PrepProgramDeps merged = deps;
        if (merge) {
            for (const PrepProgramDep& dep : mine.deps) {
                if (std::ranges::find(merged, dep) == merged.end()) {
                    merged.push_back(dep);
                }
            }
        }
        mine.deps = std::move(merged);
    }
    mine.generation = generation;
    mine.present = true;
    mine.signature = std::move(signature);
    mine.mapping_gen = since;
    back_missed.erase(key);
    {
        std::scoped_lock lock{signature_mutex};
        signature_table[key] = mine;
    }
    signature_version.fetch_add(1, std::memory_order_acq_rel);
    return false;
}

/// The programs a draw uses as ShaderCache::RefreshStages reads them: func(program index, address).
template <typename Func>
void ForEachProgram(const Maxwell3D& maxwell3d, bool native, Func&& func) {
    using ShaderType = Maxwell3D::Regs::ShaderType;
    const auto& regs = maxwell3d.regs;
    const GPUVAddr base = regs.program_region.Address();
    const bool mesh = native && regs.IsMeshEnabled();
    for (size_t index = 0; index < Maxwell3D::Regs::MaxShaderProgram; ++index) {
        if (!regs.IsShaderConfigEnabled(index)) {
            continue;
        }
        const auto program = static_cast<ShaderType>(index);
        if ((program == ShaderType::Pixel && !regs.rasterize_enable) ||
            (mesh && program == ShaderType::Geometry)) {
            continue;
        }
        const auto& config = regs.pipelines[index];
        func(index, native ? (u64{config.reserved[0] & 0xff} << 32) | config.reserved[1]
                           : base + config.offset);
    }
}

/// Program addresses are per address space: its id is in the key.
u64 GraphicsKey(const Maxwell3D& maxwell3d, bool native) {
    const bool mesh = native && maxwell3d.regs.IsMeshEnabled();
    const size_t as_id = const_cast<Maxwell3D&>(maxwell3d).GetMemoryManager().GetID();
    u64 hash = Mix(Mix(native ? 0x6e6174ULL : 0x6c6567ULL, mesh ? 1 : 0), as_id);
    ForEachProgram(maxwell3d, native, [&hash](size_t index, GPUVAddr address) {
        hash = Mix(hash, (u64{index} << 56) ^ address);
    });
    return hash;
}

/// The pipeline stages (VertexA and VertexB are stage 0) that have a program.
u8 ProgramStages(const Maxwell3D& maxwell3d, bool native) {
    u8 stages = 0;
    ForEachProgram(maxwell3d, native, [&stages](size_t index, GPUVAddr) {
        stages |= static_cast<u8>(1U << (index == 0 ? 0 : index - 1));
    });
    return stages;
}

u64 ComputeKey(const KeplerCompute& kepler_compute, bool native, size_t as_id) {
    const auto& qmd = kepler_compute.launch_description;
    const u32 total = qmd.local_pos_alloc + qmd.local_crs_alloc;
    // Encode the decoded layout and mode in disjoint fields. Both lookup and publication
    // use these launch fields, never raw QMD words. Fold the address space into the seed.
    const u64 layout = native ? (u64{1} << 63) | (u64{qmd.local_crs_alloc.Value()} << 32) | total
                              : total;
    const u64 seed = (as_id + 1) * 0xBF58476D1CE4E5B9ULL;
    return Mix(Mix(seed ^ layout, kepler_compute.regs.code_loc.Address()), qmd.program_start);
}

/// Writes the front can't place: global memory stores the storage pass left untracked, and
/// texel buffers (buffer cache memory). Storage images are left out: their writes stay in the
/// texture cache, and every front read flushes the buffer cache only (as the hooks check).
bool WritesOutsideStorage(const Shader::Info& info) {
    const auto written = [](const auto& desc) { return desc.is_written; };
    return info.untracked_global_writes != 0 ||
           std::ranges::any_of(info.image_buffer_descriptors, written);
}

void AddSlots(Signature& signature, const Shader::Info& info, u8 stage) {
    for (const auto& desc : info.storage_buffers_descriptors) {
        if (desc.is_written) {
            const bool root_direct = desc.cbuf_index == Maxwell3D::RootTables::Bank &&
                                     desc.indirect_offset == ~0U;
            signature.slots.push_back({stage, static_cast<u8>(desc.cbuf_index), desc.cbuf_offset,
                                       root_direct ? Signature::Slot::RootDirect : desc.indirect_offset,
                                       desc.written_size});
        }
    }
}

// ---- The ledger: guest memory the queued packets write, and the stores' bytes ----

/// Release: a semaphore or report release with a known value, forwarded like a store; its bytes
/// are not compared with guest memory (the back may write them only once its fence signals).
enum class FootType : u8 { None, Store, Writer, Wildcard, Release };

/// What queued a ledger record (semaphore read hazards are counted by it, PrepSemHz*; inline
/// stores are known to leave their bytes without GPU writes in the buffer cache).
/// ReductionFenced: a reduction the back makes in a fence callback (its word not direct).
enum class Origin : u8 {
    Other, Gpu, Query, Payload, Fence, Reduction, Dma, Native, Inline, Cbuf, ReductionFenced,
};
constexpr std::array origin_names{"other", "gpu",    "query",  "payload", "fence",
                                  "reduction", "dma", "native", "inline", "cbuf",
                                  "reduction_fenced"};
static_assert(static_cast<u32>(Counter::PrepSemHzReductionFenced) -
                  static_cast<u32>(Counter::PrepSemHzOther) ==
              static_cast<u32>(Origin::ReductionFenced));

using AddrRange = std::pair<GPUVAddr, GPUVAddr>;

/// Device bytes under a GPU range: [begin, end), at `offset` in the GPU range.
struct Segment {
    DAddr begin;
    DAddr end;
    u64 offset;
};
using Segments = boost::container::small_vector<Segment, 4>;

Segments OneSegment(DAddr begin, DAddr end) {
    Segments segments;
    segments.push_back({begin, end, 0});
    return segments;
}
/// Device pieces a range is kept as; more are kept as their bounding range (not exact).
constexpr size_t MaxSegments = 8;

/// [addr, addr + size) of `memory` as the device pieces MaxContinuousRange gives one after the
/// other (its kept runs make a window into a pool mapped in pieces a few lookups), over unmapped
/// holes 4 KiB at a time. False: more pieces or hole steps than that (the caller walks).
bool ContinuousPieces(const Tegra::MemoryManager& memory, GPUVAddr addr, u64 size,
                      Segments& out) {
    constexpr u32 MaxHoleSteps = 16;
    u32 hole_steps = 0;
    const GPUVAddr end = addr + size;
    for (GPUVAddr at = addr; at < end;) {
        const u64 run = memory.MaxContinuousRange(at, end - at);
        if (run == 0) {
            // Unmapped (as the page walks see it): on at the next 4 KiB.
            if (++hole_steps > MaxHoleSteps) {
                return false;
            }
            at = (at | 0xfff) + 1;
            continue;
        }
        const auto device = memory.GpuToCpuAddress(at);
        if (!device) {
            return false;
        }
        const u64 offset = at - addr;
        if (!out.empty() && out.back().end == *device &&
            out.back().offset + (out.back().end - out.back().begin) == offset) {
            out.back().end += run;
        } else if (out.size() == MaxSegments) {
            return false;
        } else {
            out.push_back({*device, *device + run, offset});
        }
        at += run;
    }
    return true;
}

/// ToDevice's answers over more than one device piece, by address space and range: kept while
/// no page table change touched the range (a dispatch's storage windows, up to 64 MiB into pools
/// mapped in pieces, are the same dispatch after dispatch; the page walk was 18 % of the front).
struct DeviceAnswer {
    size_t owner; // MemoryManager::GetID() + 1, 0 when empty
    u64 generation;
    GPUVAddr addr;
    u64 size;
    bool exact;
    u8 count;
    std::array<Segment, MaxSegments> segments;
};
constexpr size_t DeviceAnswerCount = 64;
thread_local std::array<DeviceAnswer, DeviceAnswerCount> device_answers{};

/// The device ranges under [addr, addr + size) of `memory` (unmapped bytes have none). The
/// ledger is keyed by them: a writer and a reader of the same bytes through different GPU
/// addresses (aliases, other address spaces) meet. False: not exact (the bounding range of
/// more than MaxSegments pieces, offset ~0).
bool ToDevice(const Tegra::MemoryManager& memory, GPUVAddr addr, u64 size, Segments& out) {
    out.clear();
    if (size == 0) {
        return true;
    }
    if (const auto device = memory.GpuToCpuAddress(addr);
        device && ((addr & 0xfff) + size <= 0x1000 || memory.MaxContinuousRange(addr, size) >= size)) {
        out.push_back({*device, *device + size, 0});
        return true;
    }
    // Read before the walk: an answer kept for it was made from the tables as of then or later.
    const u64 generation = memory.MappingGeneration();
    const size_t owner = memory.GetID() + 1;
    DeviceAnswer& answer =
        device_answers[((addr >> 8) ^ (size * 0x9E3779B1ULL)) % DeviceAnswerCount];
    if (answer.owner == owner && answer.addr == addr && answer.size == size &&
        memory.MappingUnchangedSince(answer.generation, generation, addr, size)) {
        answer.generation = generation;
        out.assign(answer.segments.begin(), answer.segments.begin() + answer.count);
        Nx2Perf::Add(Counter::PrepDeviceKept);
        if (!answer.exact) {
            Nx2Perf::Add(Counter::PrepDeviceBounded);
        }
        return answer.exact;
    }
    bool exact = true;
    if (ContinuousPieces(memory, addr, size, out)) {
        Nx2Perf::Add(Counter::PrepDevicePieces);
    } else {
        out.clear();
        Nx2Perf::Add(Counter::PrepDeviceWalks);
        for (const auto& [part, bytes] : memory.GetSubmappedRange(addr, size)) {
            const auto device = memory.GpuToCpuAddress(part);
            if (!device || bytes == 0) {
                continue;
            }
            const u64 offset = part - addr;
            if (!out.empty() && out.back().end == *device &&
                out.back().offset + (out.back().end - out.back().begin) == offset) {
                out.back().end += bytes;
                continue;
            }
            out.push_back({*device, *device + bytes, offset});
        }
        if (out.size() > MaxSegments) {
            Nx2Perf::Add(Counter::PrepDeviceBounded);
            DAddr low = ~DAddr{};
            DAddr high = 0;
            for (const Segment& segment : out) {
                low = (std::min)(low, segment.begin);
                high = (std::max)(high, segment.end);
            }
            out.clear();
            out.push_back({low, high, ~u64{}});
            exact = false;
        }
    }
    answer.owner = owner;
    answer.generation = generation;
    answer.addr = addr;
    answer.size = size;
    answer.exact = exact;
    answer.count = static_cast<u8>(out.size());
    std::copy(out.begin(), out.end(), answer.segments.begin());
    return exact;
}

// ---- Completion: writes a fence callback makes after its packet ran ----

/// Tickets of completion-producing packets (a reduction, a fence with a footprint), in packet
/// order (front: the last one given). They complete in any order (a direct reduction at once, the
/// others in fence callbacks, a dropped packet at its exception; any thread, a ticket may complete
/// twice): `completed_ticket` is the contiguous watermark, every ticket up to it done.
u64 last_ticket{};
std::atomic<u64> completed_ticket{};
std::mutex ticket_mutex;
std::set<u64> tickets_ahead; ///< Done above the watermark (under ticket_mutex).

void CompleteTicket(u64 ticket) {
    std::scoped_lock lock{ticket_mutex};
    u64 done = completed_ticket.load(std::memory_order_relaxed);
    if (ticket <= done) {
        return;
    }
    if (ticket != done + 1) {
        tickets_ahead.insert(ticket);
        return;
    }
    done = ticket;
    while (!tickets_ahead.empty() && *tickets_ahead.begin() == done + 1) {
        tickets_ahead.erase(tickets_ahead.begin());
        ++done;
    }
    completed_ticket.store(done, std::memory_order_release);
}

bool TicketDone(u64 ticket) {
    return completed_ticket.load(std::memory_order_acquire) >= ticket;
}

} // Anonymous namespace

struct PrepChannel::Footprint {
    FootType type{FootType::None};
    boost::container::small_vector<AddrRange, 8> ranges;
    /// A release's known 32-bit value at an address (a record of its own, over the ranges).
    std::optional<std::pair<GPUVAddr, u32>> release;
    /// A copy wildcard's bound (set after Wildcard()): every byte it may write is in it. Kept as
    /// the wildcard record's ranges, which only the signature checks (DepsQueued) look at.
    std::optional<AddrRange> wild_bound;
    /// A range's reach is guessed (a storage binding's written size not proven): the census.
    bool guessed{};
    /// The native dimensions copy (CopyNativeIndirectDimensions): a GPU copy of a compute
    /// launch's three grid words, guest memory keeps its words (front trim bit 4).
    bool native_dims{};

    void Add(GPUVAddr begin, GPUVAddr end) {
        if (type == FootType::Wildcard || begin >= end) {
            return;
        }
        ranges.emplace_back(begin, end);
        if (type == FootType::None) {
            type = FootType::Writer;
        }
    }
    void Wildcard() {
        type = FootType::Wildcard;
        ranges.clear();
        wild_bound.reset();
    }
};

/// What a worker's native dimensions copy packet made of the grid words (its back closure sets
/// it before the packets after it run): a dispatch that takes them natively (front trim
/// bit 4) reads it at its own packet, after the copy's, so without a wait.
struct PrepChannel::DimsCopy {
    enum Outcome : u8 {
        Queued, ///< Not run yet (never seen by a later packet)
        Gpu,    ///< The GPU copy is recorded: the words are read where it writes them
        Inline, ///< Its fallback wrote `dimensions` inline (guest memory, no GPU copy)
        Failed, ///< Neither: the back wrote a zero grid there (stale words never dispatched)
    };
    std::atomic<u8> outcome{Queued};
    std::array<u32, 3> dimensions{};
    /// Gpu: the copy writes guest memory on the GPU timeline (direct pages), not a buffer cache
    /// copy (set before `outcome`).
    bool direct_guest{};
    /// EDEN_NX2_FAULT_DIMS_COPY=fail disabled the GPU copy and its fallback (set before
    /// `outcome`): a Failed outcome is expected, not latched.
    bool injected{};
    /// EDEN_NX2_FRONT_TRIMS_CHECK: the copy's snapshot (the front's token), whose dimensions the
    /// check compares a direct-guest copy's words with.
    std::shared_ptr<VideoCore::NativeIndirectBuffer> snapshot;
};

namespace {

/// EDEN_NX2_FAULT_DIMS_COPY=inline|fail (unset: none), with EDEN_NX2_FAULT_DIMS_COPY_EVERY=<n>
/// (default 1: every copy): every n-th worker native dimensions copy (its back packet) is made to
/// fail its GPU copy, so its inline fallback writes the words (`inline`), or the GPU copy and the
/// fallback both (`fail`). Forces the dispatch's Inline and Failed branches (front trim
/// bit 4). Counted: fault_dims_copy_injected.
enum class DimsCopyFault : u8 { None, Inline, Fail };

DimsCopyFault InjectDimsCopyFault() {
    struct Config {
        DimsCopyFault fault;
        u64 every;
    };
    static const Config config = [] {
        Config parsed{DimsCopyFault::None, 1};
        const char* const value = std::getenv("EDEN_NX2_FAULT_DIMS_COPY");
        if (value == nullptr || *value == '\0') {
            return parsed;
        }
        const std::string_view text{value};
        if (text == "inline") {
            parsed.fault = DimsCopyFault::Inline;
        } else if (text == "fail") {
            parsed.fault = DimsCopyFault::Fail;
        } else {
            LOG_WARNING(HW_GPU, "EDEN_NX2_FAULT_DIMS_COPY={} is not inline|fail: ignored", text);
            return parsed;
        }
        if (const char* const every = std::getenv("EDEN_NX2_FAULT_DIMS_COPY_EVERY")) {
            parsed.every = std::max<u64>(std::strtoull(every, nullptr, 0), 1);
        }
        LOG_WARNING(HW_GPU, "EDEN_NX2_FAULT_DIMS_COPY={}: every {} native dimensions copy fails",
                    text, parsed.every);
        return parsed;
    }();
    if (config.fault == DimsCopyFault::None) [[likely]] {
        return DimsCopyFault::None;
    }
    static std::atomic<u64> copies{};
    if (copies.fetch_add(1, std::memory_order_relaxed) % config.every != config.every - 1) {
        return DimsCopyFault::None;
    }
    Nx2Perf::Add(Counter::FaultDimsCopyInjected);
    return config.fault;
}

/// Front descriptor index: the ledger keeps an
/// index of its live records by the device bytes they cover (16-byte granules, 256-byte blocks
/// or pages, by a range's length; a list for wildcards and wider ranges), and a front read's Check,
/// NewestWriterEnd and Overlay look only at the records it finds over the read, newest first as
/// the scan, instead of at every live record (the native indirect preflight's descriptor reads,
/// FrontStorageSafe, scanned ~240 a check). Their answers are the scan's: the records it leaves
/// out are the ones the scan steps over. A read over more lists than the index looks at takes
/// the scan (front_desc_index_fallbacks). As measured: front_desc_ledger_records per frame
/// -81 %, ns per check -35 %, the front thread about -0.4 ms a frame, MKW about -0.15 ms a frame
/// net. EDEN_NX2_FRONT_DESC_INDEX=verify (diagnostic): the scan answers, the index's answer is
/// worked out as well and a difference latches a prep failure.
const bool front_desc_index_verify = [] {
    const char* const value = std::getenv("EDEN_NX2_FRONT_DESC_INDEX");
    return value != nullptr && std::string_view{value} == "verify";
}();

/// Ledger::Check's answer.
struct CheckResult {
    /// Worker: live stores or releases over the read, which the caller overlays.
    bool overlay;
    /// A store or release over the read (verify: what a worker would forward).
    bool store_hit;
    /// A store over the read is not sent yet (read through another GPU address than it).
    bool pending_hit;
    /// The read is one device range [begin, end) (else none of the following is set).
    bool single;
    DAddr begin;
    DAddr end;
    /// Not a semaphore read: a completion-producing write over the read whose fence callback
    /// has not run (the reader waits for it), else 0.
    u64 await_ticket;
    /// A parking semaphore read: the end of the newest fence-path reduction over it that was
    /// not drained to, else 0 (the acquire need not look again before the back passed it).
    u64 passed_end;
    /// A launch descriptor read that takes native grid words (front trim bit 4): the
    /// queued native dimensions copies into them were not drained to.
    bool native_dims;
    /// ... the newest of them: its packet's sequence number.
    u64 dims_seq;
    /// The read drained to a writer over it.
    bool drained;
};

/// Acquire forwarding: the fenced reductions' value chains (defined with them below): their
/// number, and the drop of the ones a queued write's device ranges may change.
size_t chain_words{};
void ChainNoteWrite(FootType type, std::span<const AddrRange> device);

class Ledger {
public:
    /// Device ranges [begin, end).
    struct Range {
        DAddr begin;
        DAddr end;
    };
    struct Record {
        u64 seq;
        u64 end_position; ///< Pending: its packet is not sent yet
        u64 ticket;       ///< Its write completes in a fence callback (0: when its packet ran)
        GPUVAddr gpu_end; ///< A pending store's GPU end (stores merge in GPU and device order)
        FootType type;
        Origin origin;
        bool guessed; ///< A range's reach is guessed (Footprint::guessed)
        bool native_dims; ///< The native dimensions copy (Footprint::native_dims)
        u64 range_first;
        u32 range_count;
        u64 data_first;
        u32 data_size;
    };
    static constexpr u64 Pending = ~0ULL;

    Ledger()
        : records(RecordCap), ranges(RangeCap), data(DataCap), pages(PageSlots),
          awaiting_pages(PageSlots) {
        for (size_t level = 0; level < IndexLevels; ++level) {
            index_levels[level].resize(size_t{1} << IndexBits[level]);
        }
    }

    /// A new session (GpuSplit::Stop reset the ring positions the records refer to).
    void Reset() {
        record_head = 0;
        record_tail = 0;
        range_head = 0;
        data_head = 0;
        std::ranges::fill(pages, 0U);
        live_wildcards = 0;
        live_shader_wildcards = 0;
        live_copy_unbounded = 0;
        bigs.clear();
        big_first = 0;
        awaiting.clear();
        std::ranges::fill(awaiting_pages, 0U);
        awaiting_bigs = 0;
        overlay_hint = {};
        for (auto& lists : index_levels) {
            for (IndexList& list : lists) {
                list = {};
            }
        }
        index_wide = {};
    }

    /// The index the next record gets.
    u64 Head() const {
        return record_head;
    }

    /// A packet's footprint (front): records from Head() on, its GPU ranges as device ranges.
    void Add(u64 seq, u64 end_position, const Tegra::MemoryManager& memory,
             const PrepChannel::Footprint& footprint, std::span<const u8> bytes, Origin origin,
             u64 ticket) {
        Retire(seq);
        if (footprint.type == FootType::Wildcard) {
            boost::container::small_vector<AddrRange, 8> device;
            if (footprint.wild_bound) {
                // Not exact: the bounding range of the pieces (more bytes, still a bound).
                const auto [begin, end] = *footprint.wild_bound;
                Segments segments;
                ToDevice(memory, begin, end - begin, segments);
                for (const Segment& segment : segments) {
                    device.emplace_back(segment.begin, segment.end);
                }
            }
            Push(seq, end_position, FootType::Wildcard, device, {}, origin, ticket, 0);
        } else if (footprint.type != FootType::None) {
            boost::container::small_vector<AddrRange, 8> device;
            bool exact = true;
            Segments segments;
            for (const auto& [begin, end] : footprint.ranges) {
                exact &= ToDevice(memory, begin, end - begin, segments);
                for (const Segment& segment : segments) {
                    device.emplace_back(segment.begin, segment.end);
                }
            }
            FootType type = footprint.type;
            // A store is forwarded as one device range holding all of its bytes.
            if (type == FootType::Store &&
                (!exact || footprint.ranges.size() != 1 || device.size() != 1 ||
                 device[0].second - device[0].first != bytes.size())) {
                type = FootType::Writer;
            }
            Push(seq, end_position, type, device, bytes, origin, ticket, 0);
            records[(record_head - 1) % RecordCap].guessed = footprint.guessed;
            records[(record_head - 1) % RecordCap].native_dims = footprint.native_dims;
        }
        if (footprint.release && footprint.type != FootType::Wildcard) {
            // Newer than the release's own range record: a read of its value finds it first.
            const auto [addr, value] = *footprint.release;
            Segments segments;
            if (ToDevice(memory, addr, sizeof(u32), segments) && segments.size() == 1) {
                const std::array<AddrRange, 1> range{{{segments[0].begin, segments[0].end}}};
                Push(seq, end_position, FootType::Release, range,
                     {reinterpret_cast<const u8*>(&value), sizeof(value)}, origin, 0, 0);
            }
        }
    }

    /// A store the next packet carries (end position Pending until SetEnd), merged into record
    /// `merge_into` when that is the newest one and it continues it (in GPU and device
    /// addresses). Returns where its bytes are kept (nullopt: not kept, the caller sends it).
    std::optional<u64> AddPending(u64 seq, const Tegra::MemoryManager& memory, GPUVAddr addr,
                                  std::span<const u8> bytes, u64 merge_into, bool& merged) {
        merged = false;
        Retire(seq - 1);
        if (bytes.empty() || bytes.size() > MaxMergedStore) {
            return std::nullopt;
        }
        Segments segments;
        if (!ToDevice(memory, addr, bytes.size(), segments) || segments.size() != 1 ||
            segments[0].end - segments[0].begin != bytes.size()) {
            return std::nullopt;
        }
        const DAddr device = segments[0].begin;
        MakeRoom(1, bytes.size());
        if (data_head + bytes.size() - DataTail() > DataCap) {
            return std::nullopt;
        }
        const u64 at = data_head;
        if (merge_into != ~0ULL && merge_into + 1 == record_head && merge_into >= record_tail) {
            Record& last = records[merge_into % RecordCap];
            Range& range = ranges[last.range_first % RangeCap];
            if (last.end_position == Pending && last.type == FootType::Store &&
                last.range_count == 1 && last.range_first + 1 == range_head &&
                range.end == device && last.gpu_end == addr &&
                last.data_first + last.data_size == data_head &&
                last.data_size + bytes.size() <= MaxMergedStore) {
                if (chain_words != 0) [[unlikely]] {
                    const std::array<AddrRange, 1> added{{{device, device + bytes.size()}}};
                    ChainNoteWrite(FootType::Store, added);
                }
                CopyIn(bytes);
                // The pages the extension adds (MaxMergedStore keeps the range small).
                const u64 counted = (range.end - 1) >> 12;
                const u64 last_page = (device + bytes.size() - 1) >> 12;
                for (u64 page = counted + 1; page <= last_page; ++page) {
                    ++pages[PageSlot(page)];
                }
                IndexExtend(merge_into, range.begin, range.end, range.end + bytes.size());
                range.end += bytes.size();
                last.gpu_end += bytes.size();
                last.data_size += static_cast<u32>(bytes.size());
                merged = true;
                return at;
            }
        }
        const std::array<AddrRange, 1> range{{{device, device + bytes.size()}}};
        Push(seq, Pending, FootType::Store, range, bytes, Origin::Cbuf, 0, addr + bytes.size());
        return at;
    }

    /// Pending record `index` was sent in the packet ending at `end_position`.
    void SetEnd(u64 index, u64 end_position) {
        if (index >= record_tail && index < record_head) {
            records[index % RecordCap].end_position = end_position;
        }
    }

    /// Records still kept, by index (null once retired).
    const Record* Find(u64 index) const {
        if (index < record_tail || index >= record_head) {
            return nullptr;
        }
        return &records[index % RecordCap];
    }
    const Range& RangeAt(u64 index) const {
        return ranges[index % RangeCap];
    }
    /// The newest record's last range (right after AddPending kept a store: that store's bytes
    /// end it).
    const Range& NewestRange() const {
        return ranges[(range_head - 1) % RangeCap];
    }

    /// Kept bytes at `position` (the back: a packet's stores, kept until it ran).
    const u8* DataAt(u64 position, size_t size, Common::ScratchBuffer<u8>& scratch) const {
        const size_t first = position % DataCap;
        if (first + size <= DataCap) {
            return data.data() + first;
        }
        scratch.resize_destructive(size);
        const size_t part = DataCap - first;
        std::memcpy(scratch.data(), data.data() + first, part);
        std::memcpy(scratch.data() + part, data.data(), size - part);
        return scratch.data();
    }

    /// Records Check's scans looked at, summed (front_desc_ledger_records takes differences).
    u64 checked_records{};
    /// Checks whose records came from the index / from the scan though it was used
    /// (front descriptor index; front_desc_index_hits / _fallbacks take differences).
    u64 index_hits{};
    u64 index_fallbacks{};
    /// Records NewestWriterEnd and OverlayLive looked at; of those and Check's, the ones a scan
    /// took though the index was used (it did not fit), and the ones the index took from its
    /// wide list (front_desc_newest/_overlay/_fallback/_wide_records take differences).
    u64 newest_records{};
    mutable u64 overlay_records{};
    mutable u64 fallback_records{};
    mutable u64 wide_records{};

    /// A front read: a queued writer over it is a hazard (drained to with a back thread),
    /// queued stores and releases are forwarded (the newest one that covers it ends the search).
    /// With a back thread, `overlay`: live stores or releases over it remain, which the caller
    /// overlays (`forward`; without it they are drained to as well). `parks`: a semaphore
    /// reader that parks on a mismatch and looks again when woken (FrontRead).
    /// `native_dims`: a launch descriptor read whose caller takes the grid words natively when
    /// told so (CheckResult::native_dims).
    CheckResult Check(Tegra::MemoryManager& memory, PrepRead kind, GPUVAddr addr, u64 size,
                      u64 seq, bool forward, bool parks, bool native_dims = false) {
        CheckResult result{};
        overlay_hint.valid = false;
        Retire(seq);
        if (size == 0 || (record_head == record_tail && awaiting.empty())) {
            return result;
        }
        Segments read;
        const bool exact = ToDevice(memory, addr, size, read);
        if (read.empty()) {
            return result;
        }
        if (exact && read.size() == 1) {
            result.single = true;
            result.begin = read[0].begin;
            result.end = read[0].end;
        }
        // Forwarding places the stores' bytes by device offset: only over exact ranges.
        forward &= exact;
        const bool awaits = kind != PrepRead::Sem;
        if (record_head == record_tail ||
            (live_wildcards == 0 && !AnyOver(pages, read) && !AnyBig(read))) {
            if (awaits) {
                result.await_ticket = AwaitingOver(read);
            }
            return result;
        }
        auto& split = GpuSplit::Get();
        const bool worker = split.Active();
        // front trim bit 4: the descriptor's grid words (bytes 0x30-0x3c). A queued
        // native dimensions copy into them only (newer than every other record over them) is no
        // hazard for a caller that takes them natively: the copy is GPU-side, guest memory
        // keeps its words, so a drain to it gives the read nothing. Any other writer over the
        // read scans again with the copies as hazards (as without the bit).
        constexpr u64 DimsOffset = 0x30;
        constexpr u64 DimsBytes = 12;
        const bool dims_skip_wanted =
            native_dims && worker && result.single && size >= DimsOffset + DimsBytes;
        const DAddr dims_begin = result.begin + DimsOffset;
        const DAddr dims_end = dims_begin + DimsBytes;
        const auto over_dims = [&](const Record& record) {
            for (u32 i = 0; i < record.range_count; ++i) {
                const Range& range = RangeAt(record.range_first + i);
                if (range.begin < dims_end && dims_begin < range.end) {
                    return true;
                }
            }
            return false;
        };
        const auto inside_dims = [&](const Record& record) {
            for (u32 i = 0; i < record.range_count; ++i) {
                const Range& range = RangeAt(record.range_first + i);
                if (range.begin < dims_begin || range.end > dims_end) {
                    return false;
                }
            }
            return record.range_count != 0;
        };
        // The scan's outcome (EDEN_NX2_FRONT_DESC_INDEX=verify compares two).
        struct Scan {
            bool store_hit;
            bool release_hit;
            u64 newest_store_end;
            u64 drain_to;
            bool drain_wildcard;
            const Record* drain_record;
            // front trim bit 2: the oldest record an overlay of this read must look
            // at (older ones are overwritten by a store holding all of it, or retired by the
            // drain); none known when the scan stopped at a writer it does not drain to.
            std::optional<u64> overlay_low;
            bool overlay_drained;
            bool dims_skipped;
            u64 dims_seq;
            bool pending_hit;
            u64 passed_end;
            bool hazard_return; ///< A hazard without a back thread: Check returns at once
            bool operator==(const Scan&) const = default;
        };
        // `indexed`: the records `found` holds (IndexFind), else every live one, newest first.
        // `effects`: counted and logged (not a verify's second scan).
        const auto scan_records = [&](Scan& s, bool indexed, const IndexCursor& found,
                                      bool effects) {
            bool dims_skip = dims_skip_wanted;
            for (bool scan = true; scan;) {
                scan = false;
                s = Scan{.newest_store_end = Pending, .overlay_low = record_tail};
                // A record newer than the copies, other than one, is over the grid words.
                bool dims_newer = false;
                IndexCursor cursor;
                if (indexed) {
                    cursor = found;
                }
                u64 linear = record_head;
                const auto next = [&]() -> u64 {
                    // The record's position + 1 (0: none left).
                    if (indexed) {
                        return cursor.Next() + 1;
                    }
                    return linear > record_tail ? linear-- : 0;
                };
                for (u64 index = next(); index != 0; index = next()) {
                    if (effects) {
                        ++checked_records;
                    }
                    const Record& record = records[(index - 1) % RecordCap];
                    const bool wildcard = record.type == FootType::Wildcard;
                    if (!wildcard && !Overlaps(record, read)) {
                        continue;
                    }
                    if (dims_skip && !wildcard && record.type == FootType::Writer &&
                        record.native_dims && !dims_newer && record.end_position != Pending &&
                        inside_dims(record)) {
                        if (!s.dims_skipped) {
                            s.dims_seq = record.seq; // the newest (the scan runs newest first)
                        }
                        s.dims_skipped = true;
                        continue;
                    }
                    if (dims_skip && !s.dims_skipped && (wildcard || over_dims(record))) {
                        dims_newer = true;
                    }
                    if (parks && kind == PrepRead::Sem &&
                        record.origin == Origin::ReductionFenced) {
                        // Not drained to: the read may miss the reduction's value (drained to, it
                        // usually had it: a stubbed fence runs its callback at the packet), so it
                        // is provisional. A mismatch parks the reader, and the write wakes it (the
                        // fence callback, or the payload release of the direct path the back may
                        // still take, latch the waiter); it looks again once the back passed the
                        // packet (passed_end). A match is decided again after a drain to it (the
                        // puller's ReadAcquireWord). Older writers and stores over the read are
                        // still found.
                        if (s.passed_end == 0) {
                            if (effects) {
                                Nx2Perf::Add(Counter::PrepSemSkipFenced);
                            }
                            s.passed_end = record.end_position;
                        }
                        continue;
                    }
                    if (record.type == FootType::Store || record.type == FootType::Release) {
                        if (!s.store_hit) {
                            s.newest_store_end = record.end_position;
                        }
                        s.store_hit = true;
                        s.release_hit |= record.type == FootType::Release;
                        s.pending_hit |= record.end_position == Pending;
                        const Range& range = RangeAt(record.range_first);
                        if (result.single && record.range_count == 1 &&
                            range.begin <= result.begin && result.end <= range.end) {
                            // Its kept bytes hold all of the read: OverlayRecords overwrites the
                            // older ones' there with them.
                            s.overlay_low = range.begin + record.data_size >= result.end
                                                ? std::optional<u64>{index - 1}
                                                : std::nullopt;
                            break; // older writers are overwritten for this read
                        }
                        continue;
                    }
                    if (s.dims_skipped) {
                        // Another writer over the read: the copies are hazards after all.
                        dims_skip = false;
                        scan = true;
                        break;
                    }
                    if (effects) {
                        Nx2Perf::Add(Counter::PrepPredictedHazards);
                        Nx2Perf::Add(static_cast<Counter>(
                            static_cast<u32>(Counter::PrepHazardGpfifo) + static_cast<u32>(kind)));
                        if (wildcard) {
                            Nx2Perf::Add(Counter::PrepWildcardHazards);
                        }
                        if (kind == PrepRead::Sem) {
                            NoteSemHazard(record, addr, size);
                        }
                    }
                    if (!worker) {
                        s.hazard_return = true;
                        break;
                    }
                    s.drain_to = record.end_position;
                    s.drain_wildcard = wildcard;
                    s.drain_record = &record;
                    // Drained to, it and every older record retire (their packets ran before its
                    // end).
                    s.overlay_low =
                        s.drain_to != Pending ? std::optional<u64>{index} : std::nullopt;
                    s.overlay_drained = true;
                    break;
                }
                if (effects && indexed) {
                    wide_records += cursor.WideTaken();
                }
            }
        };
        Scan s;
        IndexCursor found;
        const bool indexed = IndexFind(read, found);
        ++(indexed ? index_hits : index_fallbacks);
        const u64 records_before = checked_records;
        if (indexed && front_desc_index_verify) [[unlikely]] {
            // The scan answers; the index's answer must be the same.
            scan_records(s, false, found, true);
            Scan other;
            scan_records(other, true, found, false);
            if (!(other == s)) {
                const auto describe = [](const Scan& x) {
                    return fmt::format("drain {:#x} store {} end {:#x} low {} hazard {} dims {}",
                                       x.drain_to, x.store_hit, x.newest_store_end,
                                       x.overlay_low ? static_cast<s64>(*x.overlay_low) : -1,
                                       x.hazard_return, x.dims_skipped);
                };
                LatchPrepFailure(fmt::format("front descriptor index: check {:#x}+{:#x} (kind {}): "
                                             "index {}, scan {}",
                                             addr, size, static_cast<u32>(kind), describe(other),
                                             describe(s)));
            }
        } else {
            scan_records(s, indexed, found, true);
        }
        if (!indexed) [[unlikely]] {
            fallback_records += checked_records - records_before;
        }
        const bool store_hit = s.store_hit;
        const bool release_hit = s.release_hit;
        const u64 newest_store_end = s.newest_store_end;
        u64 drain_to = s.drain_to;
        const bool drain_wildcard = s.drain_wildcard;
        const Record* const drain_record = s.drain_record;
        const std::optional<u64> overlay_low = s.overlay_low;
        const bool overlay_drained = s.overlay_drained;
        const bool dims_skipped = s.dims_skipped;
        const u64 dims_seq = s.dims_seq;
        result.pending_hit = s.pending_hit;
        result.passed_end = s.passed_end;
        if (s.hazard_return) {
            result.store_hit = store_hit;
            return result;
        }
        result.native_dims = dims_skipped;
        result.dims_seq = dims_seq;
        result.store_hit = store_hit;
        if (store_hit) {
            ++front_counts.forwarded_reads;
            if (release_hit) {
                ++front_counts.release_forwards;
            } else if (!worker && VerifyOn()) {
                VerifyForward(memory, addr, size, read, exact);
            }
            if (worker && !forward && newest_store_end != Pending) {
                // The reader reads guest memory itself: the stores must be there.
                drain_to = (std::max)(drain_to, newest_store_end);
            }
        }
        if (drain_to != 0 && drain_to != Pending) {
            // EDEN_NX2_GPU_CENSUS: a launch descriptor read's writer, read before the drain
            // retires it.
            static const bool census = GpuCensus::On();
            const char* drain_origin = nullptr;
            GpuCensus::DrainBound drain_bound{};
            u64 drain_bytes = 0;
            if (census && kind == PrepRead::Qmd && drain_record != nullptr) [[unlikely]] {
                drain_origin = origin_names[static_cast<size_t>(drain_record->origin)];
                drain_bound = drain_wildcard           ? GpuCensus::DrainBound::Wildcard
                              : drain_record->guessed ? GpuCensus::DrainBound::Guessed
                                                      : GpuCensus::DrainBound::Bounded;
                for (u32 i = 0; i < drain_record->range_count; ++i) {
                    const Range& range = RangeAt(drain_record->range_first + i);
                    drain_bytes += range.end - range.begin;
                }
            }
            const u64 ns = split.DrainTo(drain_to, DrainReason(kind));
            result.drained = true;
            if (ns != 0 && drain_wildcard) {
                Nx2Perf::Add(Counter::PrepDrainWildcardNs, ns);
            }
            if (ns != 0 && drain_origin != nullptr) [[unlikely]] {
                GpuCensus::NoteQmdDrain(drain_origin, drain_bound, drain_bytes, ns);
            }
            Retire(seq);
            // Stores newer than the writer may still be queued.
            result.overlay = forward && store_hit;
        } else {
            result.overlay = worker && store_hit;
        }
        if (awaits) {
            // After the drain: the writers it retired wait for their fence callbacks here.
            result.await_ticket = AwaitingOver(read);
        }
        if (result.overlay && overlay_low && (!overlay_drained || record_tail >= *overlay_low)) {
            overlay_hint = OverlayHint{
                .valid = true,
                .memory = &memory,
                .mapping = memory.MappingGeneration(),
                .addr = addr,
                .size = size,
                .low = *overlay_low,
                .head = record_head,
            };
        }
        return result;
    }

    /// The end of the newest live packet that may write [begin, end) other than by a store or
    /// a release (also under a newer store that covers the range), or 0: what the buffer
    /// cache's GPU-modified state there waits for.
    u64 NewestWriterEnd(DAddr begin, DAddr end) {
        if (record_head == record_tail) {
            return 0;
        }
        const Segments read = OneSegment(begin, end);
        if (live_wildcards == 0 && !AnyOver(pages, read) && !AnyBig(read)) {
            return 0;
        }
        // `indexed`: the records `found` holds (IndexFind), else every live one, newest first.
        // `effects`: counted (not a verify's second walk).
        const auto newest = [&](bool indexed, const IndexCursor& found, bool effects) -> u64 {
            IndexCursor cursor;
            if (indexed) {
                cursor = found;
            }
            u64 linear = record_head;
            const auto next = [&]() -> u64 {
                if (indexed) {
                    return cursor.Next() + 1;
                }
                return linear > record_tail ? linear-- : 0;
            };
            u64 end = 0;
            u64 looked = 0;
            for (u64 index = next(); index != 0; index = next()) {
                ++looked;
                const Record& record = records[(index - 1) % RecordCap];
                if (record.type == FootType::Store || record.type == FootType::Release) {
                    continue;
                }
                if (record.type == FootType::Wildcard || Overlaps(record, read)) {
                    end = record.end_position == Pending ? 0 : record.end_position;
                    break;
                }
            }
            if (effects) {
                newest_records += looked;
                if (indexed) {
                    wide_records += cursor.WideTaken();
                }
            }
            return end;
        };
        IndexCursor found;
        if (!IndexFind(read, found)) [[unlikely]] {
            const u64 before = newest_records;
            const u64 end = newest(false, found, true);
            fallback_records += newest_records - before;
            return end;
        }
        if (!front_desc_index_verify) {
            return newest(true, found, true);
        }
        const u64 scanned = newest(false, found, true);
        if (const u64 from_index = newest(true, found, false); from_index != scanned) {
            LatchPrepFailure(fmt::format("front descriptor index: newest writer over {:#x}-{:#x} "
                                         "ends at {:#x}, the scan's at {:#x}",
                                         begin, end, from_index, scanned));
        }
        return scanned;
    }

    /// Whether a live record (a wildcard, or one over [begin, end)) or a write still waiting for
    /// its fence callback may change [begin, end).
    bool AnyLive(DAddr begin, DAddr end) {
        const Segments read = OneSegment(begin, end);
        if (AwaitingOver(read) != 0) {
            return true;
        }
        if (record_head == record_tail) {
            return false;
        }
        if (live_wildcards != 0) {
            return true;
        }
        if (!AnyOver(pages, read) && !AnyBig(read)) {
            return false;
        }
        for (u64 index = record_head; index > record_tail; --index) {
            if (Overlaps(records[(index - 1) % RecordCap], read)) {
                return true;
            }
        }
        return false;
    }

    /// No live record, no write waiting for its fence callback.
    bool Idle() const {
        return record_head == record_tail && awaiting.empty();
    }

    /// Whether a live wildcard that is not a draw's or a dispatch's (a copy) has no bound.
    bool CopyUnbounded() const {
        return live_copy_unbounded != 0;
    }

    /// AnyLive without the draws' and dispatches' wildcards (a copy's is over its bound):
    /// whether a live record from index `from` on (the older ones were looked at) over
    /// [begin, end), or a write still waiting for its fence callback, may change it; `wild` is
    /// set when a draw's or a dispatch's wildcard is live.
    bool KnownLive(DAddr begin, DAddr end, u64 from, bool& wild) {
        wild |= live_shader_wildcards != 0;
        const Segments read = OneSegment(begin, end);
        if (AwaitingOver(read) != 0) {
            return true;
        }
        const u64 first = (std::max)(from, record_tail);
        if (first >= record_head ||
            (record_head - first > 32 && !AnyOver(pages, read) && !AnyBig(read))) {
            return false;
        }
        for (u64 index = record_head; index > first; --index) {
            if (Overlaps(records[(index - 1) % RecordCap], read)) {
                return true;
            }
        }
        return false;
    }

    /// Whether queued inline stores (AccelerateInlineToMemory) cover every byte of [addr, end)
    /// with no other record over it newer than them: after they ran the bytes hold what they
    /// stored, and the buffer cache keeps no GPU write there (BufferCache::InlineMemory takes
    /// the range out of its GPU-modified ones; when it did not upload, the pages had none).
    bool InlineStoresCover(DAddr addr, DAddr end) const {
        const Segments read = OneSegment(addr, end);
        if (addr >= end || record_head == record_tail ||
            (live_wildcards == 0 && !AnyOver(pages, read) && !AnyBig(read))) {
            return false;
        }
        for (u64 index = record_head; index > record_tail; --index) {
            const Record& record = records[(index - 1) % RecordCap];
            if (record.type != FootType::Wildcard && !Overlaps(record, read)) {
                continue;
            }
            if (record.type != FootType::Store || record.origin != Origin::Inline ||
                record.range_count != 1) {
                return false;
            }
            const Range& range = RangeAt(record.range_first);
            if (range.begin <= addr && end <= range.end) {
                return true;
            }
            // A newer partial one: the older ones must cover the rest (checked whole, simply).
        }
        return false;
    }

    /// The live stores' and releases' bytes over [addr, addr + size) of `memory`, oldest first.
    void Overlay(const Tegra::MemoryManager& memory, GPUVAddr addr, u8* out, u64 size) const {
        Segments read;
        if (!ToDevice(memory, addr, size, read)) {
            return; // Check drained to the stores over a range it could not place
        }
        // Front trim bit 2: the records the read's Check scanned, when nothing was added or
        // remapped since (the same bytes: the older ones are overwritten or retired).
        const OverlayHint& hint = overlay_hint;
        if (hint.valid && hint.memory == &memory && hint.addr == addr && hint.size == size &&
            hint.head == record_head && hint.mapping == memory.MappingGeneration()) {
            Nx2Perf::Add(Counter::FrontTrimOverlayRanged);
            const u64 low = (std::max)(hint.low, record_tail);
            if (VerifyOn()) [[unlikely]] {
                // The ranged and the full walk over the same bytes, compared; the full one's
                // result is used.
                std::vector<u8> ranged(out, out + size);
                OverlayRecords(read, ranged.data(), size, false, low);
                OverlayRecords(read, out, size, false, record_tail);
                if (std::memcmp(ranged.data(), out, size) != 0) {
                    Nx2Perf::Add(Counter::FrontTrimOverlayMismatch);
                    static std::atomic<u32> logged{};
                    if (logged.fetch_add(1, std::memory_order_relaxed) < 8) {
                        const auto diff = std::mismatch(ranged.begin(), ranged.end(), out);
                        const u64 offset = static_cast<u64>(diff.first - ranged.begin());
                        LOG_ERROR(HW_GPU,
                                  "Draw prep verify: ranged overlay mismatch at {:#x}+{:#x} "
                                  "(read {:#x} bytes): ranged {:#04x} full {:#04x}; records "
                                  "[{}, {}) of [{}, {})",
                                  addr, offset, size, *diff.first, *diff.second, low,
                                  record_head, record_tail, record_head);
                        LatchPrepFailure(fmt::format(
                            "ranged overlay mismatch at {:#x}+{:#x}", addr, offset));
                    }
                }
                return;
            }
            OverlayLive(addr, read, out, size, low);
            return;
        }
        OverlayLive(addr, read, out, size, record_tail);
    }

    /// Why KnownWord has no value (PrepReduceUnpred* in this order).
    enum class Unknown : u8 { Wildcard, Writer, Awaiting, NoBase, Split, Release, NotDirect };

    /// The 32-bit word at `addr` of `memory` as a read at the next packet finds it, where the
    /// queued packets fix it exactly: the newest live record over it is an inline store
    /// (AccelerateInlineToMemory) holding all of it, written when its packet runs, in stream
    /// order (on the GPU timeline into direct pages, else by the CPU; either drops the pending
    /// query writes there), and no write from a fence callback, which could land after it, is
    /// queued or waiting over it. Releases are no base: their value may land at their fence
    /// (a direct write that fails). Guest memory is not read (the CPU writes it too). nullopt:
    /// not known (`why`).
    std::optional<u32> KnownWord(const Tegra::MemoryManager& memory, GPUVAddr addr, u64 seq,
                                 Unknown& why) {
        Retire(seq);
        Segments read;
        if (!ToDevice(memory, addr, sizeof(u32), read) || read.size() != 1 ||
            read[0].end - read[0].begin != sizeof(u32)) {
            why = Unknown::Split;
            return std::nullopt;
        }
        const DAddr begin = read[0].begin;
        if (record_head == record_tail ||
            (live_wildcards == 0 && !AnyOver(pages, read) && !AnyBig(read))) {
            why = Unknown::NoBase;
            return std::nullopt;
        }
        std::optional<u32> value;
        for (u64 index = record_head; index > record_tail; --index) {
            const Record& record = records[(index - 1) % RecordCap];
            if (record.type != FootType::Wildcard && !Overlaps(record, read)) {
                continue;
            }
            if (value) {
                // Older than the store: only a write from a fence callback lands after it.
                if (record.ticket != 0) {
                    why = Unknown::Awaiting;
                    return std::nullopt;
                }
                continue;
            }
            if (record.type == FootType::Wildcard || record.type == FootType::Release) {
                why = record.type == FootType::Wildcard ? Unknown::Wildcard : Unknown::Release;
                return std::nullopt;
            }
            const Range& range = RangeAt(record.range_first);
            if (record.type != FootType::Store || record.origin != Origin::Inline ||
                record.range_count != 1 || begin < range.begin ||
                begin + sizeof(u32) > (std::min)(range.end, range.begin + record.data_size)) {
                why = Unknown::Writer; // a writer, another store, or one over part of the word
                return std::nullopt;
            }
            u32 word;
            auto* const out = reinterpret_cast<u8*>(&word);
            const size_t first = (record.data_first + (begin - range.begin)) % DataCap;
            const size_t part = (std::min)(sizeof(word), DataCap - first);
            std::memcpy(out, data.data() + first, part);
            std::memcpy(out + part, data.data(), sizeof(word) - part);
            value = word;
        }
        if (!value) {
            why = Unknown::NoBase;
            return std::nullopt;
        }
        if (AwaitingOver(read) != 0) {
            why = Unknown::Awaiting;
            return std::nullopt;
        }
        return value;
    }

    /// EDEN_NX2_DRAWPREP_STATS: whether a live record over all of the u32 at `addr` holding
    /// its bytes (a store or a release; any of them, not only the newest) has a value `meets`
    /// accepts. Read only (retires nothing).
    template <typename Meets>
    bool AnyKeptWordMeets(const Tegra::MemoryManager& memory, GPUVAddr addr, u64 seq,
                          Meets&& meets) const {
        Segments read;
        if (!ToDevice(memory, addr, sizeof(u32), read) || read.size() != 1 ||
            read[0].end - read[0].begin != sizeof(u32)) {
            return false;
        }
        const DAddr begin = read[0].begin;
        for (u64 index = record_tail; index < record_head; ++index) {
            const Record& record = records[index % RecordCap];
            if ((record.type != FootType::Store && record.type != FootType::Release) ||
                record.range_count != 1 || !Live(record, seq)) {
                continue;
            }
            const Range& range = RangeAt(record.range_first);
            if (begin < range.begin ||
                begin + sizeof(u32) > (std::min)(range.end, range.begin + record.data_size)) {
                continue;
            }
            u32 word;
            auto* const out = reinterpret_cast<u8*>(&word);
            const size_t first = (record.data_first + (begin - range.begin)) % DataCap;
            const size_t part = (std::min)(sizeof(word), DataCap - first);
            std::memcpy(out, data.data() + first, part);
            std::memcpy(out + part, data.data(), sizeof(word) - part);
            if (meets(word)) {
                return true;
            }
        }
        return false;
    }

private:
    static constexpr size_t RecordCap = 8192;
    static constexpr size_t RangeCap = size_t{1} << 16;
    static constexpr size_t DataCap = 8_MiB;
    static constexpr size_t MaxStoreData = 256_KiB;
    /// A pending store grows by merging up to this (17 pages at most: under BigPages).
    static constexpr size_t MaxMergedStore = 64_KiB;
    static constexpr size_t PageSlots = size_t{1} << 16;
    static constexpr u64 BigPages = 64;

    void Push(u64 seq, u64 end_position, FootType type, std::span<const AddrRange> device_ranges,
              std::span<const u8> bytes, Origin origin, u64 ticket, GPUVAddr gpu_end) {
        if (chain_words != 0 && origin != Origin::Reduction &&
            origin != Origin::ReductionFenced) [[unlikely]] {
            // Reductions over a chain word are PrepChannel::Reduction's.
            ChainNoteWrite(type, device_ranges);
        }
        const bool keeps = type == FootType::Store || type == FootType::Release;
        MakeRoom(device_ranges.size(), keeps ? bytes.size() : 0);
        Record record{
            .seq = seq,
            .end_position = end_position,
            .ticket = ticket,
            .gpu_end = gpu_end,
            .type = type,
            .origin = origin,
            .range_first = range_head,
            .range_count = static_cast<u32>(device_ranges.size()),
            .data_first = data_head,
            .data_size = 0,
        };
        for (const auto& [begin, end] : device_ranges) {
            ranges[range_head++ % RangeCap] = {begin, end};
            if (CountPages(pages, begin, end, 1)) {
                bigs.push_back({record_head, begin, end});
            }
        }
        if (keeps && !bytes.empty() && bytes.size() <= MaxStoreData &&
            data_head + bytes.size() - DataTail() <= DataCap) {
            CopyIn(bytes);
            record.data_size = static_cast<u32>(bytes.size());
        }
        if (keeps && record.data_size == 0) {
            // Too big to keep: not forwarded, a read over it waits for it.
            record.type = FootType::Writer;
        }
        if (record.type == FootType::Wildcard) {
            ++live_wildcards;
            if (record.origin == Origin::Gpu) {
                ++live_shader_wildcards;
            } else if (record.range_count == 0) {
                ++live_copy_unbounded;
            }
        }
        if (record.type == FootType::Store) {
            ++front_counts.store_records;
        }
        IndexAdd(record_head, record);
        records[record_head++ % RecordCap] = record;
    }

    void CopyIn(std::span<const u8> bytes) {
        const size_t first = data_head % DataCap;
        const size_t part = (std::min)(bytes.size(), DataCap - first);
        std::memcpy(data.data() + first, bytes.data(), part);
        std::memcpy(data.data(), bytes.data() + part, bytes.size() - part);
        data_head += bytes.size();
    }

    static size_t PageSlot(u64 page) {
        return static_cast<size_t>((page * 0x9E3779B97F4A7C15ULL) >> 48);
    }

    /// Adds `delta` to the pages of [begin, end); true when the range is too big for that.
    static bool CountPages(std::vector<u32>& counts, DAddr begin, DAddr end, int delta) {
        const u64 first = begin >> 12;
        const u64 last = (end - 1) >> 12;
        if (last - first + 1 > BigPages) {
            return true;
        }
        for (u64 page = first; page <= last; ++page) {
            counts[PageSlot(page)] += static_cast<u32>(delta);
        }
        return false;
    }

    static bool AnyPage(const std::vector<u32>& counts, DAddr begin, DAddr end) {
        if (begin >= end) {
            return false;
        }
        const u64 first = begin >> 12;
        const u64 last = (end - 1) >> 12;
        for (u64 page = first; page <= last && page < first + BigPages; ++page) {
            if (counts[PageSlot(page)] != 0) {
                return true;
            }
        }
        return last - first + 1 > BigPages;
    }

    static bool AnyOver(const std::vector<u32>& counts, const Segments& read) {
        return std::ranges::any_of(read, [&counts](const Segment& segment) {
            return AnyPage(counts, segment.begin, segment.end);
        });
    }

    /// The ranges too big for the page index, checked one by one (few are live).
    bool AnyBig(const Segments& read) const {
        for (size_t i = big_first; i < bigs.size(); ++i) {
            const Big& big = bigs[i];
            for (const Segment& segment : read) {
                if (big.begin < segment.end && segment.begin < big.end) {
                    return true;
                }
            }
        }
        return false;
    }

    /// The newest ticket of the writes over the read still waiting for their fence callbacks
    /// (0: none).
    u64 AwaitingOver(const Segments& read) {
        while (!awaiting.empty() && TicketDone(awaiting.front().ticket)) {
            const Awaiting& done = awaiting.front();
            if (CountPages(awaiting_pages, done.begin, done.end, -1)) {
                --awaiting_bigs;
            }
            awaiting.pop_front();
        }
        if (awaiting.empty() || (awaiting_bigs == 0 && !AnyOver(awaiting_pages, read))) {
            return 0;
        }
        u64 ticket = 0;
        for (const Awaiting& entry : awaiting) {
            for (const Segment& segment : read) {
                if (entry.begin < segment.end && segment.begin < entry.end) {
                    ticket = (std::max)(ticket, entry.ticket);
                }
            }
        }
        return ticket;
    }

    /// Copies the kept bytes of the stores (and, unless `sent_stores_only`, the releases and the
    /// pending stores) over the read's device segments into `out` (`size` bytes), oldest first.
    /// From record `first` on (record_tail: all).
    void OverlayRecords(const Segments& read, u8* out, u64 size, bool sent_stores_only,
                        u64 first) const {
        for (u64 index = first; index != record_head; ++index) {
            OverlayRecord(records[index % RecordCap], read, out, size, sent_stores_only);
        }
    }

    /// OverlayRecords' step for one record.
    void OverlayRecord(const Record& record, const Segments& read, u8* out, u64 size,
                       bool sent_stores_only) const {
        const bool kept_type = sent_stores_only
                                   ? record.type == FootType::Store &&
                                         record.end_position != Pending
                                   : record.type == FootType::Store ||
                                         record.type == FootType::Release;
        if (!kept_type || record.range_count != 1 || record.data_size == 0) {
            return;
        }
        const Range& range = RangeAt(record.range_first);
        for (const Segment& segment : read) {
            const DAddr lo = (std::max)(range.begin, segment.begin);
            const DAddr hi = (std::min)((std::min)(range.end, segment.end),
                                        range.begin + record.data_size);
            if (lo >= hi || segment.offset + (lo - segment.begin) >= size) {
                continue;
            }
            const u64 at = segment.offset + (lo - segment.begin);
            const size_t bytes = static_cast<size_t>((std::min<u64>)(hi - lo, size - at));
            const size_t first = (record.data_first + (lo - range.begin)) % DataCap;
            const size_t part = (std::min)(bytes, DataCap - first);
            std::memcpy(out + at, data.data() + first, part);
            std::memcpy(out + at + part, data.data(), bytes - part);
        }
    }

    /// OverlayRecords of the live stores and releases from record `first` on (Overlay), from the
    /// records the index finds over the read (EDEN_NX2_FRONT_DESC_INDEX=verify: both, compared,
    /// the scan's bytes kept).
    void OverlayLive(GPUVAddr addr, const Segments& read, u8* out, u64 size, u64 first) const {
        IndexCursor cursor;
        if (!IndexFind(read, cursor)) [[unlikely]] {
            overlay_records += record_head - first;
            fallback_records += record_head - first;
            OverlayRecords(read, out, size, false, first);
            return;
        }
        // Newest first from the index: applied oldest first, as the scan does.
        boost::container::small_vector<u64, 32> found;
        u64 wide = 0;
        for (u64 position = cursor.Next(); position != ~0ULL && position >= first;
             position = cursor.Next()) {
            found.push_back(position);
            wide = cursor.WideTaken();
        }
        // Counted: the walk that answers (verify: the scan).
        if (front_desc_index_verify) {
            overlay_records += record_head - first;
        } else {
            overlay_records += found.size();
            wide_records += wide;
        }
        const auto apply = [&](u8* bytes) {
            for (auto it = found.rbegin(); it != found.rend(); ++it) {
                OverlayRecord(records[*it % RecordCap], read, bytes, size, false);
            }
        };
        if (!front_desc_index_verify) {
            apply(out);
            return;
        }
        std::vector<u8> indexed(out, out + size);
        apply(indexed.data());
        OverlayRecords(read, out, size, false, first);
        if (std::memcmp(indexed.data(), out, size) != 0) {
            const auto diff = std::mismatch(indexed.begin(), indexed.end(), out);
            LatchPrepFailure(fmt::format("front descriptor index: overlay of {:#x}+{:#x} differs "
                                         "from the scan's at +{:#x}",
                                         addr, size,
                                         static_cast<u64>(diff.first - indexed.begin())));
        }
    }

    /// A semaphore read drains to `record`: counted by what queued it, the first ones logged.
    void NoteSemHazard(const Record& record, GPUVAddr addr, u64 size) const {
        Nx2Perf::Add(static_cast<Counter>(static_cast<u32>(Counter::PrepSemHzOther) +
                                          static_cast<u32>(record.origin)));
        static u64 hazards{};
        const u64 index = hazards++;
        if (index >= 48 && ((index & 4095) != 0 || index >= 48 + 4096 * 64)) {
            return;
        }
        static constexpr std::array type_names{"none", "store", "writer", "wildcard", "release"};
        const Range& range = RangeAt(record.range_first);
        LOG_INFO(HW_GPU,
                 "Draw prep semaphore hazard #{}: read {:#x}+{:#x} drains to a {} {} (seq {}, "
                 "{} ranges, first device {:#x}-{:#x})",
                 index, addr, size, origin_names[static_cast<size_t>(record.origin)],
                 type_names[static_cast<size_t>(record.type)], record.seq, record.range_count,
                 record.range_count != 0 ? range.begin : 0, record.range_count != 0 ? range.end : 0);
    }

    bool Overlaps(const Record& record, const Segments& read) const {
        for (u32 i = 0; i < record.range_count; ++i) {
            const Range& range = RangeAt(record.range_first + i);
            for (const Segment& segment : read) {
                if (range.begin < segment.end && segment.begin < range.end) {
                    return true;
                }
            }
        }
        return false;
    }

    u64 DataTail() const {
        return record_tail == record_head ? data_head : records[record_tail % RecordCap].data_first;
    }

    bool Live(const Record& record, u64 seq) const {
        if (record.end_position == Pending) {
            return true;
        }
        if (GpuSplit::Get().Active()) {
            return !GpuSplit::Get().Consumed(record.end_position);
        }
        // Inline: as if a back thread were LagPackets() packets behind.
        return record.seq + LagPackets() > seq;
    }

    void Retire(u64 seq) {
        while (record_tail != record_head && !Live(records[record_tail % RecordCap], seq)) {
            Drop();
        }
    }

    void Drop() {
        const Record& record = records[record_tail % RecordCap];
        for (u32 i = 0; i < record.range_count; ++i) {
            const Range& range = RangeAt(record.range_first + i);
            CountPages(pages, range.begin, range.end, -1);
            if (record.ticket != 0 && !TicketDone(record.ticket)) {
                // Its packet ran, its fence callback did not yet: reads (but semaphore acquires,
                // which check again) wait for it.
                if (CountPages(awaiting_pages, range.begin, range.end, 1)) {
                    ++awaiting_bigs;
                }
                awaiting.push_back({range.begin, range.end, record.ticket});
            }
        }
        if (record.type == FootType::Wildcard) {
            --live_wildcards;
            if (record.origin == Origin::Gpu) {
                --live_shader_wildcards;
            } else if (record.range_count == 0) {
                --live_copy_unbounded;
            }
        }
        while (big_first < bigs.size() && bigs[big_first].record == record_tail) {
            ++big_first;
        }
        if (big_first == bigs.size()) {
            bigs.clear();
            big_first = 0;
        }
        IndexDrop(record_tail, record);
        ++record_tail;
    }

    /// Room for a record of `range_count` ranges and `bytes` of data: the oldest go first
    /// (with a back thread, once it ran them). The pending ones (the newest) stay.
    void MakeRoom(size_t range_count, size_t bytes) {
        const auto full = [&] {
            const u64 range_tail = record_tail == record_head
                                       ? range_head
                                       : records[record_tail % RecordCap].range_first;
            return record_head - record_tail >= RecordCap ||
                   range_head + range_count - range_tail > RangeCap ||
                   (bytes != 0 && bytes <= MaxStoreData &&
                    data_head + bytes - DataTail() > DataCap);
        };
        while (record_tail != record_head && full()) {
            const u64 end_position = records[record_tail % RecordCap].end_position;
            if (end_position == Pending) {
                break;
            }
            if (auto& split = GpuSplit::Get(); split.Active()) {
                split.DrainTo(end_position, static_cast<u32>(Counter::PrepDrainOther));
            }
            Drop();
        }
    }

    void VerifyForward(Tegra::MemoryManager& memory, GPUVAddr addr, u64 size,
                       const Segments& read, bool exact) {
        // The bytes the front would forward (guest memory with the queued stores over it)
        // against guest memory now, which holds them already (inline; the pending ones are
        // not sent yet: a front read sends them first).
        if (!exact) {
            return;
        }
        const u64 bytes = (std::min<u64>)(size, 64_KiB);
        std::vector<u8> actual(bytes);
        memory.ReadBlockUnsafe(addr, actual.data(), bytes);
        std::vector<u8> expected = actual;
        OverlayRecords(read, expected.data(), bytes, true, record_tail);
        if (expected != actual) {
            const auto diff = std::mismatch(expected.begin(), expected.end(), actual.begin());
            NoteMismatch(Mismatch::Forward, [&] {
                const size_t offset = static_cast<size_t>(diff.first - expected.begin());
                return fmt::format("read {:#x}+{:#x}: forwarded byte {:#x} at +{:#x} is {:#x} in "
                                   "guest memory",
                                   addr, size, *diff.first, offset, *diff.second);
            });
        }
    }

    // ---- Front descriptor index: the live records by the device bytes they cover ----
    // Each range is in one level, the first whose keys it spans at most IndexMaxKeys of: 16-byte
    // granules, 256-byte blocks, pages; else (and every wildcard) the record is in index_wide.
    // A level's keys hash to lists of record positions, ascending (appended as records are
    // made, retired ones a prefix); a list may hold other keys' records too (the readers check
    // Overlaps). A merged store whose range moves up a level leaves its entries below, taken off
    // as later records there retire (the readers skip retired positions).
    struct IndexList {
        std::vector<u64> ids;
        size_t first{};
    };
    static constexpr size_t IndexLevels = 3; ///< Level IndexLevels: index_wide
    static constexpr std::array<u32, IndexLevels> IndexShift{4, 8, 12};
    static constexpr std::array<u64, IndexLevels> IndexMaxKeys{32, 32, BigPages};
    static constexpr std::array<u32, IndexLevels> IndexBits{16, 15, 14};
    /// The lists a read the index answers looks at, at most (else the scan).
    static constexpr size_t IndexMaxLists = 32;

    /// The live records the index found over a read: positions newest first, without repeats.
    struct IndexCursor {
        boost::container::small_vector<std::pair<const u64*, const u64*>, IndexMaxLists> lists;
        /// lists[0]'s end as IndexFind put index_wide there (null: not there).
        const u64* wide_end{};

        /// The positions Next took from index_wide so far (front_desc_wide_records).
        u64 WideTaken() const {
            return wide_end != nullptr ? static_cast<u64>(wide_end - lists[0].second) : 0;
        }

        /// The next position (~0: none left).
        u64 Next() {
            u64 best = ~0ULL;
            for (const auto& [begin, end] : lists) {
                if (begin != end && (best == ~0ULL || end[-1] > best)) {
                    best = end[-1];
                }
            }
            if (best != ~0ULL) {
                for (auto& [begin, end] : lists) {
                    if (begin != end && end[-1] == best) {
                        --end;
                    }
                }
            }
            return best;
        }
    };

    /// The keys of [begin, end) in `level`: an empty range [x, x) counts as byte x (Overlaps
    /// finds it inside a read around x).
    static std::pair<u64, u64> IndexKeys(size_t level, DAddr begin, DAddr end) {
        end = (std::max)(end, begin + 1);
        return {begin >> IndexShift[level], (end - 1) >> IndexShift[level]};
    }

    static size_t LevelOf(DAddr begin, DAddr end) {
        size_t level = 0;
        for (; level < IndexLevels; ++level) {
            const auto [first, last] = IndexKeys(level, begin, end);
            if (last - first < IndexMaxKeys[level]) {
                break;
            }
        }
        return level;
    }

    /// Calls `f` with the list of every key of [begin, end) in `level` (< IndexLevels).
    template <typename Lists, typename F>
    static void ForIndexKeys(Lists& lists, size_t level, DAddr begin, DAddr end, F&& f) {
        const auto [first, last] = IndexKeys(level, begin, end);
        for (u64 key = first; key <= last; ++key) {
            f(lists[static_cast<size_t>((key * 0x9E3779B97F4A7C15ULL) >> (64 - IndexBits[level]))]);
        }
    }

    static void IndexAppend(IndexList& list, u64 position) {
        if (list.ids.empty() || list.ids.back() != position) {
            list.ids.push_back(position);
        }
    }

    /// Takes the positions up to `position` (retired) off the front of `list`.
    static void IndexPop(IndexList& list, u64 position) {
        while (list.first < list.ids.size() && list.ids[list.first] <= position) {
            ++list.first;
        }
        if (list.first == list.ids.size()) {
            list.ids.clear();
            list.first = 0;
        } else if (list.first >= 32 && list.first * 2 >= list.ids.size()) {
            list.ids.erase(list.ids.begin(), list.ids.begin() + static_cast<ptrdiff_t>(list.first));
            list.first = 0;
        }
    }

    /// Calls `f` with each list record `position`'s ranges put it in (IndexAdd, IndexDrop).
    template <typename F>
    void ForRecordLists(const Record& record, F&& f) {
        bool wide = record.type == FootType::Wildcard;
        for (u32 i = 0; i < record.range_count && record.type != FootType::Wildcard; ++i) {
            const Range& range = RangeAt(record.range_first + i);
            const size_t level = LevelOf(range.begin, range.end);
            if (level == IndexLevels) {
                wide = true;
                continue;
            }
            ForIndexKeys(index_levels[level], level, range.begin, range.end, f);
        }
        if (wide) {
            f(index_wide);
        }
    }

    /// Record `position` was made (Push).
    void IndexAdd(u64 position, const Record& record) {
        ForRecordLists(record, [position](IndexList& list) { IndexAppend(list, position); });
    }

    /// Record `position` (the oldest) retires (Drop).
    void IndexDrop(u64 position, const Record& record) {
        ForRecordLists(record, [position](IndexList& list) { IndexPop(list, position); });
    }

    /// Record `position` (the newest) has its range [begin, old_end) grown to new_end (a merge).
    void IndexExtend(u64 position, DAddr begin, DAddr old_end, DAddr new_end) {
        const size_t was = LevelOf(begin, old_end);
        const size_t level = LevelOf(begin, new_end);
        if (level == IndexLevels) {
            IndexAppend(index_wide, position);
            return;
        }
        ForIndexKeys(index_levels[level], level, level == was ? old_end : begin, new_end,
                     [position](IndexList& list) { IndexAppend(list, position); });
    }

    /// The lists holding every live record that is a wildcard or over the read; false when that
    /// takes more than IndexMaxLists (the caller scans).
    bool IndexFind(const Segments& read, IndexCursor& cursor) const {
        cursor.lists.clear();
        bool fits = true;
        const auto add = [&](const IndexList& list) {
            const u64* const end = list.ids.data() + list.ids.size();
            const u64* const begin =
                std::lower_bound(list.ids.data() + list.first, end, record_tail);
            if (begin == end) {
                return;
            }
            if (cursor.lists.size() == IndexMaxLists) {
                fits = false;
                return;
            }
            cursor.lists.emplace_back(begin, end);
        };
        add(index_wide);
        cursor.wide_end = cursor.lists.empty() ? nullptr : cursor.lists[0].second;
        for (const Segment& segment : read) {
            for (size_t level = 0; level < IndexLevels && fits; ++level) {
                const auto [first, last] = IndexKeys(level, segment.begin, segment.end);
                if (last - first >= IndexMaxLists) {
                    return false;
                }
                ForIndexKeys(index_levels[level], level, segment.begin, segment.end, add);
            }
        }
        return fits;
    }

    struct Big {
        u64 record;
        DAddr begin;
        DAddr end;
    };
    /// A retired record's range whose write still waits for its fence callback.
    struct Awaiting {
        DAddr begin;
        DAddr end;
        u64 ticket;
    };

    std::vector<Record> records;
    u64 record_head{};
    u64 record_tail{};
    std::vector<Range> ranges;
    u64 range_head{};
    std::vector<u8> data;
    u64 data_head{};
    std::vector<u32> pages;
    u32 live_wildcards{};
    /// ... of them a draw's or a dispatch's (shader writes), and a copy's without a bound.
    u32 live_shader_wildcards{};
    u32 live_copy_unbounded{};
    std::vector<Big> bigs;
    size_t big_first{};
    std::deque<Awaiting> awaiting;
    std::vector<u32> awaiting_pages;
    u32 awaiting_bigs{};
    /// The front descriptor index.
    std::array<std::vector<IndexList>, IndexLevels> index_levels;
    IndexList index_wide;
    /// The last Check's read with live stores to overlay, and the records an overlay of it needs
    /// (front trim bit 2): [low, head).
    struct OverlayHint {
        bool valid;
        const Tegra::MemoryManager* memory;
        u64 mapping;
        GPUVAddr addr;
        u64 size;
        u64 low;
        u64 head;
    } overlay_hint{};
};

Ledger& GetLedger() {
    static Ledger ledger;
    return ledger;
}

bool DepsQueued(SignatureEntry& entry) {
    // The ledger is by device address, as the programs' entries are. Records are looked at once
    // (no record over the programs: later ones are), but the newest, which a store may extend.
    auto& ledger = GetLedger();
    if (entry.deps.empty() || ledger.Idle()) {
        return false;
    }
    if (ledger.CopyUnbounded()) {
        // A queued copy that may write anywhere (a DMA or a blit): may write program code.
        Nx2Perf::Add(Counter::PrepSigDepCopyPending);
        return true;
    }
    bool wild = false;
    for (const PrepProgramDep& dep : entry.deps) {
        if (ledger.KnownLive(dep.token->addr, dep.token->addr + dep.token->size,
                             entry.ledger_from, wild)) {
            return true;
        }
    }
    entry.ledger_from = ledger.Head() != 0 ? ledger.Head() - 1 : 0;
    if (wild) {
        Nx2Perf::Add(Counter::PrepSigDepWildPending);
    }
    return false;
}

/// Packets sent (front), all channels.
u64 packet_seq{};

// ---- Verify: the back's writes while a packet is applied ----

struct WriteCheck {
    FootType type{};
    u64 record_first{};
    u64 record_count{};
    u64 seq{};
    u8 kind{};
    const Tegra::MemoryManager* memory{};
} write_check;

// ---- State the packets carry ----

/// The draw manager's state but the inline indices, as words.
struct DrawPod {
    std::array<u32, 17> words{};
    bool operator==(const DrawPod&) const = default;
};
static_assert(sizeof(Maxwell3D::Regs::IndexBuffer) == 7 * sizeof(u32));
static_assert(sizeof(Maxwell3D::Regs::VertexBuffer) == 2 * sizeof(u32));

DrawPod MakeDrawPod(const Maxwell3D& maxwell3d) {
    const auto& manager = maxwell3d.draw_manager;
    const auto& state = manager.draw_state;
    DrawPod pod;
    pod.words[0] = static_cast<u32>(state.topology);
    pod.words[1] = static_cast<u32>(state.draw_mode);
    pod.words[2] = state.draw_indexed ? 1 : 0;
    pod.words[3] = state.base_index;
    std::memcpy(&pod.words[4], &state.vertex_buffer, sizeof(state.vertex_buffer));
    std::memcpy(&pod.words[6], &state.index_buffer, sizeof(state.index_buffer));
    pod.words[13] = state.base_instance;
    pod.words[14] = state.instance_count;
    pod.words[15] = state.drawn_instances;
    pod.words[16] = manager.instance_index;
    return pod;
}

void ApplyDrawPod(Maxwell3D& maxwell3d, const u32* words) {
    using DrawMode = Maxwell3D::DrawManager::DrawMode;
    auto& manager = maxwell3d.draw_manager;
    auto& state = manager.draw_state;
    state.topology = static_cast<Maxwell3D::Regs::PrimitiveTopology>(words[0]);
    state.draw_mode = static_cast<DrawMode>(words[1]);
    state.draw_indexed = words[2] != 0;
    state.base_index = words[3];
    std::memcpy(&state.vertex_buffer, &words[4], sizeof(state.vertex_buffer));
    std::memcpy(&state.index_buffer, &words[6], sizeof(state.index_buffer));
    state.base_instance = words[13];
    state.instance_count = words[14];
    state.drawn_instances = words[15];
    manager.instance_index = words[16];
}

struct IndirectPod {
    std::array<u32, 13> words{};
    bool operator==(const IndirectPod&) const = default;
};

IndirectPod MakeIndirectPod(const Maxwell3D& maxwell3d) {
    const auto& params = maxwell3d.draw_manager.indirect_state;
    IndirectPod pod;
    pod.words[0] = params.is_byte_count ? 1 : 0;
    pod.words[1] = params.is_indexed ? 1 : 0;
    pod.words[2] = params.include_count ? 1 : 0;
    const std::array<u64, 5> wide{params.count_start_address, params.indirect_start_address,
                                  params.buffer_size, params.max_draw_counts, params.stride};
    std::memcpy(&pod.words[3], wide.data(), sizeof(wide));
    return pod;
}

void ApplyIndirectPod(Maxwell3D& maxwell3d, const u32* words) {
    auto& params = maxwell3d.draw_manager.indirect_state;
    params.is_byte_count = words[0] != 0;
    params.is_indexed = words[1] != 0;
    params.include_count = words[2] != 0;
    std::array<u64, 5> wide;
    std::memcpy(wide.data(), &words[3], sizeof(wide));
    params.count_start_address = wide[0];
    params.indirect_start_address = wide[1];
    params.buffer_size = static_cast<size_t>(wide[2]);
    params.max_draw_counts = static_cast<size_t>(wide[3]);
    params.stride = static_cast<size_t>(wide[4]);
}

using TextureState = Maxwell3D::DrawManager::DrawTextureState;
static_assert(sizeof(TextureState) == 10 * sizeof(u32) &&
              std::is_trivially_copyable_v<TextureState>);
using Flags = Maxwell3D::DirtyState::Flags;
static_assert(sizeof(Flags) == 8 * sizeof(u32), "the dirty flags are copied as words");
using LaunchParams = KeplerCompute::LaunchParams;
static_assert(sizeof(LaunchParams) == 0x40 * sizeof(u32) &&
              std::is_trivially_copyable_v<LaunchParams>);

enum SyncFlag : u32 {
    SyncRegs3D = 1U << 0,
    SyncRegs3DFull = 1U << 1,
    SyncDirty = 1U << 2,
    SyncDraw = 1U << 3,
    SyncInline = 1U << 4,
    SyncIndirect = 1U << 5,
    SyncTexture = 1U << 6,
    SyncEngine = 1U << 7,
    SyncReplace = 1U << 8,
    SyncModes = 1U << 9,
    SyncRegsC = 1U << 10,
    SyncRegsCFull = 1U << 11,
    SyncLaunch = 1U << 12,
    SyncSegment = 1U << 13,
    SyncBinds = 1U << 14,
    SyncUboTags = 1U << 15,
    SyncRootTables = 1U << 16,
};

constexpr size_t NumStages = Maxwell3D::Regs::MaxShaderStage;
/// Words of a constant buffer store in a packet's op list: address, kept data position, size,
/// ledger record.
constexpr size_t StoreOpWords = 4;
/// Distinct storage ranges kept per stage for the stale bindings of draws that may not have set
/// it (a stage a draw sets holds that draw's, however many); past it the stage is unknown.
constexpr size_t MaxStaleRanges = 16;
/// Unknown program sets kept per stage until their signatures resolve it.
constexpr size_t MaxUnknownKeys = 4;
/// An unknown program set's draw (front): its GraphicsKey, and program_seq, the mapping
/// generation and removal_seq when it was sent. A signature resolves it when no mapping change
/// reached its programs since and each was registered by then, or later with no entry marked
/// or removed since (the address had no program then: one made later, while none is marked,
/// is the one the draw finds; another one there would be marked first): the draw ran (or runs)
/// with them.
struct UnknownKey {
    u64 key;
    u64 registered;
    u64 mapping;
    u64 removals;
};

/// 3D registers the back changes for itself during a draw (and puts back): not compared.
bool VerifySkips3D(u32 method) {
    return method == MAXWELL3D_REG_INDEX(provoking_vertex) ||
           method == MAXWELL3D_REG_INDEX(primitive_restart.enabled);
}

// ---- The store-driven uniform stream, front (UboTags, EDEN_NX2_UBO_TAGS) ----

bool UboTagsOn() {
    return Nx2Perf::ubo_tags != Nx2Perf::AbMode::Off;
}

/// Whether a query or release was ever sent for the device page (front_query_pages), and the
/// count of pages added (a slot's answer is kept while it stands).
bool UboQueryPage(u64 page);
u64 ubo_query_pages_added{};

/// Writes a fence callback makes after its packet ran (a record with a completion ticket), until
/// the ticket is done: the slots over one are tagged at every draw, and once more after it.
/// Front thread, every channel's: the channel whose draw meets a done one drops it for all,
/// which is enough because every other channel tags all of its slots when its next command list
/// starts or resumes (BeginCommandList), and no two channels' lists interleave without that.
struct UboOpenWrite {
    DAddr begin;
    DAddr end;
    u64 ticket;
};
std::vector<UboOpenWrite> ubo_open_writes;
/// Every ticket up to this one must be done before the slots' tags can be trusted again: too
/// many open fence writes were kept (0: none).
u64 ubo_all_until{};

/// A channel's graphics uniform slots as the front bound them: the device bytes the back's
/// small uniform bind may take again (BufferCacheRuntime::BindSmallUniformReusing keeps a slice
/// only for a range inside one device page, from the binding's first byte), and the slots to tag
/// in the next draw's packet. Everything that may change those bytes after the back looked at
/// them tags the slot: its bind, a constant buffer store and every other ledger record over
/// them (a wildcard and a DMA copy: every slot), a command list's start (other channels'
/// packets, guest CPU writes), and at every draw a write still to come at an unknown time (an
/// open fence write, a query page). A slot whose device bytes the front does not know for sure
/// is tagged at every draw until it is bound again: one bound where the front found no device
/// address, and one whose GPU addresses a mapping change touched since (the back resolved its
/// binding by its own time's mapping, which the front can't tell).
struct UboFront {
    struct Range {
        DAddr begin;
        DAddr end;
    };
    std::array<std::array<Range, UboTags::NumSlots>, UboTags::NumStages> ranges{};
    /// A tracked slot's bind tuple.
    struct Tuple {
        GPUVAddr address;
        u32 size;
    };
    std::array<std::array<Tuple, UboTags::NumSlots>, UboTags::NumStages> tuples{};
    /// Slots with a range.
    std::array<u32, UboTags::NumStages> tracked{};
    /// Slots tagged at every draw until bound again.
    std::array<u32, UboTags::NumStages> unsure{};
    /// Tracked slots over a query page: tagged at every draw.
    std::array<u32, UboTags::NumStages> query{};
    /// Slots to tag in the next draw's packet.
    std::array<u32, UboTags::NumStages> tags{~0U, ~0U, ~0U, ~0U, ~0U};
    /// A bound of the tracked ranges (grows; made again at a command list's start).
    DAddr low{~DAddr{}};
    DAddr high{};
    /// The slots whose range is in a device page stores went to lately (a slot's range lies in
    /// one page). Supersets: a slot bound there since is added (Bind), one bound elsewhere
    /// since keeps its bit and fails the range test. A title makes thousands of constant buffer
    /// stores a frame, most of them into a page no tracked slot or only a tagged one is in.
    struct StorePage {
        u64 page{~u64{}};
        std::array<u32, UboTags::NumStages> slots{};
    };
    std::array<StorePage, 4> store_pages{};
    /// The GPU and device mapping generations and the query page count the masks above are of.
    u64 mapping{};
    u64 device_mapping{};
    u64 query_pages{};

    void TagAll() {
        tags.fill(~0U);
    }

    /// The slot was bound or disabled.
    void Bind(size_t stage, u32 slot, const Tegra::MemoryManager& memory, bool enabled,
              GPUVAddr address, u32 size) {
        if (stage >= UboTags::NumStages || slot >= UboTags::NumSlots) {
            return;
        }
        const u32 bit = 1U << slot;
        if (enabled && (tracked[stage] & bit) != 0 && tuples[stage][slot].address == address &&
            tuples[stage][slot].size == size) {
            // The tuple it has: the back resolves the same binding again (a mapping change
            // since is seen at the draw, by Take and by the back's generation check), and the
            // bytes are the ones the slot's tag already speaks for.
            return;
        }
        tags[stage] |= bit;
        tracked[stage] &= ~bit;
        unsure[stage] &= ~bit;
        query[stage] &= ~bit;
        if (!enabled || size == 0) {
            return; // the back binds nothing
        }
        const std::optional<DAddr> device = memory.GpuToCpuAddress(address);
        if (!device) {
            unsure[stage] |= bit;
            return;
        }
        const DAddr begin = *device;
        const DAddr end = (std::min)(begin + size, (begin | 0xfff) + 1);
        if (memory.DeviceMultiMapped(begin, end - begin)) [[unlikely]] {
            // The same backing page under a second device address: a write through that one
            // is not over this range.
            unsure[stage] |= bit;
            return;
        }
        ranges[stage][slot] = {begin, end};
        tuples[stage][slot] = {address, size};
        tracked[stage] |= bit;
        if (StorePage& kept = store_pages[(begin >> 12) % store_pages.size()];
            kept.page == begin >> 12) {
            kept.slots[stage] |= bit;
        }
        low = (std::min)(low, begin);
        high = (std::max)(high, end);
        if (ubo_query_pages_added != 0 && UboQueryPage(begin >> 12)) {
            query[stage] |= bit;
        }
    }

    /// A queued write over device bytes [begin, end).
    bool NoteWrite(DAddr begin, DAddr end) {
        if (end <= low || high <= begin) {
            return false;
        }
        bool hit = false;
        if (const u64 page = begin >> 12; (end - 1) >> 12 == page) {
            // Inside one page: only the slots there.
            StorePage& kept = store_pages[page % store_pages.size()];
            if (kept.page != page) {
                kept.page = page;
                for (size_t stage = 0; stage < UboTags::NumStages; ++stage) {
                    kept.slots[stage] = 0;
                    for (u32 mask = tracked[stage]; mask != 0; mask &= mask - 1) {
                        const u32 slot = static_cast<u32>(std::countr_zero(mask));
                        if (ranges[stage][slot].begin >> 12 == page) {
                            kept.slots[stage] |= 1U << slot;
                        }
                    }
                }
            }
            for (size_t stage = 0; stage < UboTags::NumStages; ++stage) {
                for (u32 mask = kept.slots[stage] & tracked[stage] & ~tags[stage]; mask != 0;
                     mask &= mask - 1) {
                    const Range& range = ranges[stage][std::countr_zero(mask)];
                    if (range.begin < end && begin < range.end) {
                        tags[stage] |= mask & (~mask + 1);
                        hit = true;
                    }
                }
            }
            return hit;
        }
        for (size_t stage = 0; stage < UboTags::NumStages; ++stage) {
            for (u32 mask = tracked[stage] & ~tags[stage]; mask != 0; mask &= mask - 1) {
                const Range& range = ranges[stage][std::countr_zero(mask)];
                if (range.begin < end && begin < range.end) {
                    tags[stage] |= mask & (~mask + 1);
                    hit = true;
                }
            }
        }
        return hit;
    }

    /// A draw's packet: the slots to tag, which start over. Returns the mapping generation (GPU
    /// and device mappings) the tags are of: every range and store up to here was resolved by it or tagged all (the
    /// branch below). The back tags every slot when the mapping moved on before it runs the
    /// packet (its stores and bindings then resolve by another mapping than the front's); what
    /// the front resolves after this point is covered by the next draw's generation.
    u64 Take(const Tegra::MemoryManager& memory, std::array<u32, UboTags::NumStages>& out) {
        const u64 generation = memory.MappingGeneration();
        const u64 device_generation = memory.DeviceMappingGeneration();
        if (generation != mapping || device_generation != device_mapping) [[unlikely]] {
            // A write a fence callback still has to make resolves its address when it runs:
            // the bytes kept for it may not be the ones it writes. Every slot until it is done.
            for (const UboOpenWrite& write : ubo_open_writes) {
                ubo_all_until = (std::max)(ubo_all_until, write.ticket);
            }
        }
        if (device_generation != device_mapping) [[unlikely]] {
            // Device mappings changed: a slot's backing page may now have a second device
            // address (or other bytes behind it).
            for (size_t stage = 0; stage < UboTags::NumStages; ++stage) {
                for (u32 mask = tracked[stage]; mask != 0; mask &= mask - 1) {
                    const u32 slot = static_cast<u32>(std::countr_zero(mask));
                    const Range& range = ranges[stage][slot];
                    if (memory.DeviceMultiMapped(range.begin, range.end - range.begin)) {
                        tracked[stage] &= ~(1U << slot);
                        query[stage] &= ~(1U << slot);
                        unsure[stage] |= 1U << slot;
                    }
                }
            }
            device_mapping = device_generation;
            TagAll();
            Nx2Perf::Add(Counter::UbsFrontRemap);
        }
        if (generation != mapping) [[unlikely]] {
            // Slots whose GPU addresses the changes touched: the back's binding may be of the
            // old or the new mapping.
            for (size_t stage = 0; stage < UboTags::NumStages; ++stage) {
                for (u32 mask = tracked[stage]; mask != 0; mask &= mask - 1) {
                    const u32 slot = static_cast<u32>(std::countr_zero(mask));
                    if (!memory.MappingUnchangedSince(mapping, generation,
                                                      tuples[stage][slot].address,
                                                      tuples[stage][slot].size)) {
                        tracked[stage] &= ~(1U << slot);
                        query[stage] &= ~(1U << slot);
                        unsure[stage] |= 1U << slot;
                    }
                }
            }
            mapping = generation;
            TagAll();
            Nx2Perf::Add(Counter::UbsFrontRemap);
        }
        if (ubo_query_pages_added != query_pages) [[unlikely]] {
            query_pages = ubo_query_pages_added;
            for (size_t stage = 0; stage < UboTags::NumStages; ++stage) {
                query[stage] = 0;
                for (u32 mask = tracked[stage]; mask != 0; mask &= mask - 1) {
                    const u32 slot = static_cast<u32>(std::countr_zero(mask));
                    if (UboQueryPage(ranges[stage][slot].begin >> 12)) {
                        query[stage] |= 1U << slot;
                    }
                }
            }
        }
        if (!ubo_open_writes.empty()) [[unlikely]] {
            u32 hits = 0;
            std::erase_if(ubo_open_writes, [&](const UboOpenWrite& write) {
                hits += NoteWrite(write.begin, write.end) ? 1 : 0;
                // Done: its bytes landed before this packet is run, which looks at them.
                return TicketDone(write.ticket);
            });
            if (hits != 0) {
                Nx2Perf::Add(Counter::UbsFrontAsync, hits);
            }
        }
        if (!Nx2Perf::ubo_cpu_once || ubo_all_until != 0) [[unlikely]] {
            TagAll();
            if (ubo_all_until != 0 && TicketDone(ubo_all_until)) {
                ubo_all_until = 0;
            }
        }
        for (size_t stage = 0; stage < UboTags::NumStages; ++stage) {
            out[stage] = tags[stage] | unsure[stage] | query[stage];
            tags[stage] = 0;
        }
        // Both only grow: the sum moves when either does.
        return generation + device_generation;
    }
};

/// The ledger records from `first` on (a packet's footprint, just added) against the slots.
void UboNoteRecords(UboFront& ubo, const Ledger& ledger, u64 first) {
    u32 writes = 0;
    for (u64 index = first; index < ledger.Head(); ++index) {
        const Ledger::Record* const record = ledger.Find(index);
        // No ranges: a wildcard without a bound, or a writer whose GPU range had no device
        // address when the front resolved it (the back resolves it later).
        if (record == nullptr || record->range_count == 0) {
            ubo.TagAll();
            Nx2Perf::Add(Counter::UbsFrontWild);
            if (record != nullptr && record->ticket != 0) {
                // Lands anywhere, at its fence: no slot's tag stands until then.
                ubo_all_until = (std::max)(ubo_all_until, record->ticket);
            }
            continue;
        }
        for (u32 i = 0; i < record->range_count; ++i) {
            const Ledger::Range& range = ledger.RangeAt(record->range_first + i);
            writes += ubo.NoteWrite(range.begin, range.end) ? 1 : 0;
            if (record->ticket != 0) {
                ubo_open_writes.push_back({range.begin, range.end, record->ticket});
            }
        }
        if (record->ticket != 0 && ubo_open_writes.size() > 256) [[unlikely]] {
            // No draw took them (a channel that only signals fences): the done ones go; if
            // that is not enough, every slot is tagged until the newest one is done.
            std::erase_if(ubo_open_writes,
                          [](const UboOpenWrite& write) { return TicketDone(write.ticket); });
            if (ubo_open_writes.size() > 256) {
                ubo_all_until = (std::max)(ubo_all_until, record->ticket);
                ubo_open_writes.clear();
            }
        }
    }
    if (writes != 0) {
        Nx2Perf::Add(Counter::UbsFrontWrites, writes);
    }
}

} // Anonymous namespace

struct PrepChannel::Sent {
    DrawPod draw{};
    bool draw_valid{};
    IndirectPod indirect{};
    bool indirect_valid{};
    TextureState texture{};
    bool texture_valid{};
    u32 engine_state{~0U};
    bool replace_nonempty{};
    size_t inline_size{};
    u32 native3d{~0U};
    u32 native_compute{~0U};

    // Front: the constant buffer stores (StoreOpWords each, bytes in the ledger) and binds the
    // next packet carries: they need no packet of their own.
    std::vector<u64> ops;
    GPUVAddr pending_begin{~GPUVAddr{}};
    GPUVAddr pending_end{};
    size_t pending_bytes{};
    std::array<u32, NumStages> bind_dirty{};
    bool binds_dirty{};
    /// Front: the uniform slots' tags (EDEN_NX2_UBO_TAGS).
    UboFront ubo;

    // Front: storage ranges whose written bindings a stage may still hold (a pipeline keeps the
    // bindings of the stages its Spec does not set, and the buffer cache updates all stages at
    // each draw); bits: the stages whose ones are unknown (an unknown program set ran).
    std::array<boost::container::small_vector<AddrRange, 4>, NumStages> stale;
    u8 stale_unknown{};
    /// The unknown program sets that may have left a stage's bindings, while its stale_unknown
    /// bit is set; `stale_lost`: more than fit (only a configuring draw clears).
    std::array<boost::container::small_vector<UnknownKey, MaxUnknownKeys>, NumStages>
        unknown_keys;
    u8 stale_lost{};

    /// Front: what the back's accepted native indirect preflights checked, by program set
    /// (NativeKey), and the storage bindings they made, by BindingKey (CanUseNativeDrawIndirect).
    std::unordered_map<u64, VideoCore::NativeIndirectProof> native_footprints;
    std::unordered_map<u64, std::pair<GPUVAddr, u32>> native_bindings;
    /// Front: device ranges of guest ranges, by address, size and mapping (FrontAliases).
    struct Segments {
        u64 generation;
        GPUVAddr address;
        u64 size;
        bool mapped;
        boost::container::small_vector<std::pair<DAddr, u64>, 4> ranges;
    };
    std::unordered_map<u64, Segments> native_segments;
    u64 native_tokens{};

    /// Back: scratch for block-linear uploads and stores across the ledger's end.
    Common::ScratchBuffer<u8> upload_scratch;
    Common::ScratchBuffer<u8> store_scratch;
};

struct PrepChannel::Head {
    PrepChannel* self;
    u32 flags;
    u8 kind;
    u8 foot_type;
    u16 closure_words;
    u32 sync_words;
    u32 data_bytes;
    u32 op_words;
    u32 record_count;
    u64 seq;
    u64 record_first;
};
static_assert(sizeof(PrepChannel::Head) % sizeof(u64) == 0);

namespace {
constexpr size_t HeadWords = sizeof(PrepChannel::Head) / sizeof(u64);

bool WorkerOn() {
    return GetPrepMode() == PrepMode::Worker;
}

/// Device pages (4 KiB) a query or release (a report, a payload, a DMA semaphore, a reduction)
/// may ever have written (front only): an MME DMA read elsewhere has no report write to wait for.
std::unordered_set<u64> front_query_pages;

bool UboQueryPage(u64 page) {
    return front_query_pages.contains(page);
}

/// A query or release over [addr, addr + bytes) of `memory` was sent (worker: its report may be
/// written later; inline, kept for the uniform slots' tags only).
void NoteQueryPages(const Tegra::MemoryManager& memory, GPUVAddr addr, u64 bytes) {
    if (!WorkerOn() && !UboTagsOn()) {
        return;
    }
    Segments segments;
    ToDevice(memory, addr, bytes, segments);
    for (const Segment& segment : segments) {
        for (u64 page = segment.begin >> 12; page <= (segment.end - 1) >> 12; ++page) {
            if (front_query_pages.insert(page).second) {
                ++ubo_query_pages_added;
            }
        }
    }
}
} // Anonymous namespace

bool PrepChannel::Wanted() {
    static const bool wanted = [] {
        if (Settings::values.renderer_backend.GetValue() != Settings::RendererBackend::Vulkan) {
            LOG_INFO(HW_GPU, "Draw prep needs the Vulkan renderer: off");
            return false;
        }
        LOG_INFO(HW_GPU, "Draw prep: {} (rasterizer calls as ordered packets, lag {})",
                 VerifyOn() ? "verify" : "worker", LagPackets());
        return true;
    }();
    return wanted;
}

PrepChannel::PrepChannel(Tegra::Control::ChannelState& channel_,
                         VideoCore::RasterizerInterface& real_)
    : channel{channel_}, real{real_}, system{channel_.payload->dma_pusher.system},
      memory_manager{*channel_.memory_manager}, front3d{channel_.payload->maxwell_3d},
      front_compute{channel_.payload->kepler_compute},
      back3d{std::make_unique<Maxwell3D>(memory_manager)},
      back_compute{std::make_unique<KeplerCompute>(memory_manager)},
      back_dma{std::make_unique<MaxwellDMA>(memory_manager)},
      back_2d{std::make_unique<Tegra::Engines::Fermi2D>(memory_manager)},
      sent{std::make_unique<Sent>()} {
    // The mirrors are what the rasterizer and its caches read; they run no methods.
    back3d->BindRasterizer(&real);
    back_compute->BindRasterizer(&real);
    back_dma->BindRasterizer(&real);
    back_2d->BindRasterizer(&real);
    auto& payload = *channel.payload;
    front3d.prep = this;
    front3d.prep_regs = &touched3d;
    front3d.prep_draw_touched = true;
    front_compute.prep = this;
    front_compute.prep_regs = &touched_compute;
    payload.maxwell_dma.prep = this;
    payload.fermi_2d.prep = this;
    payload.dma_pusher.prep = this;
    g_prep_publish.store(true, std::memory_order_relaxed);
}

PrepChannel::~PrepChannel() = default;

void PrepChannel::StartQueue() {
    auto& split = GpuSplit::Get();
    if (split.Queued()) [[likely]] {
        return;
    }
    // Before the back thread starts: it calls the hook.
    split.SetService(
        [](void* user) {
            static_cast<VideoCore::RasterizerInterface*>(user)->ServiceSubmitRequest();
        },
        &real);
    const bool worker = WorkerOn();
    split.Start(system, worker);
    if (worker) {
        split.SetLagCap(LagPackets());
        // This thread (the GPU thread) no longer records GPU work: its reads of pending direct
        // GPU writes ask the back to submit them, then wait (DirectMemory::ReadPending).
        Common::Nx2Direct::t_reader_mode = Common::Nx2Direct::ReaderMode::Front;
        LOG_INFO(HW_GPU, "Draw prep: back thread started");
    }
}

namespace {
/// Acquire forwarding (and the EDEN_NX2_HANDOFF_STATS hs_* counters): a front-side value chain
/// for fenced reductions (words not direct at the front, whose old value only the back reads, at
/// the reduction's fence). The front folds each reduction into the word's chain value in program
/// order; the back checks the base it reads and the value it makes against it, and its latest
/// result seeds the chain where none is known. A queued write that may change the word drops
/// the chain (ChainNoteWrite). Parked acquires gated on such a reduction ask whether the chain
/// value meets them (Puller::CanResumeAcquire).
struct ChainSlot {
    std::atomic<DAddr> device{}; ///< 0: free (the front inserts, the back only looks up)
    std::atomic<u64> done{};     ///< The back's latest result: reduction number << 32 | value
    std::atomic<u32> mismatch{}; ///< The back's failed checks and flips over the word
    std::atomic<u32> drops{};    ///< The front's drops by a queued writer (ChainDrop)
};
std::array<ChainSlot, 512> chain_slots;

/// Bumped by PrepSessionReset: slots are keyed with it (ChainSlotFor).
std::atomic<u32> chain_generation{};

/// The session (chain_generation's low 16 bits) a failed or missing check of a prediction turned
/// forwarding off for (none: ~0); a late fence callback of an older session can't turn it off for
/// the current one.
std::atomic<u32> forward_killed_generation{~0U};

/// Front: the ring end of the newest gate a forward acted on (0: none, or the back passed it).
u64 forward_window_end{};

/// The slot of `device` in this session (keyed with chain_generation: an old session's late
/// fence callback only writes its own session's slots).
ChainSlot* ChainSlotFor(DAddr device_addr) {
    const DAddr device =
        device_addr | (DAddr{chain_generation.load(std::memory_order_relaxed) & 0xffff} << 48);
    const size_t start = (device >> 2) * 0x9E3779B97F4A7C15ULL >> 55;
    for (size_t probe = 0; probe < chain_slots.size(); ++probe) {
        ChainSlot& slot = chain_slots[(start + probe) % chain_slots.size()];
        const DAddr key = slot.device.load(std::memory_order_acquire);
        if (key == device) {
            return &slot;
        }
        if (key == 0) {
            slot.device.store(device, std::memory_order_release);
            return &slot;
        }
    }
    return nullptr;
}

/// The session `slot` was keyed in.
u32 ChainSlotGeneration(const ChainSlot& slot) {
    return static_cast<u32>(slot.device.load(std::memory_order_relaxed) >> 48);
}

u32 ChainGeneration() {
    return chain_generation.load(std::memory_order_relaxed) & 0xffff;
}

struct ValueChain {
    ChainSlot* slot{};
    u32 value{};
    bool valid{};
    u32 sent{};         ///< Fenced reductions sent over the word
    u32 reseed_after{}; ///< A seed needs the back's result of at least this reduction
    u32 mismatch_seen{};
    u64 last_ticket{};      ///< The completion ticket of the last one sent
    u64 forwarded_ticket{}; ///< ... of the last one sent when a forward on the word acted
};
/// Front only, sorted by device address (few words: a search per reduction, park and write).
std::vector<std::pair<DAddr, ValueChain>> value_chains;

ValueChain* ChainFind(DAddr device) {
    const auto it = std::ranges::lower_bound(value_chains, device, {},
                                             &std::pair<DAddr, ValueChain>::first);
    return it != value_chains.end() && it->first == device ? &it->second : nullptr;
}

ValueChain* ChainInsert(DAddr device, ChainSlot* slot) {
    const auto it = std::ranges::lower_bound(value_chains, device, {},
                                             &std::pair<DAddr, ValueChain>::first);
    ValueChain& chain = value_chains.insert(it, {device, ValueChain{}})->second;
    chain.slot = slot;
    chain.mismatch_seen = slot->mismatch.load(std::memory_order_relaxed);
    chain_words = value_chains.size();
    return &chain;
}

/// A write that may change the word: no value until the back's result of a reduction sent after
/// it seeds one. A `writer` over the word (not a wildcard) may run on the back before the fences
/// of the reductions sent before it: their failed checks are not mispredictions (ChainBackCheck).
void ChainDrop(ValueChain& chain, bool writer) {
    chain.valid = false;
    chain.reseed_after = chain.sent + 1;
    if (writer) {
        chain.slot->drops.fetch_add(1, std::memory_order_release);
    }
}

/// The back's failed checks drop the chain value; without one, the back's result of the last sent
/// reduction seeds it (none in flight, none older than a write that dropped it).
void ChainRefresh(ValueChain& chain) {
    const u32 mismatch = chain.slot->mismatch.load(std::memory_order_acquire);
    if (mismatch != chain.mismatch_seen) {
        chain.mismatch_seen = mismatch;
        if (chain.valid) {
            chain.valid = false;
            Nx2Perf::Add(Counter::HsChainMismatchDrops);
        }
    }
    if (chain.valid) {
        return;
    }
    const u64 done = chain.slot->done.load(std::memory_order_acquire);
    const u32 number = static_cast<u32>(done >> 32);
    if (number != 0 && number == chain.sent && number >= chain.reseed_after) {
        chain.value = static_cast<u32>(done);
        chain.valid = true;
        Nx2Perf::Add(Counter::HsChainSeeds);
    }
}

/// A prediction of session `generation` failed its check or went unchecked, or a writer overtook
/// a forwarded reduction: loud, and forwarding stays off for the session (a failure latch, the
/// harness fails the run).
void ChainKill(u32 generation, const std::string& what) {
    if (forward_killed_generation.exchange(generation, std::memory_order_relaxed) != generation) {
        Nx2Perf::Add(Counter::AcqFwdKilled);
        LOG_ERROR(HW_GPU, "Acquire forwarding off until the session ends: {}", what);
    }
    LatchPrepFailure(fmt::format("acquire forwarding: {}", what));
}

/// A fenced reduction's prediction, handed to the back by its completion ticket (a table, so
/// the reduction's packet keeps its size).
struct ChainEntry {
    ChainSlot* slot{};
    u32 number{};
    bool predicted{};
    u32 base{};
    u32 value{};
    u32 drops{}; ///< The slot's drops when it was sent
};

/// Back: a reduction's check against the chain (`entry.predicted`: it had a value) and, unless
/// it `flipped` to the direct path (its write lands later), its result for the seeds.
void ChainBackCheck(const ChainEntry& entry, u32 base, u32 value, GPUVAddr address, u32 op,
                    u32 payload, bool flipped) {
    if (entry.predicted) {
        Nx2Perf::Add(Counter::HsRedChecked);
        Nx2Perf::Add(Counter::AcqFwdRedChecked);
        if (base != entry.base) {
            Nx2Perf::Add(Counter::HsRedBaseDiff);
            Nx2Perf::Add(Counter::AcqFwdBaseDiff);
        }
        if (value != entry.value) {
            Nx2Perf::Add(Counter::HsRedMismatch);
            Nx2Perf::Add(Counter::AcqFwdMispredict);
        }
        if (base != entry.base || value != entry.value) [[unlikely]] {
            entry.slot->mismatch.fetch_add(1, std::memory_order_release);
            // A writer queued after it over the word dropped the chain: the ring ran it before
            // this fence (as without forwarding; a forward that let it overtake is caught at the
            // front, ChainWriteHazard). Wildcards don't explain a failed check.
            const bool reordered =
                entry.slot->drops.load(std::memory_order_acquire) != entry.drops;
            const std::string what = fmt::format(
                "reduction {} at {:#x} (op {}, payload {:#x}{}{}) read {:#x} (chain {:#x}), made "
                "{:#x} (chain {:#x})",
                entry.number, address, op, payload, flipped ? ", flipped to direct" : "",
                reordered ? ", a later write dropped the chain" : "", base, entry.base, value,
                entry.value);
            static std::atomic<u32> logged{};
            if (logged.fetch_add(1, std::memory_order_relaxed) < 32) {
                LOG_WARNING(HW_GPU, "Value chain: {}", what);
            }
            if (reordered) {
                Nx2Perf::Add(Counter::AcqFwdReordered);
            } else {
                ChainKill(ChainSlotGeneration(*entry.slot), what);
            }
        }
    }
    if (flipped) {
        // Its payload write lands later: the front drops the chain value (not counted as a
        // failed check) and the seeds wait for a fenced result.
        entry.slot->mismatch.fetch_add(1, std::memory_order_release);
        Nx2Perf::Add(Counter::HsChainWrDirect);
        Nx2Perf::Add(Counter::AcqFwdFlip);
        Nx2Perf::Add(Counter::AcqFwdDropsDirect);
        return;
    }
    // EDEN_NX2_HANDOFF_STATS: totals since boot now and then (soaks run past the perf window's
    // frame lines).
    static std::atomic<u32> checks{};
    if (Nx2Perf::HandoffStats() &&
        (checks.fetch_add(1, std::memory_order_relaxed) & 4095) == 4095) {
        const auto total = [](Counter counter) {
            return Nx2Perf::counters.values[static_cast<size_t>(counter)].load(
                std::memory_order_relaxed);
        };
        LOG_INFO(HW_GPU,
                 "hs_total fenced={} predicted={} unseeded={} checked={} mismatch={} "
                 "base_diff={} parks={} gated={} chain={} pass={} pass_gated={} park_ns={} "
                 "park_ns_gated={} park_ns_pass={} park_ns_pass_gated={} wr_release={} "
                 "wr_other={} wr_direct={}",
                 total(Counter::HsRedFenced), total(Counter::HsRedPredicted),
                 total(Counter::HsRedUnseeded), total(Counter::HsRedChecked),
                 total(Counter::HsRedMismatch), total(Counter::HsRedBaseDiff),
                 total(Counter::HsParks), total(Counter::HsParksGated),
                 total(Counter::HsParksChain), total(Counter::HsParksPass),
                 total(Counter::HsParksPassGated), total(Counter::HsParkNs),
                 total(Counter::HsParkNsGated), total(Counter::HsParkNsPass),
                 total(Counter::HsParkNsPassGated), total(Counter::HsChainWrRelease),
                 total(Counter::HsChainWrOther), total(Counter::HsChainWrDirect));
    }
    u64 seen = entry.slot->done.load(std::memory_order_relaxed);
    const u64 done = (u64{entry.number} << 32) | value;
    while (static_cast<u32>(seen >> 32) < entry.number &&
           !entry.slot->done.compare_exchange_weak(seen, done, std::memory_order_release,
                                                   std::memory_order_relaxed)) {
    }
}

/// One table entry per ticket slot, all fields atomic: the ticket is stored last (release) and
/// checked again after the fields are read (a seqlock over atomics).
struct ChainPending {
    std::atomic<u64> ticket{};
    std::atomic<u32> number{};
    std::atomic<u64> values{};  ///< base << 32 | value
    std::atomic<u32> drops{};
    std::atomic<uintptr_t> slot{}; ///< ChainSlot*, bit 0: predicted
};
std::array<ChainPending, 8192> chain_pending;

void ChainPut(u64 ticket, const ChainEntry& entry) {
    ChainPending& pending = chain_pending[ticket % chain_pending.size()];
    pending.ticket.store(0, std::memory_order_relaxed);
    std::atomic_thread_fence(std::memory_order_release);
    pending.number.store(entry.number, std::memory_order_relaxed);
    pending.values.store((u64{entry.base} << 32) | entry.value, std::memory_order_relaxed);
    pending.drops.store(entry.drops, std::memory_order_relaxed);
    pending.slot.store(reinterpret_cast<uintptr_t>(entry.slot) | (entry.predicted ? 1 : 0),
                       std::memory_order_relaxed);
    pending.ticket.store(ticket, std::memory_order_release);
}

/// Back, at the reduction's packet (published after ChainPut): its entry, or none.
ChainEntry ChainTake(u64 ticket) {
    ChainPending& pending = chain_pending[ticket % chain_pending.size()];
    if (pending.ticket.load(std::memory_order_acquire) != ticket) {
        return {};
    }
    const u32 number = pending.number.load(std::memory_order_relaxed);
    const u64 values = pending.values.load(std::memory_order_relaxed);
    const u32 drops = pending.drops.load(std::memory_order_relaxed);
    const uintptr_t slot = pending.slot.load(std::memory_order_relaxed);
    std::atomic_thread_fence(std::memory_order_acquire);
    // Overwritten meanwhile (8192 reductions later): none.
    if (pending.ticket.load(std::memory_order_relaxed) != ticket) {
        return {};
    }
    return {.slot = reinterpret_cast<ChainSlot*>(slot & ~uintptr_t{1}),
            .number = number,
            .predicted = (slot & 1) != 0,
            .base = static_cast<u32>(values >> 32),
            .value = static_cast<u32>(values),
            .drops = drops};
}

/// A write over a chain word queued before a reduction a forward on it passed wrote: the back
/// may run it first (the reduction's fence callback writes later), which a latch resume would not
/// allow. Loud.
void ChainWriteHazard(const ValueChain& chain, DAddr device) {
    if (chain.forwarded_ticket == 0 || TicketDone(chain.forwarded_ticket)) [[likely]] {
        return;
    }
    Nx2Perf::Add(Counter::AcqFwdWriteHazards);
    ChainKill(ChainGeneration(), fmt::format("a write over {:#x} was queued before the forwarded "
                                             "reduction (ticket {}) wrote",
                                             device, chain.forwarded_ticket));
}

/// Front, from the ledger (Ledger::Push, a merged store): a queued write's device ranges, draw
/// prep's own reductions excepted. An unbounded wildcard drops every chain; a bounded one, a
/// release, store or other writer over a chain word drops that chain.
void ChainNoteWrite(FootType type, std::span<const AddrRange> device) {
    const bool wildcard = type == FootType::Wildcard;
    if (wildcard && device.empty()) {
        for (auto& entry : value_chains) {
            ChainDrop(entry.second, false);
        }
        Nx2Perf::Add(Counter::HsChainWrWild);
        Nx2Perf::Add(Counter::AcqFwdDropsWild);
        return;
    }
    for (const auto& [begin, end] : device) {
        // The words whose 4 bytes overlap [begin, end).
        auto it = std::ranges::lower_bound(value_chains, begin < 3 ? DAddr{0} : begin - 3, {},
                                           &std::pair<DAddr, ValueChain>::first);
        for (; it != value_chains.end() && it->first < end; ++it) {
            ValueChain& chain = it->second;
            ChainDrop(chain, !wildcard);
            Nx2Perf::Add(wildcard                       ? Counter::HsChainWrWild
                         : type == FootType::Release ? Counter::HsChainWrRelease
                                                     : Counter::HsChainWrOther);
            Nx2Perf::Add(wildcard ? Counter::AcqFwdDropsWild : Counter::AcqFwdDropsWriter);
            if (!wildcard) {
                ChainWriteHazard(chain, it->first);
            }
        }
    }
}
} // Anonymous namespace

std::optional<u32> PrepChainValue(DAddr device) {
    ValueChain* const chain = ChainFind(device);
    if (chain == nullptr) {
        return std::nullopt;
    }
    ChainRefresh(*chain);
    return chain->valid ? std::optional<u32>{chain->value} : std::nullopt;
}

bool PrepForwardKilled() {
    return forward_killed_generation.load(std::memory_order_relaxed) == ChainGeneration();
}

void PrepForwardActed(DAddr device, u64 gate) {
    forward_window_end = (std::max)(forward_window_end, gate);
    if (ValueChain* const chain = ChainFind(device)) {
        chain->forwarded_ticket = chain->last_ticket;
    }
}

template <typename Func>
u64 PrepChannel::Emit(Kind kind, const Func& func, std::span<const u8> data,
                      const Footprint* footprint) {
    static_assert(std::is_trivially_copyable_v<Func> && alignof(Func) <= alignof(u64));
    BurnDraw(burn_front, kind <= Kind::DrawTexture, Counter::PrepBurnFrontN);
    static u32 timing_tick{};
    const u32 timing = TimingMask();
    const bool timed = timing != ~0U && (++timing_tick & timing) == 0;
    const u64 start = timed ? NowNs() : 0;
    const bool gpu_kind = kind == Kind::Draw || kind == Kind::DrawIndirect ||
                          kind == Kind::DrawTexture || kind == Kind::Clear ||
                          kind == Kind::Dispatch;
    const Origin origin = next_origin != 0 ? static_cast<Origin>(next_origin)
                          : gpu_kind       ? Origin::Gpu
                                           : Origin::Other;
    next_origin = 0;
    const u64 ticket = std::exchange(next_ticket, 0);
    StartQueue();
    CaptureSync(kind);
    auto& ops = sent->ops;
    constexpr size_t closure_words = (sizeof(Func) + sizeof(u64) - 1) / sizeof(u64);
    const size_t sync_words = (staging.size() + 1) / 2;
    const size_t op_words = ops.size();
    const size_t data_words = (data.size() + sizeof(u64) - 1) / sizeof(u64);
    const size_t words = HeadWords + sync_words + op_words + closure_words + data_words;
    auto& split = GpuSplit::Get();
    u64* const payload = split.BeginPacket(&Thunk<Func>, words);
    const u64 seq = ++packet_seq;
    const u64 end_position = split.WritePosition() + 2 + words;
    static const Footprint none{};
    const Footprint& foot = footprint != nullptr ? *footprint : none;
    auto& ledger = GetLedger();
    const u64 record_first = op_words != 0 ? ops[3] : ledger.Head();
    for (size_t i = 0; i < op_words; i += StoreOpWords) {
        ledger.SetEnd(ops[i + 3], end_position);
    }
    const u64 added_first = ledger.Head();
    ledger.Add(seq, end_position, memory_manager, foot, data, origin, ticket);
    if (foot.type != FootType::None && UboTagsOn()) {
        UboNoteRecords(sent->ubo, ledger, added_first);
    }
    const Head head{
        .self = this,
        .flags = staging_flags,
        .kind = static_cast<u8>(kind),
        .foot_type = static_cast<u8>(foot.type),
        .closure_words = static_cast<u16>(closure_words),
        .sync_words = static_cast<u32>(staging.size()),
        .data_bytes = static_cast<u32>(data.size()),
        .op_words = static_cast<u32>(op_words),
        .record_count = static_cast<u32>(ledger.Head() - record_first),
        .seq = seq,
        .record_first = record_first,
    };
    std::memcpy(payload, &head, sizeof(head));
    u64* out = payload + HeadWords;
    if (!staging.empty()) {
        out[sync_words - 1] = 0;
        std::memcpy(out, staging.data(), staging.size() * sizeof(u32));
    }
    out += sync_words;
    if (op_words != 0) {
        std::memcpy(out, ops.data(), op_words * sizeof(u64));
        out += op_words;
        ops.clear();
        sent->pending_begin = ~GPUVAddr{};
        sent->pending_end = 0;
        sent->pending_bytes = 0;
    }
    std::memcpy(out, &func, sizeof(Func));
    out += closure_words;
    if (!data.empty()) {
        out[data_words - 1] = 0;
        std::memcpy(out, data.data(), data.size());
    }
    if (Nx2Perf::enabled) {
        static const bool census = GpuCensus::On();
        if (census) [[unlikely]] {
            split.CensusPacket(); // step 7a: packets since a proven park
        }
        ++front_counts.packets;
        front_counts.bytes += (2 + words) * sizeof(u64);
        if (foot.type == FootType::Wildcard) {
            ++front_counts.wildcard_packets;
        }
        if ((front_counts.packets & 255) == 0) {
            FlushFrontCounts();
        }
        if (timed) {
            Nx2Perf::Add(Counter::PrepCaptureNs, (NowNs() - start) * (u64{timing} + 1));
        }
    }
    return split.EndPacket(words);
}

template <typename Func>
void PrepChannel::BackCall(const Func& func, bool native, u32 site, const Footprint* footprint) {
    const u32 type = site != ~0U ? site : Site(Counter::PrepBackcallOther);
    Nx2Perf::Add(Counter::PrepBackcalls);
    Nx2Perf::Add(static_cast<Counter>(type));
    if (native) {
        Nx2Perf::Add(Counter::PrepNativeBackcalls);
    }
    const Func* const pointer = &func;
    const u64 end =
        Emit(Kind::Sync, [pointer](std::span<const u8>) { (*pointer)(); }, {}, footprint);
    // The wait's time (perf on: every drain is timed).
    const u64 ns = GpuSplit::Get().DrainTo(end, static_cast<u32>(Counter::PrepDrainBackcall));
    if (ns != 0) {
        Nx2Perf::Add(Counter::PrepBackcallWaitNs, ns);
        if (const Counter wait = WaitCounter(type); wait != Counter::Count) {
            Nx2Perf::Add(wait, ns);
        }
        if (native) {
            Nx2Perf::Add(Counter::PrepNativeWaitNs, ns);
        }
    }
}

template <typename Func>
void PrepChannel::UrgentCall(const Func& func, bool native, u32 site) {
    auto& split = GpuSplit::Get();
    if (!split.Active()) {
        BackCall(func, native);
        return;
    }
    Nx2Perf::Add(Counter::PrepUrgentCalls);
    Nx2Perf::Add(static_cast<Counter>(site));
    if (native) {
        Nx2Perf::Add(Counter::PrepNativeBackcalls);
    }
    // Its packet-carried state is not needed, but stores the call may read are: a front read
    // over them sent them first (FrontRead), and the back runs it only between packets.
    const u64 ns = split.Urgent([](void* arg) { (*static_cast<const Func*>(arg))(); },
                                const_cast<void*>(static_cast<const void*>(&func)));
    if (ns != 0) {
        if (native) {
            Nx2Perf::Add(Counter::PrepNativeWaitNs, ns);
        }
        if (const Counter wait = WaitCounter(site); wait != Counter::Count) {
            Nx2Perf::Add(wait, ns);
        }
    }
}

bool PrepChannel::FrontClean(DAddr addr, u64 size) {
    // The back's own answer (RasterizerVulkan::MustFlushRegion): GPU-modified buffer cache
    // ranges (their pages, Tegra::g_nx2_gpu_modified_pages), and on direct pages recorded
    // direct GPU writes still pending. The reader drained to the queued writers over the range
    // first (FrontRead), so what ran before set every bit that matters there, and the drain (or
    // the consumed position that retired those writers) made it visible here. Unsure: dirty.
    return !Tegra::Nx2IsRangeGpuModified(addr, size) &&
           (!Nx2Direct::Pages::AnyIn(addr, size) || real.DirectWritesQuiet(addr, size));
}

std::optional<bool> PrepChannel::FrontDirty(DAddr addr, u64 size, u32* trace) {
    // The back's answer is its buffer cache's GPU-modified ranges, or (recording thread) a
    // pending direct write over the bytes. Both are read here as the back would at a point
    // after the drain to the queued writers over the range (FrontRead): the ranges under the
    // buffer cache lock, the pend tree lock-free. Only what the back alone can place (a busy
    // lock, a late span's tick) is left to it.
    u32 bits = 0;
    SCOPE_EXIT {
        if (trace != nullptr) {
            *trace = bits;
        }
    };
    const bool direct = Nx2Direct::Pages::AnyIn(addr, size);
    if (Tegra::Nx2IsRangeGpuModified(addr, size)) {
        bits |= TraceSummary;
        if (((addr + size - 1) >> Tegra::Nx2WrittenPageBits) >=
            Tegra::g_nx2_gpu_modified_pages.size() * 64) {
            bits |= TraceOutside;
        }
        const std::optional<bool> modified = real.FrontBufferGpuModified(addr, size);
        if (!modified) {
            bits |= TraceLockMiss;
            return std::nullopt;
        }
        if (*modified) {
            bits |= TraceBufferDirty;
            return true;
        }
        bits |= TraceCoarse;
    }
    if (!direct) {
        return false;
    }
    bits |= TraceDirect;
    u32 why = 0;
    const std::optional<bool> pending = real.FrontDirectWritePending(addr, size, why);
    bits |= why << TraceDirectShift;
    if (!pending) {
        bits |= TraceDirectUnsure;
        return std::nullopt;
    }
    if (*pending) {
        bits |= TraceDirectPending;
    }
    return *pending;
}

bool PrepChannel::OracleMustFlush(DAddr addr, u64 size) {
    static u32 tick{};
    if ((++tick & 4095) != 0 || !GpuSplit::Get().Active() ||
        GetLedger().AnyLive(addr, addr + size)) {
        return false;
    }
    // Nothing queued may change the range: the back's answer now is the one the front gave.
    Nx2Perf::Add(Counter::PrepWorkerOracle);
    bool result{};
    UrgentCall(
        [&] { result = real.MustFlushRegion(addr, size, VideoCommon::CacheType::BufferCache); },
        false, SiteUrgentMustFlush);
    if (result) {
        Nx2Perf::Add(Counter::PrepWorkerUnder);
        LatchPrepFailure(fmt::format("worker flush query {:#x}+{:#x} answered clean on the "
                                     "front, the back must flush (caller {})",
                                     addr, size, caller_names[static_cast<size_t>(t_prep_caller)]));
    }
    return result;
}

bool PrepChannel::BufferQueryNeeded(DAddr addr, u64 size, VideoCommon::CacheType which) {
    if (which != VideoCommon::CacheType::BufferCache) {
        return true;
    }
    if (ForwardedStoresCover(addr, size)) {
        Nx2Perf::Add(Counter::PrepFlushForwardedSkips);
        return false;
    }
    if (!FrontClean(addr, size)) {
        if (FrontDirty(addr, size, nullptr) == false) {
            Nx2Perf::Add(Counter::PrepFlushPreciseSkips);
            return OracleMustFlush(addr, size);
        }
        return true;
    }
    Nx2Perf::Add(Counter::PrepFrontFlushSkips);
    if (Tegra::Nx2IsRangeGpuWritten(addr, size)) {
        Nx2Perf::Add(Counter::PrepFrontDirtySkips); // the never-written pages did not say it
    }
    return OracleMustFlush(addr, size);
}

bool PrepChannel::WorkerMustFlush(DAddr addr, u64 size) {
    if (ForwardedStoresCover(addr, size)) {
        // The queued stores the reader overlays: what the back's GPU-modified ranges say there
        // now is stale (the stores take the range out of them when they run).
        Nx2Perf::Add(Counter::PrepFlushForwardedSkips);
        return false;
    }
    if (FrontClean(addr, size)) {
        Nx2Perf::Add(Counter::PrepFrontFlushSkips);
        if (Tegra::Nx2IsRangeGpuWritten(addr, size)) {
            Nx2Perf::Add(Counter::PrepFrontDirtySkips);
        }
        return OracleMustFlush(addr, size);
    }
    const PrepCaller caller = t_prep_caller;
    Nx2Perf::Add(Counter::PrepMfQueries);
    Nx2Perf::Add(caller_counters[static_cast<size_t>(caller)]);
    if (caller == PrepCaller::NativeParams && Tegra::Nx2IsRangeGpuModified(addr, size)) {
        // Front trim bit 1: the page summary marks the range, which the precise
        // answer finds dirty nearly always. Dirty only takes the native parameter path
        // (DmaPusher::TryNativeGpuCommandParameters), which reads the words as they are either
        // way (the capture's direct window, or the cache's buffer with CPU writes synced), and
        // falls back to the CPU read it would take when clean. Sampled (one of 16, every one in
        // verify): how often the precise answer is dirty too.
        Nx2Perf::Add(Counter::FrontTrimMfSummaryDirty);
        thread_local u32 sampled{};
        if (Nx2Perf::enabled && (VerifyOn() || (++sampled & 15) == 0)) {
            if (const std::optional<bool> precise = FrontDirty(addr, size, nullptr)) {
                Nx2Perf::Add(Counter::FrontTrimMfSummaryChecked);
                if (*precise) {
                    Nx2Perf::Add(Counter::FrontTrimMfSummaryPrecise);
                }
            }
        }
        return true;
    }
    u32 trace = 0;
    const std::optional<bool> front = FrontDirty(addr, size, &trace);
    if (Nx2Perf::enabled) {
        const std::array<std::pair<u32, Counter>, 13> reasons{{
            {TraceSummary, Counter::PrepMfSummaryHit},
            {TraceOutside, Counter::PrepMfOutside},
            {TraceLockMiss, Counter::PrepMfLockMiss},
            {TraceBufferDirty, Counter::PrepMfBufferDirty},
            {TraceCoarse, Counter::PrepMfSummaryCoarse},
            {TraceDirectPending, Counter::PrepMfDirectPending},
            {TraceDirectUnsure, Counter::PrepMfDirectUnsure},
            {VideoCore::RasterizerInterface::DirectQuietSpan << TraceDirectShift,
             Counter::PrepMfDirectSpan},
            {VideoCore::RasterizerInterface::DirectQuietStamp << TraceDirectShift,
             Counter::PrepMfDirectStamp},
            {VideoCore::RasterizerInterface::DirectQuietGpu << TraceDirectShift,
             Counter::PrepMfDirectGpu},
            {VideoCore::RasterizerInterface::DirectQuietWindow << TraceDirectShift,
             Counter::PrepMfDirectWindow},
            {VideoCore::RasterizerInterface::DirectQuietLate << TraceDirectShift,
             Counter::PrepMfDirectLate},
            {~u32{0} << TraceDirectShift, Counter::PrepMfDirectNotQuiet},
        }};
        for (const auto& [bit, counter] : reasons) {
            if ((trace & bit) != 0) {
                Nx2Perf::Add(counter);
            }
        }
        if ((trace & TraceBufferDirty) != 0 && Nx2Direct::Pages::AnyIn(addr, size)) {
            Nx2Perf::Add(Counter::PrepMfBufferDirtyDirect);
        }
        if ((trace & (TraceDirect | TraceDirectPending | TraceDirectUnsure)) == TraceDirect) {
            Nx2Perf::Add(Counter::PrepMfDirectClean);
        }
    }
    bool result{};
    const char* answer = nullptr;
    if (front) {
        result = *front || OracleMustFlush(addr, size);
        Nx2Perf::Add(*front ? Counter::PrepMfFrontDirty : Counter::PrepMfFrontClean);
        answer = *front ? "front dirty" : "front clean";
    } else {
        UrgentCall(
            [&] {
                // (EDEN_NX2_COH_R1: a recorded constant owed there too; a bitwise or)
                result = real.MustFlushRegion(addr, size, VideoCommon::CacheType::BufferCache) |
                         real.R1Owes(addr, size);
            },
            false, SiteUrgentMustFlush);
        Nx2Perf::Add(result ? Counter::PrepMfBackDirty : Counter::PrepMfBackClean);
        answer = result ? "back dirty" : "back clean";
    }
    // The first queries, then one of 4096 (64 more).
    static u64 queries{};
    const u64 index = queries++;
    if (index < 32 || ((index & 4095) == 0 && index < 32 + 4096 * 64)) {
        const auto& state = channel.payload->dma_pusher.dma_state;
        LOG_INFO(HW_GPU,
                 "Draw prep flush query #{}: {:#x}+{:#x} caller {} method {:#x} sc {} -> {} "
                 "(summary {} outside {} lock_miss {} buffer_dirty {} coarse {} direct {} "
                 "pending {} unsure {} why {:#x})",
                 index, addr, size, caller_names[static_cast<size_t>(caller)], state.method,
                 state.subchannel, answer, (trace & TraceSummary) != 0,
                 (trace & TraceOutside) != 0, (trace & TraceLockMiss) != 0,
                 (trace & TraceBufferDirty) != 0, (trace & TraceCoarse) != 0,
                 (trace & TraceDirect) != 0, (trace & TraceDirectPending) != 0,
                 (trace & TraceDirectUnsure) != 0, trace >> TraceDirectShift);
    }
    return result;
}

void PrepChannel::LogOrderedFlush(const char* what, DAddr addr, u64 size,
                                  VideoCommon::CacheType which) {
    static u64 calls{};
    const u64 index = calls++;
    if (index < 32 || ((index & 1023) == 0 && index < 32 + 1024 * 64)) {
        const auto& state = channel.payload->dma_pusher.dma_state;
        LOG_INFO(HW_GPU,
                 "Draw prep ordered flush call #{}: {} {:#x}+{:#x} which {:#x} caller {} method "
                 "{:#x} sc {}",
                 index, what, addr, size, static_cast<u32>(which),
                 caller_names[static_cast<size_t>(t_prep_caller)], state.method, state.subchannel);
    }
}

void PrepChannel::CaptureSync(Kind kind) {
    staging.clear();
    auto& f3 = front3d;
    auto& fc = front_compute;
    const bool draw_kind = kind == Kind::Draw || kind == Kind::DrawIndirect ||
                           kind == Kind::DrawTexture || kind == Kind::Clear;
    const u32 native3d = f3.GetNativeMacroEngine().native_turing ? 1 : 0;
    const u32 native_compute = fc.native_mode ? 1 : 0;
    if (!draw_kind && kind != Kind::Dispatch && !f3.prep_draw_touched && !touched3d.full &&
        !touched3d.Any() && !touched_compute.full && !touched_compute.Any() &&
        !sent->binds_dirty && !f3.dirty.flags.any() && native3d == sent->native3d &&
        native_compute == sent->native_compute) {
        // Nothing changed since the last packet (most calls that are not draws).
        staging_flags = 0;
        return;
    }
    u32 flags = 0;
    const auto push = [this](u32 word) { staging.push_back(word); };
    const auto push_words = [this](const void* source, size_t bytes) {
        if (bytes == 0) {
            return;
        }
        const size_t at = staging.size();
        staging.resize(at + (bytes + sizeof(u32) - 1) / sizeof(u32));
        staging.back() = 0;
        std::memcpy(staging.data() + at, source, bytes);
    };
    // A register delta: its count, then (method, value) pairs.
    const auto push_delta = [&](auto& touched, const auto& reg_array) {
        const size_t count_at = staging.size();
        staging.push_back(0);
        touched.Take([&](u32 method) {
            staging.push_back(method);
            staging.push_back(reg_array[method]);
        });
        touched.full = touched.hold;
        staging[count_at] = static_cast<u32>((staging.size() - count_at - 1) / 2);
    };
    if (touched3d.full) {
        flags |= SyncRegs3DFull;
        push_words(f3.regs.reg_array.data(), sizeof(f3.regs.reg_array));
        touched3d.Clear();
    } else if (touched3d.Any()) {
        flags |= SyncRegs3D;
        push_delta(touched3d, f3.regs.reg_array);
    }
    if (f3.dirty.flags.any()) {
        flags |= SyncDirty;
        push_words(&f3.dirty.flags, sizeof(Flags));
        f3.dirty.flags.reset();
    }
    if (f3.prep_draw_touched || draw_kind) {
        f3.prep_draw_touched = false;
        const DrawPod pod = MakeDrawPod(f3);
        if (!sent->draw_valid || pod != sent->draw) {
            flags |= SyncDraw;
            push_words(pod.words.data(), sizeof(pod.words));
            sent->draw = pod;
            sent->draw_valid = true;
        }
        const auto& indexes = f3.draw_manager.draw_state.inline_index_draw_indexes;
        if (indexes.size() != sent->inline_size ||
            ((kind == Kind::Draw || kind == Kind::DrawIndirect) && !indexes.empty())) {
            flags |= SyncInline;
            push(static_cast<u32>(indexes.size()));
            if (!indexes.empty()) {
                push_words(indexes.data(), indexes.size());
            }
            sent->inline_size = indexes.size();
        }
        const IndirectPod indirect = MakeIndirectPod(f3);
        if (!sent->indirect_valid || indirect != sent->indirect) {
            flags |= SyncIndirect;
            push_words(indirect.words.data(), sizeof(indirect.words));
            sent->indirect = indirect;
            sent->indirect_valid = true;
        }
        const TextureState& texture = f3.draw_manager.draw_texture_state;
        if (!sent->texture_valid || std::memcmp(&texture, &sent->texture, sizeof(texture)) != 0) {
            flags |= SyncTexture;
            push_words(&texture, sizeof(texture));
            sent->texture = texture;
            sent->texture_valid = true;
        }
        if (static_cast<u32>(f3.engine_state) != sent->engine_state) {
            flags |= SyncEngine;
            push(static_cast<u32>(f3.engine_state));
            sent->engine_state = static_cast<u32>(f3.engine_state);
        }
        if (!f3.replace_table.empty() || sent->replace_nonempty) {
            flags |= SyncReplace;
            push(static_cast<u32>(f3.replace_table.size()));
            for (const auto& [key, type] : f3.replace_table) {
                push(static_cast<u32>(key));
                push(static_cast<u32>(key >> 32));
                push(static_cast<u32>(type));
            }
            sent->replace_nonempty = !f3.replace_table.empty();
        }
    }
    if (sent->binds_dirty) {
        // The bind tuples of the slots bound or disabled since the last packet (only the last
        // one per slot matters: a bind only sets the slot).
        flags |= SyncBinds;
        const size_t count_at = staging.size();
        push(0);
        u32 count = 0;
        for (size_t stage = 0; stage < NumStages; ++stage) {
            for (u32 mask = std::exchange(sent->bind_dirty[stage], 0); mask != 0;
                 mask &= mask - 1) {
                const u32 slot = static_cast<u32>(std::countr_zero(mask));
                const auto& cbuf = f3.state.shader_stages[stage].const_buffers[slot];
                push(static_cast<u32>(stage << 8) | slot | (cbuf.enabled ? 1U << 16 : 0));
                push(static_cast<u32>(cbuf.address));
                push(static_cast<u32>(cbuf.address >> 32));
                push(cbuf.size);
                ++count;
            }
        }
        staging[count_at] = count;
        sent->binds_dirty = false;
    }
    if ((kind == Kind::Draw || kind == Kind::DrawIndirect) && UboTagsOn()) {
        // The uniform slots whose bytes the back must look at again (UboTags), with the next
        // draw that may use them.
        std::array<u32, UboTags::NumStages> tags;
        const u64 generation = sent->ubo.Take(memory_manager, tags);
        flags |= SyncUboTags;
        push(static_cast<u32>(generation));
        push(static_cast<u32>(generation >> 32));
        push_words(tags.data(), sizeof(tags));
    }
    if (auto& tables = f3.root_tables; draw_kind && tables.dirty_end > tables.dirty_begin) {
        // The root table words loaded since the last draw: the draws read them as bank 17.
        flags |= SyncRootTables;
        const u32 count = tables.dirty_end - tables.dirty_begin;
        push(tables.dirty_begin | (count << 16));
        push_words(&tables.words[tables.dirty_begin], count * sizeof(u32));
        tables.dirty_begin = Maxwell3D::RootTables::NumWords;
        tables.dirty_end = 0;
    }
    if (native3d != sent->native3d || native_compute != sent->native_compute) {
        flags |= SyncModes;
        push(native3d);
        push(native_compute);
        sent->native3d = native3d;
        sent->native_compute = native_compute;
    }
    if (touched_compute.full) {
        flags |= SyncRegsCFull;
        push_words(fc.regs.reg_array.data(), sizeof(fc.regs.reg_array));
        touched_compute.Clear();
    } else if (touched_compute.Any()) {
        flags |= SyncRegsC;
        push_delta(touched_compute, fc.regs.reg_array);
    }
    if (kind == Kind::Dispatch) {
        flags |= SyncLaunch;
        push_words(&fc.launch_description, sizeof(LaunchParams));
        const std::optional<GPUVAddr> indirect = fc.indirect_compute;
        push(indirect ? 1 : 0);
        push(static_cast<u32>(indirect.value_or(0)));
        push(static_cast<u32>(indirect.value_or(0) >> 32));
    }
    if ((draw_kind || kind == Kind::Dispatch) && Prov::On()) {
        flags |= SyncSegment;
        push(static_cast<u32>(f3.current_dma_segment));
        push(static_cast<u32>(f3.current_dma_segment >> 32));
        push(static_cast<u32>(fc.current_dma_segment));
        push(static_cast<u32>(fc.current_dma_segment >> 32));
    }
    staging_flags = flags;
}

void PrepChannel::ApplySync(u32 flags, const u32* words) {
    if (flags == 0) {
        return;
    }
    auto& b3 = *back3d;
    auto& bc = *back_compute;
    const auto take = [&words](void* dest, size_t bytes) {
        std::memcpy(dest, words, bytes);
        words += (bytes + sizeof(u32) - 1) / sizeof(u32);
    };
    if (flags & SyncRegs3DFull) {
        take(b3.regs.reg_array.data(), sizeof(b3.regs.reg_array));
    }
    if (flags & SyncRegs3D) {
        const u32 count = *words++;
        for (u32 i = 0; i < count; ++i, words += 2) {
            b3.regs.reg_array[words[0]] = words[1];
        }
    }
    if (flags & SyncDirty) {
        Flags set;
        take(&set, sizeof(set));
        b3.dirty.flags |= set;
    }
    if (flags & SyncDraw) {
        ApplyDrawPod(b3, words);
        words += std::tuple_size_v<decltype(DrawPod::words)>;
    }
    if (flags & SyncInline) {
        const u32 bytes = *words++;
        auto& indexes = b3.draw_manager.draw_state.inline_index_draw_indexes;
        indexes.resize(bytes);
        if (bytes != 0) {
            take(indexes.data(), bytes);
        }
    }
    if (flags & SyncIndirect) {
        ApplyIndirectPod(b3, words);
        words += std::tuple_size_v<decltype(IndirectPod::words)>;
    }
    if (flags & SyncTexture) {
        take(&b3.draw_manager.draw_texture_state, sizeof(TextureState));
    }
    if (flags & SyncEngine) {
        b3.engine_state = static_cast<Maxwell3D::EngineHint>(*words++);
    }
    if (flags & SyncReplace) {
        const u32 count = *words++;
        b3.replace_table.clear();
        for (u32 i = 0; i < count; ++i, words += 3) {
            b3.replace_table.emplace(u64{words[0]} | (u64{words[1]} << 32),
                                     static_cast<Maxwell3D::HLEReplacementAttributeType>(words[2]));
        }
    }
    if (flags & SyncBinds) {
        const u32 count = *words++;
        for (u32 i = 0; i < count; ++i, words += 4) {
            const size_t stage = (words[0] >> 8) & 0xff;
            const u32 slot = words[0] & 0xff;
            const bool enabled = (words[0] >> 16) != 0;
            const GPUVAddr address = GPUVAddr{words[1]} | (GPUVAddr{words[2]} << 32);
            auto& mirror = b3.state.shader_stages[stage].const_buffers[slot];
            mirror.address = address;
            mirror.size = words[3];
            mirror.enabled = enabled;
            if (enabled) {
                real.BindGraphicsUniformBuffer(stage, slot, address, words[3]);
            } else {
                real.DisableGraphicsUniformBuffer(stage, slot);
            }
        }
    }
    if (flags & SyncUboTags) {
        const u64 generation = u64{words[0]} | (u64{words[1]} << 32);
        words += 2;
        if (memory_manager.MappingGeneration() + memory_manager.DeviceMappingGeneration() !=
            generation) [[unlikely]] {
            // The mapping moved on since the front captured this packet: its stores and binds
            // resolve to other device bytes here than the front tagged by.
            UboTags::back_tags.fill(~0U);
        } else {
            for (size_t stage = 0; stage < UboTags::NumStages; ++stage) {
                UboTags::back_tags[stage] |= words[stage];
            }
        }
        words += UboTags::NumStages;
    }
    if (flags & SyncRootTables) {
        const u32 begin = words[0] & 0xffff;
        const u32 count = words[0] >> 16;
        b3.root_tables.Store(begin, words + 1, count);
        words += 1 + count;
    }
    if (flags & SyncModes) {
        // An immutable mode on the back: the mutable macro context stays the front's.
        b3.macro_engine.native_turing = words[0] != 0;
        bc.native_mode = words[1] != 0;
        words += 2;
    }
    if (flags & SyncRegsCFull) {
        take(bc.regs.reg_array.data(), sizeof(bc.regs.reg_array));
    }
    if (flags & SyncRegsC) {
        const u32 count = *words++;
        for (u32 i = 0; i < count; ++i, words += 2) {
            bc.regs.reg_array[words[0]] = words[1];
        }
    }
    if (flags & SyncLaunch) {
        take(&bc.launch_description, sizeof(LaunchParams));
        if (words[0] != 0) {
            bc.indirect_compute = GPUVAddr{words[1]} | (GPUVAddr{words[2]} << 32);
        } else {
            bc.indirect_compute.reset();
        }
        words += 3;
    }
    if (flags & SyncSegment) {
        b3.current_dma_segment = GPUVAddr{words[0]} | (GPUVAddr{words[1]} << 32);
        bc.current_dma_segment = GPUVAddr{words[2]} | (GPUVAddr{words[3]} << 32);
        words += 4;
    }
}

template <typename Func>
void PrepChannel::Thunk(const u64* payload) {
    const Head& head = *reinterpret_cast<const Head*>(payload);
    PrepChannel& self = *head.self;
    static u32 timing_tick{};
    const u32 timing = TimingMask();
    const bool timed = timing != ~0U && (++timing_tick & timing) == 0;
    const u64 start = timed ? NowNs() : 0;
    if (Nx2Perf::HandoffStats()) [[unlikely]] {
        GpuSplit::hs_entry_kind = head.kind; // the back's entry time by kind
    }
    std::span<const u8> data;
    const u64* const closure = self.ApplyPacket(head, payload, data);
    try {
        SCOPE_EXIT {
            g_prep_check_writes = false;
        };
        (*reinterpret_cast<const Func*>(closure))(data);
    } catch (const Shader::Exception& error) {
        if (!GpuSplit::IsBackThread()) {
            throw; // inline: the front's caller handles it, as without draw prep
        }
        // Worker: the front went on; the call is dropped (dispatches handle theirs).
        Nx2Perf::Add(Counter::PrepBackRejects);
        static std::atomic<u32> logged{};
        if (logged.fetch_add(1, std::memory_order_relaxed) < 8) {
            LOG_ERROR(HW_GPU, "Draw prep back: packet {} (kind {}) dropped: {}", head.seq,
                      head.kind, error.what());
        }
    } catch (const std::exception& error) {
        if (!GpuSplit::IsBackThread()) {
            throw;
        }
        // Worker: no caller to take it (the back thread would end); the packet is dropped and
        // the run marked failed.
        Nx2Perf::Add(Counter::PrepBackExceptions);
        LatchPrepFailure(fmt::format("back exception in packet {} (kind {}): {}", head.seq,
                                     head.kind, error.what()));
        static std::atomic<u32> logged{};
        if (logged.fetch_add(1, std::memory_order_relaxed) < 8) {
            LOG_ERROR(HW_GPU, "Draw prep back: packet {} (kind {}) dropped on an exception: {}",
                      head.seq, head.kind, error.what());
        }
    }
    BurnDraw(burn_back, static_cast<Kind>(head.kind) <= Kind::DrawTexture,
             Counter::PrepBurnBackN);
    self.FinishPacket(head, timed ? start : 0);
}

const u64* PrepChannel::ApplyPacket(const Head& head, const u64* payload,
                                    std::span<const u8>& data) {
    const u64* at = payload + HeadWords;
    ApplySync(head.flags, reinterpret_cast<const u32*>(at));
    at += (head.sync_words + 1) / 2;
    const u64* const ops = at;
    at += head.op_words;
    const u64* const closure = at;
    at += head.closure_words;
    data = {reinterpret_cast<const u8*>(at), head.data_bytes};
    if (VerifyOn()) [[unlikely]] {
        // A synchronous call's writes are done before the front goes on: nothing to predict.
        const auto kind = static_cast<Kind>(head.kind);
        g_prep_check_writes =
            kind != Kind::Sync && static_cast<FootType>(head.foot_type) != FootType::Wildcard;
        write_check = {static_cast<FootType>(head.foot_type), head.record_first,
                       head.record_count, head.seq, head.kind, &memory_manager};
    }
    // The constant buffer stores sent with the packet, in order, before its call.
    const auto& ledger = GetLedger();
    // One BackingWriteScope per up to 64 stores, not two per store. A guest ownership transfer
    // can't copy GPU bytes back meanwhile (it fails and tries again later), hence the bound.
    constexpr u32 ScopeWords = 64 * StoreOpWords;
    for (u32 i = 0; i < head.op_words;) {
        const Core::Memory::BackingWriteScope backing_write;
        const u32 end = (std::min)(head.op_words, i + ScopeWords);
        for (; i < end; i += StoreOpWords) {
            const size_t size = static_cast<size_t>(ops[i + 2]);
            memory_manager.WriteBlockCached(
                ops[i], ledger.DataAt(ops[i + 1], size, sent->store_scratch), size, true);
        }
    }
    return closure;
}

void PrepChannel::FinishPacket(const Head& head, u64 start) {
    if (VerifyOn()) [[unlikely]] {
        Verify(static_cast<Kind>(head.kind), head.seq);
    }
    if (start != 0) {
        const u64 scale = u64{TimingMask()} + 1;
        const u64 ns = (NowNs() - start) * scale;
        Nx2Perf::Add(Counter::PrepApplyNs, ns);
        // By kind (Kind's order).
        const u32 kind = (std::min<u32>)(head.kind, static_cast<u32>(Kind::Other));
        Nx2Perf::Add(static_cast<Counter>(Site(Counter::PrepBackNsDraw) + kind), ns);
        Nx2Perf::Add(static_cast<Counter>(Site(Counter::PrepBackNDraw) + kind), scale);
        // By guest channel (bind id; 7: 7 and above, or none).
        static_assert(Site(Counter::PrepBackChN0) == Site(Counter::PrepBackChNs0) + 8 &&
                      Site(Counter::PrepBackChN7) == Site(Counter::PrepBackChN0) + 7);
        const u32 slot = (std::min<u32>)(static_cast<u32>(channel.bind_id), 7);
        Nx2Perf::Add(static_cast<Counter>(Site(Counter::PrepBackChNs0) + slot), ns);
        Nx2Perf::Add(static_cast<Counter>(Site(Counter::PrepBackChN0) + slot), scale);
    }
}

void PrepBackWriteSlow(PrepWrite kind, GPUVAddr addr, u64 size) {
    if (size == 0 || addr == 0 || write_check.memory == nullptr) {
        return;
    }
    // The predictions are device ranges: every device piece of the write must be in one.
    Segments written;
    ToDevice(*write_check.memory, addr, size, written);
    const auto& ledger = GetLedger();
    const auto contained = [&](const Segment& segment) {
        for (u64 index = write_check.record_first;
             index < write_check.record_first + write_check.record_count; ++index) {
            const auto* const record = ledger.Find(index);
            if (record == nullptr || record->type == FootType::Release) {
                continue;
            }
            for (u32 i = 0; i < record->range_count; ++i) {
                const auto& range = ledger.RangeAt(record->range_first + i);
                if (range.begin <= segment.begin && segment.end <= range.end) {
                    return true;
                }
            }
        }
        return false;
    };
    if (std::ranges::all_of(written, contained)) {
        return;
    }
    static constexpr std::array<const char*, static_cast<size_t>(PrepWrite::Count)> names{
        "storage buffer", "texel buffer", "inline", "query", "dma"};
    NoteMismatch(Mismatch::MissedWrite, [&] {
        return fmt::format("{} write {:#x}+{:#x} by packet {} (kind {}) outside its {} "
                           "prediction",
                           names[static_cast<size_t>(kind)], addr, size, write_check.seq,
                           write_check.kind,
                           write_check.record_count == 0 ? "empty" : "range");
    });
}

void PrepChannel::Verify(Kind kind, u64 seq) {
    Nx2Perf::Add(Counter::PrepVerifyChecks);
    ReportVerify();
    const auto& f3 = front3d;
    const auto& b3 = *back3d;
    const auto kind_name = [kind] { return static_cast<u32>(kind); };
    if (std::memcmp(f3.regs.reg_array.data(), b3.regs.reg_array.data(),
                    sizeof(f3.regs.reg_array)) != 0) {
        for (u32 method = 0; method < Maxwell3D::Regs::NUM_REGS; ++method) {
            if (f3.regs.reg_array[method] != b3.regs.reg_array[method] && !VerifySkips3D(method)) {
                NoteMismatch(Mismatch::Regs, [&] {
                    return fmt::format("3D {:#x}: front {:#x}, mirror {:#x} (packet {} kind {})",
                                       method, f3.regs.reg_array[method],
                                       b3.regs.reg_array[method], seq, kind_name());
                });
            }
        }
    }
    const auto& fc = front_compute;
    const auto& bc = *back_compute;
    if (std::memcmp(fc.regs.reg_array.data(), bc.regs.reg_array.data(),
                    sizeof(fc.regs.reg_array)) != 0) {
        for (u32 method = 0; method < KeplerCompute::Regs::NUM_REGS; ++method) {
            if (fc.regs.reg_array[method] != bc.regs.reg_array[method]) {
                NoteMismatch(Mismatch::Regs, [&] {
                    return fmt::format("compute {:#x}: front {:#x}, mirror {:#x} (packet {} "
                                       "kind {})",
                                       method, fc.regs.reg_array[method],
                                       bc.regs.reg_array[method], seq, kind_name());
                });
            }
        }
    }
    for (size_t stage = 0; stage < f3.state.shader_stages.size(); ++stage) {
        for (size_t slot = 0; slot < Maxwell3D::Regs::MaxConstBuffers; ++slot) {
            const auto& a = f3.state.shader_stages[stage].const_buffers[slot];
            const auto& b = b3.state.shader_stages[stage].const_buffers[slot];
            if (a.enabled != b.enabled || a.address != b.address || a.size != b.size) {
                NoteMismatch(Mismatch::Cbuf, [&] {
                    return fmt::format("stage {} slot {}: front {} {:#x}+{:#x}, mirror {} "
                                       "{:#x}+{:#x} (packet {})",
                                       stage, slot, a.enabled, a.address, a.size, b.enabled,
                                       b.address, b.size, seq);
                });
            }
        }
    }
    const bool draw_kind = kind == Kind::Draw || kind == Kind::DrawIndirect ||
                           kind == Kind::DrawTexture || kind == Kind::Clear;
    if (draw_kind && (f3.root_tables.words != b3.root_tables.words ||
                      f3.root_tables.loaded != b3.root_tables.loaded)) {
        NoteMismatch(Mismatch::Regs, [&] {
            const auto [a, b] = std::ranges::mismatch(f3.root_tables.words, b3.root_tables.words);
            const size_t word = static_cast<size_t>(a - f3.root_tables.words.begin());
            return fmt::format("root tables: word {} front {:#x}, mirror {:#x}, loaded {} vs {} "
                               "(packet {} kind {})",
                               word, word < f3.root_tables.words.size() ? *a : 0,
                               word < b3.root_tables.words.size() ? *b : 0, f3.root_tables.loaded,
                               b3.root_tables.loaded, seq, kind_name());
        });
    }
    if (MakeDrawPod(f3) != MakeDrawPod(b3)) {
        NoteMismatch(Mismatch::Draw, [&] {
            const auto a = MakeDrawPod(f3).words;
            const auto b = MakeDrawPod(b3).words;
            return fmt::format("draw manager front {:x}, mirror {:x} (packet {} kind {})",
                               fmt::join(a, ","), fmt::join(b, ","), seq, kind_name());
        });
    }
    const bool draw = kind == Kind::Draw || kind == Kind::DrawIndirect;
    if (draw && f3.draw_manager.draw_state.inline_index_draw_indexes !=
                    b3.draw_manager.draw_state.inline_index_draw_indexes) {
        NoteMismatch(Mismatch::Draw, [&] {
            return fmt::format("inline indices: front {} bytes, mirror {} (packet {})",
                               f3.draw_manager.draw_state.inline_index_draw_indexes.size(),
                               b3.draw_manager.draw_state.inline_index_draw_indexes.size(), seq);
        });
    }
    if (MakeIndirectPod(f3) != MakeIndirectPod(b3) ||
        std::memcmp(&f3.draw_manager.draw_texture_state, &b3.draw_manager.draw_texture_state,
                    sizeof(TextureState)) != 0 ||
        f3.engine_state != b3.engine_state || f3.replace_table != b3.replace_table) {
        NoteMismatch(Mismatch::Draw, [&] {
            return fmt::format("indirect/texture/engine state (engine {} vs {}, replacements {} "
                               "vs {}) (packet {} kind {})",
                               static_cast<u32>(f3.engine_state), static_cast<u32>(b3.engine_state),
                               f3.replace_table.size(), b3.replace_table.size(), seq, kind_name());
        });
    }
    if (kind == Kind::Dispatch &&
        (std::memcmp(&fc.launch_description, &bc.launch_description, sizeof(LaunchParams)) != 0 ||
         fc.indirect_compute != bc.indirect_compute || fc.native_mode != bc.native_mode)) {
        NoteMismatch(Mismatch::Launch, [&] {
            return fmt::format("launch description / indirect grid / mode (packet {})", seq);
        });
    }
}

// ---- Write prediction (front) ----

u64 PrepChannel::ReadFront64(GPUVAddr address) {
    const bool overlay = FrontRead(PrepRead::Cbuf, address, sizeof(u64), true);
    u64 value = memory_manager.Read<u64>(address);
    if (overlay) {
        Overlay(address, &value, sizeof(value));
    }
    return value;
}

std::optional<AddrRange> PrepChannel::PredictStorage(GPUVAddr cbuf_address, u32 cbuf_offset,
                                                     u32 indirect_offset, u32 written_size) {
    // As BufferCache::BindGraphicsStorageBuffer / StorageBufferBinding find the binding, its
    // aligned base and its reach, rounded out (a superset). A null pointer binds nothing.
    GPUVAddr ssbo_addr = cbuf_address + cbuf_offset;
    if (indirect_offset != ~0U) {
        const GPUVAddr holder = ReadFront64(ssbo_addr);
        if (holder == 0) {
            return std::nullopt;
        }
        ssbo_addr = holder + indirect_offset;
    }
    return PredictPointer(ReadFront64(ssbo_addr), written_size);
}

std::optional<AddrRange> PrepChannel::PredictPointer(GPUVAddr pointer, u32 written_size) {
    if (pointer == 0) {
        return std::nullopt;
    }
    const u64 reach = written_size != 0
                          ? u64{written_size}
                          : (std::min<u64>)(memory_manager.GetMemoryLayoutSize(pointer), 64_MiB);
    return AddrRange{Common::AlignDown(pointer, u64{256}), pointer + reach + 256};
}

void PrepChannel::PredictGraphics(Footprint& footprint) {
    auto& f3 = front3d;
    const bool native = f3.GetNativeMacroEngine().native_turing;
    if (sent->stale_unknown & ~sent->stale_lost) {
        // A stage left by unknown program sets is known again once the back published their
        // signatures, made from the programs those draws ran with (UnknownKey), and none has a
        // written storage slot there: the bindings they left there are not written ones. Before
        // this draw's lookup (a lookup may refill the front's table, and its pointer would
        // dangle).
        const u64 mapping = memory_manager.MappingGeneration();
        for (size_t stage = 0; stage < NumStages; ++stage) {
            const u8 bit = static_cast<u8>(1U << stage);
            if ((sent->stale_unknown & ~sent->stale_lost & bit) == 0) {
                continue;
            }
            auto& keys = sent->unknown_keys[stage];
            const auto resolved = [this, stage, mapping](const UnknownKey& unknown) {
                const SignatureEntry* const known = LookupSignature(unknown.key, memory_manager);
                // After the lookup's check of the tokens: no mark or removal up to it.
                const bool none_marked =
                    removal_seq.load(std::memory_order_acquire) == unknown.removals;
                return known != nullptr &&
                       std::ranges::all_of(known->deps,
                                           [&](const PrepProgramDep& dep) {
                                               return (none_marked ||
                                                       dep.token->registered_seq <=
                                                           unknown.registered) &&
                                                      memory_manager.MappingUnchangedSince(
                                                          unknown.mapping, mapping, dep.gpu,
                                                          dep.token->size);
                                           }) &&
                       std::ranges::none_of(known->signature.slots,
                                            [stage](const Signature::Slot& slot) {
                                                return slot.stage == stage;
                                            });
            };
            keys.erase(std::remove_if(keys.begin(), keys.end(), resolved), keys.end());
            if (keys.empty()) {
                sent->stale_unknown &= static_cast<u8>(~bit);
                Nx2Perf::Add(Counter::PrepStaleResolved);
            }
        }
    }
    const u64 key = GraphicsKey(f3, native);
    PrepSigMiss miss{};
    const SignatureEntry* const known = LookupSignature(key, memory_manager, &miss);
    if (known == nullptr) {
        // Unknown programs: a wildcard, and the stages they have may now hold written bindings
        // the front does not know (left to later draws that don't set those stages).
        Nx2Perf::Add(Counter::PrepWildUnknownGfx);
        Nx2Perf::Add(miss == PrepSigMiss::Dropped      ? Counter::PrepSigMissDropped
                     : miss == PrepSigMiss::NoPipeline ? Counter::PrepSigMissNoPipeline
                     : miss == PrepSigMiss::Stale      ? Counter::PrepSigMissStale
                                                       : Counter::PrepSigMissOther);
        footprint.Wildcard();
        // Registrations and mapping changes before the draw's programs are looked up by the back.
        const UnknownKey unknown{key, program_seq.load(std::memory_order_acquire),
                                 memory_manager.MappingGeneration(),
                                 removal_seq.load(std::memory_order_acquire)};
        const u8 stages = ProgramStages(f3, native);
        for (size_t stage = 0; stage < NumStages; ++stage) {
            const u8 bit = static_cast<u8>(1U << stage);
            if ((stages & bit) == 0) {
                continue;
            }
            auto& keys = sent->unknown_keys[stage];
            if ((sent->stale_unknown & bit) == 0) {
                keys.clear();
                sent->stale_lost &= static_cast<u8>(~bit);
            }
            // An older draw of the key kept: its stamp resolves this one too.
            if (std::ranges::find(keys, key, &UnknownKey::key) != keys.end()) {
                continue;
            }
            if (keys.size() == MaxUnknownKeys) {
                sent->stale_lost |= bit;
            } else {
                keys.push_back(unknown);
            }
        }
        sent->stale_unknown |= stages;
        return;
    }
    const Signature* const signature = &known->signature;
    // The stages the draw replaces hold this draw's written bindings from now on (or none); the
    // others keep theirs and may get this draw's too (a key's draws may set other stages).
    for (size_t stage = 0; stage < NumStages; ++stage) {
        if (((signature->replaced >> stage) & 1) != 0) {
            sent->stale[stage].clear();
        }
    }
    // Forget the previous bindings first. An unresolved writer in the replacement must
    // survive this draw and the empty unknown-key sweep, until a later replacement.
    // stale_lost is only consulted under stale_unknown and reset when unknown keys start.
    sent->stale_unknown &= static_cast<u8>(~signature->replaced);
    for (const auto& slot : signature->slots) {
        const auto& cbuf = f3.state.shader_stages[slot.stage].const_buffers[slot.cbuf_index];
        std::optional<AddrRange> range;
        if (slot.indirect_offset == ~0U) [[likely]] {
            range = PredictPointer(ReadFront64(cbuf.address + slot.cbuf_offset), slot.written_size);
        } else if (slot.cbuf_index == Maxwell3D::RootTables::Bank && !cbuf.enabled) [[unlikely]] {
            const auto root = ReadRootTable<u64>(f3.root_tables, slot.cbuf_offset);
            const bool indirect = slot.indirect_offset != Signature::Slot::RootDirect;
            if (!Tegra::Nx2RootTables::on || !root ||
                (*root && indirect && (*root + slot.indirect_offset < *root ||
                 !memory_manager.IsFullyMappedRange(*root + slot.indirect_offset, sizeof(u64))))) {
                const u8 bit = static_cast<u8>(1U << slot.stage);
                sent->stale_unknown |= bit;
                sent->stale_lost |= bit;
                continue;
            }
            // Only the indirect entry is guest memory: use the same overlay as an ordinary slot.
            const GPUVAddr pointer = *root && indirect
                                         ? ReadFront64(*root + slot.indirect_offset)
                                         : *root;
            range = PredictPointer(pointer, slot.written_size);
        } else {
            const u32 offset = slot.indirect_offset == Signature::Slot::RootDirect
                                   ? ~0U : slot.indirect_offset;
            range = PredictStorage(cbuf.address, slot.cbuf_offset, offset, slot.written_size);
        }
        if (!range) {
            continue;
        }
        footprint.Add(range->first, range->second);
        footprint.guessed |= slot.written_size == 0;
        auto& stale = sent->stale[slot.stage];
        if (std::ranges::find(stale, *range) != stale.end()) {
            continue;
        }
        const u8 bit = static_cast<u8>(1U << slot.stage);
        if (((signature->replaced >> slot.stage) & 1) == 0 && stale.size() >= MaxStaleRanges) {
            // More than kept: the stage's bindings are unknown (a wildcard for the draws that
            // don't set it) until a draw sets them; no live one is dropped from the prediction.
            Nx2Perf::Add(Counter::PrepStaleOverflow);
            sent->stale_unknown |= bit;
            sent->stale_lost |= bit;
            stale.clear();
            continue;
        }
        stale.push_back(*range);
    }
    // The stages the draw does not replace keep the written bindings of earlier draws, and the
    // buffer cache still updates them as written (they are no shader's, the census hooks count
    // them): their ranges are this draw's too.
    if (sent->stale_unknown != 0) {
        Nx2Perf::Add(Counter::PrepStaleWildcards);
        footprint.Wildcard();
        return;
    }
    for (size_t stage = 0; stage < NumStages; ++stage) {
        if (((signature->replaced >> stage) & 1) == 0) {
            for (const auto& [begin, end] : sent->stale[stage]) {
                footprint.Add(begin, end);
            }
        }
    }
    if (signature->wildcard || f3.regs.transform_feedback_enabled != 0) {
        Nx2Perf::Add(signature->wildcard ? Counter::PrepWildSigGfx : Counter::PrepWildTfb);
        footprint.Wildcard();
    }
}

void PrepChannel::PredictCompute(Footprint& footprint) {
    auto& fc = front_compute;
    const SignatureEntry* const known =
        LookupSignature(ComputeKey(fc, fc.native_mode, memory_manager.GetID()), memory_manager);
    const Signature* const signature = known != nullptr ? &known->signature : nullptr;
    if (signature == nullptr || signature->wildcard) {
        Nx2Perf::Add(Counter::PrepWildCompute);
        footprint.Wildcard();
        return;
    }
    const auto& launch = fc.launch_description;
    for (const auto& slot : signature->slots) {
        if (((launch.const_buffer_enable_mask >> slot.cbuf_index) & 1) == 0) {
            continue;
        }
        if (const auto range =
                PredictStorage(launch.const_buffer_config[slot.cbuf_index].Address(),
                               slot.cbuf_offset, slot.indirect_offset, slot.written_size)) {
            footprint.Add(range->first, range->second);
            footprint.guessed |= slot.written_size == 0;
        }
    }
}

void PrepPublishGraphics(const Maxwell3D& maxwell3d, std::span<const Shader::Info> infos,
                         bool wildcard, u8 configured_stages, u8 replaced_stages,
                         const PrepProgramDeps& deps, u64 mapping_gen, bool stable_infos) {
    if (!g_prep_publish.load(std::memory_order_relaxed)) {
        return;
    }
    auto& engine = const_cast<Maxwell3D&>(maxwell3d);
    const u64 key = GraphicsKey(maxwell3d, engine.GetNativeMacroEngine().native_turing);
    const Tegra::MemoryManager& memory = engine.GetMemoryManager();
    // Read before Publish: a change while it runs makes the next call take the full path.
    const u64 generation = shader_generation.load(std::memory_order_acquire);
    const u64 removals = removal_seq.load(std::memory_order_acquire);
    const u64 mapping_now = memory.MappingGeneration();
    const bool input_wildcard = wildcard || maxwell3d.regs.transform_feedback_enabled != 0;
    stable_infos |= infos.empty();
    const auto build = [&] {
        Signature built;
        built.wildcard = input_wildcard;
        built.configured = configured_stages;
        built.replaced = replaced_stages;
        for (size_t stage = 0; stage < infos.size(); ++stage) {
            built.wildcard |= WritesOutsideStorage(infos[stage]);
            AddSlots(built, infos[stage], static_cast<u8>(stage));
        }
        return built;
    };
    if (stable_infos) {
        // Bit 4: the signature these inputs build is the kept one (bit 2 compares it whole).
        // Pointer identity stands for the infos' contents: `stable` infos are a graphics
        // pipeline's StageInfos, which only its constructor sets, and the pipeline cache never
        // frees a pipeline while the session lasts (PrepSessionReset clears back_kept). An
        // address is therefore never reused for other infos.
        if (const auto it = back_kept.find(key); it != back_kept.end()) {
            const KeptPublish& kept = it->second;
            if (kept.stable && kept.infos == infos.data() && kept.num_infos == infos.size() &&
                kept.wildcard == input_wildcard && kept.configured == configured_stages &&
                kept.replaced == replaced_stages && kept.memory == &memory &&
                kept.generation == generation && kept.removals == removals &&
                kept.mapping_now == mapping_now && kept.mapping_gen == mapping_gen &&
                kept.deps == deps) {
                Nx2Perf::Add(Counter::BackTrimPublishEarlySkips);
                // Verify: one skip of 16 builds the signature too, which must be the kept one.
                thread_local u32 sampled{};
                if (VerifyOn() && (++sampled & 15) == 0) [[unlikely]] {
                    if (!(build() == kept.signature)) {
                        Nx2Perf::Add(Counter::BackTrimEarlyMismatch);
                        static std::atomic<u32> logged{};
                        if (logged.fetch_add(1, std::memory_order_relaxed) < 8) {
                            LOG_ERROR(HW_GPU,
                                      "Draw prep verify: early publish skip of key {:#x} kept a "
                                      "signature its inputs no longer build ({} infos at {})",
                                      key, infos.size(), fmt::ptr(infos.data()));
                            LatchPrepFailure(
                                fmt::format("early publish skip mismatch, key {:#x}", key));
                        }
                    }
                }
                return;
            }
        }
    }
    Signature signature = build();
    if (const auto it = back_kept.find(key); it != back_kept.end()) {
        // Compared in place: the inputs are copied only on the full path (Publish merges into
        // its own signature; the kept entry takes the one from before).
        const KeptPublish& kept = it->second;
        if (kept.memory == &memory && kept.generation == generation &&
            kept.removals == removals && kept.mapping_now == mapping_now &&
            kept.mapping_gen == mapping_gen && kept.signature == signature &&
            kept.deps == deps) {
            Nx2Perf::Add(Counter::BackTrimPublishSkips);
            return;
        }
    }
    Signature published = signature;
    if (Publish(key, memory, std::move(published), deps, mapping_gen)) {
        back_kept.insert_or_assign(key, KeptPublish{
                                            .memory = &memory,
                                            .generation = generation,
                                            .removals = removals,
                                            .mapping_now = mapping_now,
                                            .mapping_gen = mapping_gen,
                                            .signature = std::move(signature),
                                            .deps = deps,
                                            .infos = infos.data(),
                                            .num_infos = infos.size(),
                                            .stable = stable_infos,
                                            .wildcard = input_wildcard,
                                            .configured = configured_stages,
                                            .replaced = replaced_stages,
                                        });
    }
}

void PrepForgetCompute(const Shader::Info& info) {
    // One layout-independent pipeline can have kept signatures under several dispatch keys.
    // Remove every alias before the allocator can give its address to another pipeline.
    std::erase_if(back_kept, [&](const auto& entry) { return entry.second.infos == &info; });
}

void PrepPublishCompute(const KeplerCompute& kepler_compute, const Tegra::MemoryManager& memory,
                        const Shader::Info& info, const PrepProgramDeps& deps, u64 mapping_gen) {
    if (!g_prep_publish.load(std::memory_order_relaxed)) {
        return;
    }
    const u64 key = ComputeKey(kepler_compute, kepler_compute.IsNativeMode(), memory.GetID());
    const auto* shared_compute = info.shared_native_compute ? &kepler_compute : nullptr;
    const auto build = [&] {
        Signature built;
        built.shared_native_compute = info.shared_native_compute;
        built.watched = info.may_gain_storage_writes;
        built.wildcard = WritesOutsideStorage(info);
        built.configured = 1;
        built.replaced = 1;
        AddSlots(built, info, 0);
        return built;
    };
    if (!Nx2Perf::CsPublishSkipOn()) {
        Publish(key, memory, build(), deps, mapping_gen, shared_compute);
        return;
    }
    // EDEN_NX2_CS_PUBLISH_SKIP: the graphics skips (back trim bits 2 and 4) for
    // compute. Read before Publish: a change while it runs makes the next call take the full path.
    const u64 generation = shader_generation.load(std::memory_order_acquire);
    const u64 removals = removal_seq.load(std::memory_order_acquire);
    const u64 mapping_now = memory.MappingGeneration();
    // The record's programs not marked for removal either: a removal marks the tokens before
    // it moves removal_seq, and Publish would not keep a record with a marked one.
    const auto same_state = [&](const KeptPublish& kept) {
        return kept.memory == &memory && kept.generation == generation &&
               kept.removals == removals && kept.mapping_now == mapping_now &&
               kept.mapping_gen == mapping_gen && kept.deps == deps &&
               kept.record != nullptr &&
               std::ranges::none_of(kept.record->deps, [](const PrepProgramDep& dep) {
                   return dep.token == nullptr ||
                          dep.token->removed.load(std::memory_order_acquire);
               });
    };
    // Verify: a skip also builds the signature and publishes it, which must keep the record.
    const auto skip = [&](const KeptPublish& found) {
        Nx2Perf::Add(Counter::CsPublishSkips);
        if (Nx2Perf::cs_publish_skip != Nx2Perf::CsPublishSkip::Verify) [[likely]] {
            return;
        }
        KeptPublish kept = found;
        Signature built = build();
        const bool same_signature = built == kept.signature;
        // Publish drops the kept entry. A mapping change or a removal since the inputs were read
        // may make it publish again rightly: its outcome is compared only when neither came.
        const bool kept_record =
            Publish(key, memory, std::move(built), deps, mapping_gen, shared_compute);
        const bool settled = memory.MappingGeneration() == mapping_now &&
                             removal_seq.load(std::memory_order_acquire) == removals;
        if (!same_signature || (!kept_record && settled)) {
            Nx2Perf::Add(Counter::CsPublishSkipMismatch);
            static std::atomic<u32> logged{};
            if (logged.fetch_add(1, std::memory_order_relaxed) < 8) {
                LOG_ERROR(HW_GPU, "Draw prep verify: compute publish skip of key {:#x}: {}", key,
                          !same_signature ? "the info no longer builds the kept signature"
                                          : "Publish changed the record");
                LatchPrepFailure(fmt::format("compute publish skip mismatch, key {:#x}", key));
            }
        }
        if (kept_record) {
            back_kept.insert_or_assign(key, std::move(kept));
        }
    };
    // This exact key, program and immutable info already passed build(). A family promotion
    // drops all such skips, and PrepForgetCompute drops the info's skips before address reuse.
    if (const auto it = back_kept.find(key); it != back_kept.end() && it->second.stable &&
                                             it->second.infos == &info && same_state(it->second)) {
        skip(it->second);
        return;
    }
    Signature signature = build();
    if (const auto it = back_kept.find(key);
        it != back_kept.end() && same_state(it->second) && it->second.signature == signature) {
        // This info builds the kept signature too: the next call with it takes the path above
        // (pipelines of one program with other workgroup sizes share the key).
        it->second.infos = &info;
        it->second.stable = true;
        skip(it->second);
        return;
    }
    Signature published = signature;
    if (Publish(key, memory, std::move(published), deps, mapping_gen, shared_compute)) {
        back_kept.insert_or_assign(key, KeptPublish{
                                            .memory = &memory,
                                            .generation = generation,
                                            .removals = removals,
                                            .mapping_now = mapping_now,
                                            .mapping_gen = mapping_gen,
                                            .signature = std::move(signature),
                                            .deps = deps,
                                            .infos = &info,
                                            .num_infos = 1,
                                            .stable = true,
                                            .wildcard = false,
                                            .configured = 1,
                                            .replaced = 1,
                                            .record = &back_published[key],
                                        });
    }
}

bool PrepGraphicsPublished(const Maxwell3D& maxwell3d) {
    auto& engine = const_cast<Maxwell3D&>(maxwell3d);
    return BackPublished(GraphicsKey(maxwell3d, engine.GetNativeMacroEngine().native_turing),
                         engine.GetMemoryManager(), true);
}

void PrepGraphicsMissed(const Maxwell3D& maxwell3d, PrepSigMiss why) {
    auto& engine = const_cast<Maxwell3D&>(maxwell3d);
    const u64 key = GraphicsKey(maxwell3d, engine.GetNativeMacroEngine().native_turing);
    const u64 generation = shader_generation.load(std::memory_order_acquire);
    if (BackPublished(key, engine.GetMemoryManager(), false)) {
        return;
    }
    auto& noted = back_missed[key];
    if (noted.first == generation && noted.second == why) {
        return;
    }
    noted = {generation, why};
    {
        std::scoped_lock lock{signature_mutex};
        signature_table[key] = SignatureEntry{generation, false, why, {}};
    }
    signature_version.fetch_add(1, std::memory_order_acq_rel);
}

u64 PrepProgramRegistered() {
    return program_seq.fetch_add(1, std::memory_order_acq_rel) + 1;
}

void PrepProgramsMarked(size_t count) {
    // After the tokens were set: a front check that reads the new value sees them.
    removal_seq.fetch_add(1, std::memory_order_acq_rel);
    Nx2Perf::Add(Counter::PrepRemovalEntries, count);
}

void PrepShadersRemoved() {
    if (g_prep_publish.load(std::memory_order_relaxed)) {
        Nx2Perf::Add(Counter::PrepShaderRemovals);
        removal_seq.fetch_add(1, std::memory_order_acq_rel);
    }
}

namespace {
/// EDEN_NX2_GPU_CENSUS (step 7a), front: the last max reductions (op 2) sent, by device address,
/// payload and their packet's ring end (PrepCensusQueuedMaxRelease).
struct CensusReduction {
    DAddr device;
    u32 payload;
    u64 end;
};
std::array<CensusReduction, 64> census_reductions{};
size_t census_reduction_next{};

} // Anonymous namespace

void PrepSessionReset() {
    // The front and the back threads are gone. The records' ring positions are the old
    // session's (the next back reads from 0: they would stay live, a drain to one would never
    // end); the signatures are keyed by the old programs' addresses. Completion tickets and
    // packet numbers keep counting (a late fence callback of the old session stays harmless).
    // Ring ends of the old session (the census table).
    census_reductions = {};
    census_reduction_next = 0;
    // The old session's value chains; its slots stay (a late fence callback may still store
    // into them), older sessions' are freed, the new session keys new ones (and may forward
    // again: the kill was its session's).
    value_chains.clear();
    chain_words = 0;
    const u32 ended = ChainGeneration();
    for (ChainSlot& slot : chain_slots) {
        if (slot.device.load(std::memory_order_relaxed) != 0 && ChainSlotGeneration(slot) != ended) {
            slot.done.store(0, std::memory_order_relaxed);
            slot.mismatch.store(0, std::memory_order_relaxed);
            slot.drops.store(0, std::memory_order_relaxed);
            slot.device.store(0, std::memory_order_release);
        }
    }
    chain_generation.fetch_add(1, std::memory_order_relaxed);
    forward_window_end = 0;
    GetLedger().Reset();
    front_query_pages.clear();
    ++ubo_query_pages_added;
    ubo_open_writes.clear();
    ubo_all_until = 0;
    UboTags::back_tags.fill(~0U);
    {
        std::scoped_lock lock{signature_mutex};
        signature_table.clear();
    }
    front_signatures.entries.clear();
    front_signatures.version = 0;
    back_published.clear();
    back_compute_families.clear();
    back_missed.clear();
    back_kept.clear();
    shader_generation.fetch_add(1, std::memory_order_acq_rel);
    signature_version.fetch_add(1, std::memory_order_acq_rel);
    FlushFrontCounts();
    write_check = {};
    g_prep_check_writes = false;
}

// ---- The engines' ordered side effects ----

bool PrepChannel::FrontRead(PrepRead kind, GPUVAddr addr, u64 size, bool forward, bool parks,
                            bool* native_dims) {
    // The queued stores not sent yet are sent first when the read may see them (the readers read
    // guest memory), and at each command list entry, which bounds how long they wait.
    if (!sent->ops.empty() && (kind == PrepRead::Gpfifo || PendingOverlaps(addr, size))) {
        Nx2Perf::Add(Counter::PrepPendingFlushes);
        FlushPending();
    }
    ++front_counts.front_reads;
    const bool dims = native_dims != nullptr;
    if (kind == PrepRead::Qmd) {
        // A new launch descriptor read: the last one's copy outcome is not its dispatch's.
        ResetDims();
        qmd_dims.reset();
    }
    // Acquire forwarding: a read while the back has not passed a forwarded gate.
    bool in_window = false;
    if (forward_window_end != 0) [[unlikely]] {
        in_window = !GpuSplit::Get().Consumed(forward_window_end);
        if (!in_window) {
            forward_window_end = 0;
        }
    }
    CheckResult result =
        GetLedger().Check(memory_manager, kind, addr, size, packet_seq, forward, parks, dims);
    if (result.pending_hit && !sent->ops.empty()) {
        // Unsent stores over the bytes the GPU address check above missed (an alias).
        Nx2Perf::Add(Counter::PrepPendingFlushes);
        FlushPending();
        const bool drained = result.drained;
        result =
            GetLedger().Check(memory_manager, kind, addr, size, packet_seq, forward, parks, dims);
        result.drained |= drained;
    }
    if (dims && result.native_dims) {
        // The newest copy's outcome, for the dispatch from the grid words (DispatchCompute).
        auto& [seq, copy] = dims_copies[result.dims_seq % dims_copies.size()];
        if (seq == result.dims_seq && copy) {
            qmd_dims = copy;
            qmd_dims_grid = addr + 0x30;
        } else {
            // Not kept any more (the ring went on): drained to it after all.
            result = GetLedger().Check(memory_manager, kind, addr, size, packet_seq, forward,
                                       parks, false);
        }
    }
    if (dims) {
        *native_dims = result.native_dims && qmd_dims != nullptr;
    }
    passed_end = result.passed_end;
    if (in_window) [[unlikely]] {
        static_assert(static_cast<u32>(Counter::AcqFwdWindowDrainsGpfifo) -
                          static_cast<u32>(Counter::AcqFwdWindowReadsGpfifo) ==
                      static_cast<u32>(PrepRead::Count));
        const u32 index = static_cast<u32>(kind);
        Nx2Perf::Add(
            static_cast<Counter>(static_cast<u32>(Counter::AcqFwdWindowReadsGpfifo) + index));
        if (result.drained || result.await_ticket != 0) {
            Nx2Perf::Add(
                static_cast<Counter>(static_cast<u32>(Counter::AcqFwdWindowDrainsGpfifo) + index));
        }
    }
    if (result.await_ticket != 0) {
        WaitCompletion(result.await_ticket);
    }
    // Verify: what a worker would forward, for the flush query check (MustFlushRegion).
    if (forward && result.single && (result.overlay || (VerifyOn() && result.store_hit))) {
        forwarded_read =
            ForwardedRead{.seq = packet_seq, .begin = result.begin, .end = result.end};
        if (VerifyOn() && ForwardedStoresCover(result.begin, result.end - result.begin) &&
            real.MustFlushRegion(result.begin, result.end - result.begin,
                                 VideoCommon::CacheType::BufferCache)) [[unlikely]] {
            // Inline: the stores ran. A worker would skip the flush over them (their bytes
            // forwarded): the buffer cache must have nothing to flush there.
            NoteMismatch(Mismatch::Forward, [&] {
                return fmt::format("read {:#x}+{:#x}: queued inline stores cover it, the buffer "
                                   "cache must still flush device {:#x}+{:#x}",
                                   addr, size, result.begin, result.end - result.begin);
            });
        }
    }
    return result.overlay;
}

void PrepChannel::WaitCompletion(u64 ticket) {
    // A reduction (or a fence with a footprint) over the read ran, its write is still to come
    // from its fence callback: a forced fence after it, on the back (callbacks run in order).
    if (TicketDone(ticket)) {
        return;
    }
    Nx2Perf::Add(Counter::PrepCompletionWaits);
    for (u32 attempt = 0; attempt < 4 && !TicketDone(ticket); ++attempt) {
        UrgentCall([&] { real.ReleaseFences(true); }, false, SiteReleaseFences);
    }
    if (!TicketDone(ticket)) {
        static std::atomic<u32> logged{};
        if (logged.fetch_add(1, std::memory_order_relaxed) < 8) {
            LOG_ERROR(HW_GPU, "Draw prep: completion {} not reached after forced fences (at {})",
                      ticket, completed_ticket.load(std::memory_order_relaxed));
        }
    }
}

bool PrepChannel::ForwardedStoresCover(DAddr addr, u64 size) {
    // Direct pages are left out: a direct GPU write recorded before the store may land after it.
    if (!forwarded_read || forwarded_read->seq != packet_seq ||
        Nx2Direct::Pages::AnyIn(addr, size)) {
        return false;
    }
    // The query is for a piece of the read (the memory manager asks page by page).
    if (addr < forwarded_read->begin || addr + size > forwarded_read->end) {
        return false;
    }
    return GetLedger().InlineStoresCover(addr, addr + size);
}

void PrepChannel::Overlay(GPUVAddr addr, void* out, u64 size) {
    GetLedger().Overlay(memory_manager, addr, static_cast<u8*>(out), size);
}

void PrepChannel::CheckNativeDims(GPUVAddr addr, std::span<const u32, 64> descriptor) {
    Nx2Perf::Add(Counter::FrontTrimQmdCheck);
    // The read as without bit 4 (KeplerCompute's native QMD read): drained to the copies, so
    // their outcome is known. It is a launch descriptor read: the kept outcome is put back.
    const std::shared_ptr<DimsCopy> copy = qmd_dims;
    const GPUVAddr grid = qmd_dims_grid;
    std::array<u32, 64> drained{};
    const bool overlay = FrontRead(PrepRead::Qmd, addr, sizeof(drained), true);
    qmd_dims = copy;
    qmd_dims_grid = grid;
    const auto dirty = [&](u64 offset, u64 size) {
        return memory_manager.IsMemoryDirty(addr + offset, size,
                                            VideoCommon::CacheType::BufferCache);
    };
    const bool indirect =
        dirty(0x30, 12) && !dirty(0, 0x30) && !dirty(0x3c, sizeof(drained) - 0x3c);
    memory_manager.ReadBlockUnsafe(addr, drained.data(), sizeof(drained));
    if (overlay) {
        Overlay(addr, drained.data(), sizeof(drained));
    }
    const u8 outcome = copy ? copy->outcome.load(std::memory_order_acquire) : DimsCopy::Queued;
    std::string what;
    for (size_t i = 0; i < drained.size() && what.empty(); ++i) {
        if ((i < 12 || i > 14) && drained[i] != descriptor[i]) {
            what = fmt::format("word {} is {:#x}, drained {:#x}", i, descriptor[i], drained[i]);
        }
    }
    if (what.empty() && outcome == DimsCopy::Failed) {
        // Handled (the dispatch is dropped, logged): counted apart from mismatches.
        Nx2Perf::Add(Counter::FrontTrimQmdCheckFailed);
        return;
    }
    if (what.empty()) {
        const std::span<const u32> words{drained.data() + 12, 3};
        // A direct-guest GPU copy that completed (the front's read of its pending words waits
        // for it) leaves no GPU-modified range: the drained read is direct, from its words.
        std::array<u32, 3> copied{};
        const bool direct_copy = outcome == DimsCopy::Gpu && copy->direct_guest && !indirect &&
                                 copy->snapshot && ReadNativeIndirectDimensions(copy->snapshot,
                                                                                copied);
        if (outcome == DimsCopy::Gpu && !indirect &&
            !(direct_copy && std::ranges::equal(words, copied))) {
            what = direct_copy
                       ? fmt::format("direct-guest GPU copy {:#x}, the drained read is direct "
                                     "with {:#x}",
                                     fmt::join(copied, ","), fmt::join(words, ","))
                       : fmt::format("GPU copy, the drained read is direct (grid {:#x})",
                                     fmt::join(words, ","));
        } else if (outcome == DimsCopy::Inline &&
                   (indirect || !std::ranges::equal(words, copy->dimensions))) {
            what = fmt::format("inline copy {:#x}, the drained read is {} with {:#x}",
                               fmt::join(copy->dimensions, ","), indirect ? "indirect" : "direct",
                               fmt::join(words, ","));
        } else if (outcome != DimsCopy::Gpu && outcome != DimsCopy::Inline) {
            what = fmt::format("copy not run, the drained read is {} with {:#x}",
                               indirect ? "indirect" : "direct", fmt::join(words, ","));
        }
    }
    if (what.empty()) {
        return;
    }
    Nx2Perf::Add(Counter::FrontTrimQmdMismatch);
    static std::atomic<u32> logged{};
    if (logged.fetch_add(1, std::memory_order_relaxed) < 8) {
        LOG_ERROR(HW_GPU, "Front trim check: native grid read of the QMD at {:#x}: {}", addr,
                  what);
    }
}

void PrepChannel::ResetDims() {
    const u64 generation = shader_generation.load(std::memory_order_relaxed);
    if (dims_generation == generation) [[likely]] {
        return;
    }
    // A new session: the old one's copies never ran (or ran on a back that is gone).
    dims_generation = generation;
    qmd_dims.reset();
    qmd_dims_grid = 0;
    dims_copies = {};
}

void PrepChannel::FrontReadFlushed(PrepRead kind, GPUVAddr addr, void* out, u64 size) {
    const bool overlay = FrontRead(kind, addr, size, true);
    // The writers are drained to: the buffer cache holds what they wrote, flushed where it may
    // (BufferQueryNeeded, through the memory manager's front path).
    memory_manager.FlushRegion(addr, size, VideoCommon::CacheType::BufferCache);
    memory_manager.ReadBlockUnsafe(addr, out, size);
    if (overlay) {
        Overlay(addr, out, size);
    }
}

bool PrepChannel::PendingOverlaps(GPUVAddr addr, u64 size) const {
    const GPUVAddr end = addr + size;
    if (end <= sent->pending_begin || sent->pending_end <= addr) {
        return false;
    }
    const auto& ops = sent->ops;
    for (size_t i = 0; i < ops.size(); i += StoreOpWords) {
        if (ops[i] < end && addr < ops[i] + ops[i + 2]) {
            return true;
        }
    }
    return false;
}

void PrepChannel::FlushPending() {
    Emit(Kind::Other, [](std::span<const u8>) {}, {}, nullptr);
}

void PrepChannel::BeginCommandList() {
    if (!UboTagsOn()) {
        return;
    }
    UboFront& ubo = sent->ubo;
    ubo.TagAll();
    // The ranges' bound again (it only grows between two lists).
    ubo.low = ~DAddr{};
    ubo.high = 0;
    for (size_t stage = 0; stage < UboTags::NumStages; ++stage) {
        for (u32 mask = ubo.tracked[stage]; mask != 0; mask &= mask - 1) {
            const UboFront::Range& range = ubo.ranges[stage][std::countr_zero(mask)];
            ubo.low = (std::min)(ubo.low, range.begin);
            ubo.high = (std::max)(ubo.high, range.end);
        }
    }
    Nx2Perf::Add(Counter::UbsFrontLists);
}

void PrepChannel::SendPending() {
    if (!sent->ops.empty() || sent->binds_dirty) {
        FlushPending();
    }
}

void PrepChannel::SetFenceFootprint(GPUVAddr addr, u64 size) {
    fence_footprint.emplace(addr, size);
}

namespace {
/// Set by the first mispredicted reduction: no reduction is predicted any more (process-wide).
std::atomic<bool> reduce_predictions_killed{};

/// Reductions whose old value the queued packets fix are released as predicted payloads. Off for
/// good after a mispredict.
bool PredictReductions() {
    return !reduce_predictions_killed.load(std::memory_order_relaxed);
}

/// The back made another value than the front predicted (and forwarded): a failure. Later
/// reductions are not predicted (they drain as without prediction).
void NoteReduceMispredict(GPUVAddr address, u32 op, u32 predicted, u32 value) {
    Nx2Perf::Add(Counter::PrepReduceMispredict);
    if (!reduce_predictions_killed.exchange(true, std::memory_order_relaxed)) {
        Nx2Perf::counters.values[static_cast<size_t>(Counter::PrepReduceKilled)].store(
            1, std::memory_order_relaxed);
        LOG_ERROR(HW_GPU, "Draw prep: reduction predictions off (kill switch) after a mispredict");
    }
    static std::atomic<u32> logged{};
    if (logged.fetch_add(1, std::memory_order_relaxed) < 16) {
        LOG_ERROR(HW_GPU, "Draw prep: reduction at {:#x} (op {}) predicted {:#x}, made {:#x}",
                  address, op, predicted, value);
    }
    LatchPrepFailure(fmt::format("reduction at {:#x} (op {}) predicted {:#x}, made {:#x}", address,
                                 op, predicted, value));
}

} // Anonymous namespace

u64 PrepCensusQueuedMaxRelease(DAddr device, u32 value) {
    auto& split = GpuSplit::Get();
    u64 producer = 0;
    for (const CensusReduction& reduction : census_reductions) {
        if (reduction.end == 0 || reduction.device != device || reduction.payload < value ||
            reduction.end > split.WritePosition() || split.Consumed(reduction.end)) {
            continue;
        }
        // The oldest queued one meets the acquire first.
        producer = producer == 0 ? reduction.end : (std::min)(producer, reduction.end);
    }
    return producer;
}

bool PrepChannel::StatsKnownMeets(GPUVAddr addr, u32 value, u32 operation) {
    const auto meets = [value, operation](u32 word) {
        switch (operation) {
        case Tegra::Nx2SemaphoreWaiters::AcquireEqual:
            return word == value;
        case Tegra::Nx2SemaphoreWaiters::AcquireGequal:
            return word >= value;
        case Tegra::Nx2SemaphoreWaiters::AcquireMask:
            return (word & value) != 0;
        default:
            return false;
        }
    };
    if (GetLedger().AnyKeptWordMeets(memory_manager, addr, packet_seq, meets)) {
        return true;
    }
    const auto device = memory_manager.GpuToCpuAddress(addr);
    return operation == Tegra::Nx2SemaphoreWaiters::AcquireGequal && device &&
           PrepCensusQueuedMaxRelease(*device, value) != 0;
}

namespace {
/// A fenced reduction's write at its fence (PrepChannel::Reduction); `chain`: its value chain
/// entry to check (null: none).
void FencedReduction(Tegra::MemoryManager* memory, GPUVAddr address, u32 payload, u32 op,
                     u64 ticket, bool predicted, u32 expected, const ChainEntry* chain) {
    bool completed = false;
    SCOPE_EXIT {
        if (!completed) {
            CompleteTicket(ticket);
            if (chain != nullptr && chain->predicted) {
                Nx2Perf::Add(Counter::AcqFwdUnchecked);
                ChainKill(ChainSlotGeneration(*chain->slot),
                          fmt::format("fenced reduction at {:#x} dropped unchecked", address));
            }
        }
    };
    u32 base;
    u32 value;
    {
        Common::Nx2Direct::DeviceWriteScope guard{memory->GpuToCpuAddress(address).value_or(0),
                                                  sizeof(u32)};
        if (!guard) [[unlikely]] {
            return;
        }
        base = memory->Read<u32>(address);
        value = Reduce(op, base, payload);
        memory->Write<u32>(address, value);
    }
    if (predicted && value != expected) [[unlikely]] {
        NoteReduceMispredict(address, op, expected, value);
    }
    if (chain != nullptr) [[unlikely]] {
        ChainBackCheck(*chain, base, value, address, op, payload, false);
    }
    CompleteTicket(ticket);
    completed = true;
    // Always: a parked acquire that passed this reduction waits for this wake.
    if (const auto written = memory->GpuToCpuAddress(address)) {
        // EDEN_NX2_SEM_MIRROR: over a mirrored value GPU acquires see the reduction of that.
        const u32 seen = Tegra::Nx2SemMirrorOn()
                             ? Tegra::Nx2MirrorShadow::Get().NoteCombinedRelease(
                                   *written, address, base, value,
                                   [op, payload](u32 current) {
                                       return Reduce(op, current, payload);
                                   })
                             : value;
        Tegra::Nx2SemaphoreWaiters::Get().OnWrite(*written, seen, Nx2Perf::SemRelease::Reduction);
    }
}
} // Anonymous namespace

void PrepChannel::Reduction(GPUVAddr address, u32 payload, u32 op) {
    // The old value is the back's to read: GPU writes queued before it change it. Both ways
    // write one word.
    Footprint footprint;
    footprint.Add(address, address + sizeof(u32));
    // Where the queued packets fix the old value exactly, the new one is known: a release
    // record a semaphore read takes without a drain. Only a reduction the back makes at its
    // packet (the direct path: its read is where the base was taken; a fence callback reads
    // later, after newer packets) is predicted, and the back keeps to that path for it. The back
    // still makes the value and checks it.
    // A word that is not direct now is fenced: parking semaphore readers need not drain to it
    // (Ledger::Check); the write wakes them.
    Counter not_direct = Counter::Count;
    if (const auto device = memory_manager.GpuToCpuAddress(address); !device) {
        not_direct = Counter::PrepReduceUnpredNdUnmapped;
    } else if (!Nx2Direct::Pages::AnyIn(*device, sizeof(u32))) {
        not_direct = Counter::PrepReduceUnpredNdNotPromoted;
    } else if (Nx2Direct::Pages::DemotedIn(*device, sizeof(u32))) {
        not_direct = Counter::PrepReduceUnpredNdDemoted;
    }
    const bool fenced = not_direct != Counter::Count;
    if (fenced) {
        Nx2Perf::Add(Counter::PrepReduceFenced);
    }
    // The value chain's prediction for a fenced reduction, which the back checks.
    ChainEntry chain_entry{};
    ValueChain* chain = nullptr;
    {
        const auto device = memory_manager.GpuToCpuAddress(address);
        chain = device ? ChainFind(*device) : nullptr;
        if (fenced && device) {
            Nx2Perf::Add(Counter::HsRedFenced);
            if (chain == nullptr) {
                if (ChainSlot* const slot = ChainSlotFor(*device)) {
                    chain = ChainInsert(*device, slot);
                    Nx2Perf::Add(Counter::HsChainWords);
                } else {
                    Nx2Perf::Add(Counter::AcqFwdSlotFull);
                }
            }
            if (chain != nullptr) {
                ChainRefresh(*chain);
                chain_entry.slot = chain->slot;
                chain_entry.number = ++chain->sent;
                chain_entry.drops = chain->slot->drops.load(std::memory_order_relaxed);
            }
            if (chain != nullptr && chain->valid) {
                chain_entry.predicted = true;
                chain_entry.base = chain->value;
                chain_entry.value = Reduce(op, chain_entry.base, payload);
                chain->value = chain_entry.value;
                Nx2Perf::Add(Counter::HsRedPredicted);
                Nx2Perf::Add(Counter::AcqFwdRedPredicted);
            } else {
                Nx2Perf::Add(Counter::HsRedUnseeded);
                Nx2Perf::Add(Counter::AcqFwdRedUnseeded);
            }
        } else if (chain != nullptr) {
            // A direct-path reduction over a chain word: its value is not followed.
            ChainWriteHazard(*chain, *device);
            ChainDrop(*chain, true);
            Nx2Perf::Add(Counter::HsChainWrDirect);
            Nx2Perf::Add(Counter::AcqFwdDropsDirect);
        }
    }
    bool predicted = false;
    u32 expected = 0;
    if (PredictReductions()) {
        Ledger::Unknown why{};
        std::optional<u32> base;
        if (fenced) {
            why = Ledger::Unknown::NotDirect;
            Nx2Perf::Add(not_direct);
        } else {
            base = GetLedger().KnownWord(memory_manager, address, packet_seq, why);
        }
        if (base) {
            predicted = true;
            expected = Reduce(op, *base, payload);
            footprint.release.emplace(address, expected);
            Nx2Perf::Add(Counter::PrepReducePredicted);
        } else {
            Nx2Perf::Add(static_cast<Counter>(Site(Counter::PrepReduceUnpredWildcard) +
                                              static_cast<u32>(why)));
        }
    }
    next_origin = static_cast<u8>(fenced ? Origin::ReductionFenced : Origin::Reduction);
    // Its write completes after its packet (at its fence, or as a payload release): front reads
    // over it wait for that (WaitCompletion; MME reads through the query pages too).
    const u64 ticket = ++last_ticket;
    next_ticket = ticket;
    const bool chained = chain_entry.predicted;
    if (chain_entry.slot != nullptr) [[unlikely]] {
        chain->last_ticket = ticket;
        ChainPut(ticket, chain_entry);
    }
    NoteQueryPages(memory_manager, address, sizeof(u32));
    const u64 end = Emit(Kind::Other,
         [this, address, payload, op, ticket, predicted, fenced, chained,
          expected](std::span<const u8>) {
             // A dropped packet (an exception) completes its ticket: reads stop waiting for it.
             bool handed = false;
             bool checked = false;
             SCOPE_EXIT {
                 if (!handed) {
                     CompleteTicket(ticket);
                 }
                 if (chained && !handed && !checked) [[unlikely]] {
                     Nx2Perf::Add(Counter::AcqFwdUnchecked);
                     ChainKill(ChainGeneration(),
                               fmt::format("reduction at {:#x} dropped unchecked", address));
                 }
             };
             auto* const memory = &memory_manager;
             const ChainEntry chain = ChainTake(ticket);
             if (chained && !chain.predicted) [[unlikely]] {
                 // Its entry was overwritten: the prediction can't be checked.
                 checked = true; // counted here
                 Nx2Perf::Add(Counter::AcqFwdUnchecked);
                 ChainKill(ChainGeneration(), fmt::format("reduction at {:#x} (ticket {}) "
                                                          "unchecked",
                                                          address, ticket));
             }
             const auto device = memory->GpuToCpuAddress(address);
             const bool direct = device && Nx2Direct::Pages::AnyIn(*device, sizeof(u32)) &&
                                 !Nx2Direct::Pages::DemotedIn(*device, sizeof(u32));
             if (fenced && direct) {
                 // Promoted since the front looked: the direct path, as for any direct word (a
                 // CPU read-modify-write could race the GPU's direct writes). Its payload
                 // release wakes the parked readers that passed it.
                 Nx2Perf::Add(Counter::PrepReduceFencedFlip);
             }
             if (direct || (predicted && device)) {
                 // Direct memory: the read waits for the GPU writes recorded before it, and the
                 // value is released on the GPU timeline like a payload (front reads of direct
                 // pages wait for pending GPU writes themselves). A predicted reduction stays
                 // here also if its pages were demoted since: its base is the inline store the
                 // front took, which this read finds (no fence write over it was queued).
                 const u32 base = memory->Read<u32>(address);
                 const u32 value = Reduce(op, base, payload);
                 if (predicted && value != expected) [[unlikely]] {
                     NoteReduceMispredict(address, op, expected, value);
                 }
                 if (chain.slot != nullptr) [[unlikely]] {
                     // Flipped to direct: checked here, its value made at the packet.
                     ChainBackCheck(chain, base, value, address, op, payload, true);
                     checked = true;
                 }
                 if (Tegra::Nx2SemMirrorOn()) {
                     // Over a mirrored value GPU acquires see the reduction of that, from when
                     // the release below writes guest memory.
                     auto& shadow = Tegra::Nx2MirrorShadow::Get();
                     if (const auto mirrored = shadow.Read(*device, base)) {
                         shadow.SetAfter(*device, Reduce(op, *mirrored, payload), value,
                                         *mirrored, base);
                     }
                 }
                 real.Query(address, VideoCommon::QueryType::Payload,
                            VideoCommon::QueryPropertiesFlags::IsAFence, value, 0);
                 return;
             }
             if (chain.slot != nullptr) [[unlikely]] {
                 real.SignalFence(
                     [memory, address, payload, op, ticket, predicted, expected, chain] {
                         FencedReduction(memory, address, payload, op, ticket, predicted,
                                         expected, &chain);
                     });
             } else {
                 real.SignalFence([memory, address, payload, op, ticket, predicted, expected] {
                     FencedReduction(memory, address, payload, op, ticket, predicted, expected,
                                     nullptr);
                 });
             }
             handed = true;
         },
         {}, &footprint);
    // Also for sem_park_already_known (EDEN_NX2_DRAWPREP_STATS).
    static const bool census = GpuCensus::On() || Nx2Perf::DrawPrepStats();
    if (census && op == 2) [[unlikely]] {
        if (const auto device = memory_manager.GpuToCpuAddress(address)) {
            census_reductions[census_reduction_next++ % census_reductions.size()] = {
                .device = *device, .payload = payload, .end = end};
        }
    }
}

void PrepChannel::CbData(GPUVAddr address, const u32* words, size_t bytes) {
    const std::span<const u8> data{reinterpret_cast<const u8*>(words), bytes};
    auto& ops = sent->ops;
    auto& ledger = GetLedger();
    const u64 next_record = ledger.Head();
    bool merged = false;
    if (const auto position =
            ledger.AddPending(packet_seq + 1, memory_manager, address, data,
                              ops.empty() ? ~0ULL : ops.back(), merged)) {
        // A store the next packet carries; the bytes stay in the ledger (one copy).
        if (merged) {
            ops[ops.size() - 2] += bytes;
        } else {
            ops.insert(ops.end(), {address, *position, u64{bytes}, next_record});
        }
        if (UboTagsOn()) {
            const DAddr end = ledger.NewestRange().end;
            if (sent->ubo.NoteWrite(end - bytes, end)) {
                Nx2Perf::Add(Counter::UbsFrontWrites);
            }
        }
        sent->pending_begin = (std::min)(sent->pending_begin, address);
        sent->pending_end = (std::max)(sent->pending_end, address + bytes);
        sent->pending_bytes += bytes;
        if (sent->pending_bytes >= 256_KiB || ops.size() >= 64 * StoreOpWords) {
            FlushPending();
        }
        return;
    }
    Footprint footprint;
    footprint.type = FootType::Store;
    footprint.ranges.emplace_back(address, address + bytes);
    next_origin = static_cast<u8>(Origin::Cbuf);
    Emit(Kind::Other,
         [this, address](std::span<const u8> stored) {
             memory_manager.WriteBlockCached(address, stored.data(), stored.size());
         },
         data, &footprint);
}

void PrepChannel::AccelerateInlineToMemory(GPUVAddr address, size_t copy_size,
                                           std::span<const u8> memory) {
    Footprint footprint;
    footprint.type = FootType::Store;
    footprint.ranges.emplace_back(address, address + copy_size);
    const std::span<const u8> data = memory.first((std::min)(copy_size, memory.size()));
    // The front's attribution (Nx2Inline::source, thread-local) for the back's counters.
    const Nx2Inline::Source source = Nx2Inline::source;
    if (data.size() > 1_MiB) {
        // Bigger than a packet should be: the bytes go on the heap.
        auto* const heap = new std::vector<u8>(data.begin(), data.end());
        footprint.type = FootType::Writer;
        next_origin = static_cast<u8>(Origin::Inline);
        Emit(Kind::Other,
             [this, address, copy_size, heap, source](std::span<const u8>) {
                 const std::unique_ptr<std::vector<u8>> owned{heap};
                 Nx2Inline::SourceScope inline_source{source};
                 real.AccelerateInlineToMemory(address, copy_size, *owned);
             },
             {}, &footprint);
        return;
    }
    next_origin = static_cast<u8>(Origin::Inline);
    Emit(Kind::Other,
         [this, address, copy_size, source](std::span<const u8> stored) {
             Nx2Inline::SourceScope inline_source{source};
             real.AccelerateInlineToMemory(address, copy_size, stored);
         },
         data, &footprint);
}

void PrepChannel::RenderEnable(u32 mode, GPUVAddr address) {
    // The condition's compare (an occlusion test HLE's, which the registers don't hold) is
    // evaluated by the mirror, as the front would: CurrentRenderCondition gives it.
    Emit(Kind::Other,
         [this, mode, address](std::span<const u8>) {
             back3d->hle_render_condition = Maxwell3D::RenderCondition{
                 static_cast<Maxwell3D::Regs::RenderEnable::Mode>(mode), address};
             back3d->ProcessQueryCondition();
             back3d->hle_render_condition.reset();
         },
         {}, nullptr);
}

void PrepChannel::DmaLaunch(const MaxwellDMA& dma) {
    using LaunchDMA = MaxwellDMA::LaunchDMA;
    constexpr size_t RegBytes =
        offsetof(MaxwellDMA::Regs, src_params) + sizeof(MaxwellDMA::Regs::src_params);
    const auto& regs = dma.regs;
    const auto& launch = regs.launch_dma;
    // A one-word semaphore writes its 32-bit payload, a four-word one the payload and a timestamp
    // (MaxwellDMA::ReleaseSemaphore: a report without and with HasTimeout).
    const u64 semaphore_bytes =
        launch.semaphore_type == LaunchDMA::SemaphoreType::RELEASE_ONE_WORD_SEMAPHORE ? 4 : 16;
    Footprint footprint;
    if (launch.dst_memory_layout == LaunchDMA::MemoryLayout::PITCH) {
        // As the census: the rows written (a remapped copy's components counted).
        const u64 rows = launch.multi_line_enable ? (std::max<u32>)(regs.line_count, 1) : 1;
        const u64 line_bytes =
            launch.remap_enable ? u64{regs.line_length_in} *
                                      (regs.remap_const.component_size_minus_one + 1) *
                                      (regs.remap_const.num_dst_components_minus_one + 1)
                                : u64{regs.line_length_in};
        // The pitch is signed: rows of a flipped copy go down from the first one.
        const s64 span = static_cast<s64>(rows - 1) * s64{regs.pitch_out};
        const GPUVAddr dst = GPUVAddr(regs.offset_out);
        if (span >= 0) {
            footprint.Add(dst, dst + static_cast<u64>(span) + line_bytes);
        } else {
            footprint.Add(dst - static_cast<u64>(-span), dst + line_bytes);
        }
        if (launch.semaphore_type != LaunchDMA::SemaphoreType::NONE) {
            const GPUVAddr semaphore = regs.semaphore.address;
            footprint.Add(semaphore, semaphore + semaphore_bytes);
        }
    } else {
        Nx2Perf::Add(Counter::PrepWildDma);
        footprint.Wildcard();
    }
    if (launch.semaphore_type != LaunchDMA::SemaphoreType::NONE) {
        // The mirror engine releases it as a query on the back (MME reads wait for it).
        NoteQueryPages(memory_manager, regs.semaphore.address, semaphore_bytes);
    }
    const std::span<const u8> data{reinterpret_cast<const u8*>(&regs), RegBytes};
    next_origin = static_cast<u8>(Origin::Dma);
    if (UboTagsOn()) {
        // The engine picks its copy by more than the launch layout (swizzling by the page
        // kind, clears, remaps): the bytes it writes are not taken from the footprint.
        sent->ubo.TagAll();
        Nx2Perf::Add(Counter::UbsFrontDma);
    }
    Emit(Kind::Other,
         [this](std::span<const u8> stored) {
             std::memcpy(&back_dma->regs, stored.data(), stored.size());
             back_dma->Launch();
         },
         data, &footprint);
}

void PrepChannel::Blit(const Tegra::Engines::Fermi2D& fermi) {
    Footprint footprint;
    Nx2Perf::Add(Counter::PrepWildBlit);
    footprint.Wildcard();
    const std::span<const u8> data{reinterpret_cast<const u8*>(&fermi.regs), sizeof(fermi.regs)};
    next_origin = static_cast<u8>(Origin::Dma);
    Emit(Kind::Other,
         [this](std::span<const u8> stored) {
             std::memcpy(&back_2d->regs, stored.data(), stored.size());
             back_2d->Blit();
         },
         data, &footprint);
}

void PrepChannel::UploadBlockLinear(const Tegra::Engines::Upload::Registers& regs,
                                    std::span<const u8> data) {
    Footprint footprint;
    Nx2Perf::Add(Counter::PrepWildUpload);
    footprint.Wildcard();
    // The bytes WriteBlockLinear writes back (all of its destination).
    const GPUVAddr dest = regs.dest.Address();
    footprint.wild_bound.emplace(dest,
                                 dest + Tegra::Engines::Upload::State::BlockLinearSize(regs));
    next_origin = static_cast<u8>(Origin::Dma);
    Emit(Kind::Other,
         [this, regs](std::span<const u8> stored) {
             Tegra::Engines::Upload::State::WriteBlockLinear(
                 memory_manager, regs, stored, sent->upload_scratch,
                 Tegra::Engines::Upload::State::MaxwellOrderAt(real, regs));
         },
         data, &footprint);
}

// ---- RasterizerInterface ----

void PrepChannel::Draw(bool is_indexed, u32 instance_count) {
    Footprint footprint;
    PredictGraphics(footprint);
    Emit(Kind::Draw,
         [this, is_indexed, instance_count](std::span<const u8>) {
             if (back3d->ShouldExecute()) {
                 real.Draw(is_indexed, instance_count);
             } else {
                 Core::g_nx2_cond_dropped_draws.fetch_add(1, std::memory_order_relaxed);
                 Nx2Perf::Add(Counter::CondDropped);
                 // Its programs may be used by dropped draws only: known from now on.
                 real.PublishPrepSignature(is_indexed);
             }
         },
         {}, &footprint);
}

namespace {
std::shared_ptr<VideoCore::NativeIndirectBuffer> TokenSnapshot(
    const std::shared_ptr<VideoCore::NativeIndirectBuffer>& token);
} // Anonymous namespace

void PrepChannel::DrawIndirect() {
    Footprint footprint;
    PredictGraphics(footprint);
    // A native array draw's command: the token of its capture, whose packet went first.
    const auto& command = front3d.draw_manager.indirect_state.host_command;
    auto* const held =
        command ? new std::shared_ptr<VideoCore::NativeIndirectBuffer>(command) : nullptr;
    // EDEN_NX2_NATIVE_ARRAY_DRAW=pre|direct|verify: the command as the front read it.
    const auto host_words = front3d.draw_manager.indirect_state.host_words;
    Emit(Kind::DrawIndirect,
         [this, held, host_words](std::span<const u8>) {
             const std::unique_ptr<std::shared_ptr<VideoCore::NativeIndirectBuffer>> owned{held};
             auto& params = back3d->draw_manager.indirect_state;
             params.host_command = owned ? TokenSnapshot(*owned) : nullptr;
             params.host_words = host_words;
             if (owned && !params.host_command) {
                 // No snapshot (counted as a null token): no command to draw from. Its programs
                 // may be used by dropped draws only, as a condition-dropped draw's.
                 params.host_words.reset();
                 real.PublishPrepSignature(params.is_indexed);
                 return;
             }
             if (back3d->ShouldExecute()) {
                 real.DrawIndirect();
             } else {
                 Core::g_nx2_cond_dropped_draws.fetch_add(1, std::memory_order_relaxed);
                 Nx2Perf::Add(Counter::CondDropped);
                 real.PublishPrepSignature(params.is_indexed);
             }
             params.host_command.reset();
             params.host_words.reset();
         },
         {}, &footprint);
}

void PrepChannel::DrawTexture() {
    Emit(Kind::DrawTexture, [this](std::span<const u8>) { real.DrawTexture(); }, {}, nullptr);
}

void PrepChannel::Clear(u32 layer_count) {
    Emit(Kind::Clear,
         [this, layer_count](std::span<const u8>) {
             if (back3d->ShouldExecute()) {
                 real.Clear(layer_count);
             }
         },
         {}, nullptr);
}

void PrepChannel::DispatchCompute() {
    Footprint footprint;
    PredictCompute(footprint);
    // front trim bit 4: a dispatch from the grid words its launch descriptor read took
    // natively carries the newest copy's outcome there (read on the back, after the copy ran).
    std::shared_ptr<DimsCopy>* dims = nullptr;
    ResetDims();
    if (qmd_dims) {
        if (front_compute.GetIndirectComputeAddress() == qmd_dims_grid) {
            dims = new std::shared_ptr<DimsCopy>(std::move(qmd_dims));
        }
        qmd_dims.reset();
    }
    Emit(Kind::Dispatch,
         [this, dims](std::span<const u8>) {
             const std::unique_ptr<std::shared_ptr<DimsCopy>> copy{dims};
             auto& bc = *back_compute;
             // The mirror's grid as sent, put back after an inline outcome's direct dispatch.
             std::optional<std::pair<LaunchParams, std::optional<GPUVAddr>>> sent_grid;
             SCOPE_EXIT {
                 if (sent_grid) {
                     std::tie(bc.launch_description, bc.indirect_compute) = *sent_grid;
                 }
             };
             if (copy) {
                 const DimsCopy& made = **copy;
                 switch (made.outcome.load(std::memory_order_acquire)) {
                 case DimsCopy::Gpu:
                     break; // indirect, from where the copy wrote
                 case DimsCopy::Inline: {
                     // What the drained read had: the words in guest memory, a direct grid
                     // (an empty one dispatches nothing).
                     Nx2Perf::Add(Counter::FrontTrimQmdInline);
                     const auto& grid = made.dimensions;
                     if (grid[0] == 0 || (grid[1] & 0xffff) == 0 || (grid[2] & 0xffff) == 0) {
                         return;
                     }
                     sent_grid.emplace(bc.launch_description, bc.indirect_compute);
                     bc.indirect_compute.reset();
                     bc.launch_description.grid_dim_x.Assign(grid[0]);
                     bc.launch_description.grid_dim_y.Assign(grid[1] & 0xffff);
                     bc.launch_description.grid_dim_z.Assign(grid[2] & 0xffff);
                     break;
                 }
                 case DimsCopy::Failed: {
                     // Not dispatched (the QMD still completes; the copy's packet zeroed the
                     // words). A failure EDEN_NX2_FAULT_DIMS_COPY=fail injected is expected
                     // (logged); any other latches.
                     Nx2Perf::Add(Counter::FrontTrimQmdFailed);
                     if (!made.injected) {
                         LatchPrepFailure(fmt::format(
                             "native dimensions copy for an indirect dispatch at {:#x} failed: "
                             "not dispatched",
                             bc.indirect_compute.value_or(0)));
                         return;
                     }
                     static std::atomic<u32> logged{};
                     if (logged.fetch_add(1, std::memory_order_relaxed) < 8) {
                         LOG_ERROR(HW_GPU,
                                   "Draw prep back: native dimensions copy for the indirect "
                                   "dispatch at {:#x} failed (injected): not dispatched",
                                   bc.indirect_compute.value_or(0));
                     }
                     return;
                 }
                 default:
                     // Not run before its dispatch's packet: the packet order is broken.
                     LatchPrepFailure(fmt::format(
                         "native dimensions copy for an indirect dispatch at {:#x} had not run",
                         bc.indirect_compute.value_or(0)));
                     return;
                 }
             }
             if (!GpuSplit::IsBackThread()) {
                 // Inline: a rejected shader's exception reaches the front's dispatch.
                 real.DispatchCompute();
                 return;
             }
             try {
                 real.DispatchCompute();
             } catch (const Shader::Exception& error) {
                 // The front went on: the back stands in (its mirror holds the dispatch's
                 // state) and latches a failure for the front's next native dispatch.
                 Nx2Perf::Add(Counter::PrepBackRejects);
                 if (!back_compute->RejectedDispatch(error, nullptr)) {
                     compute_rejected.store(true, std::memory_order_relaxed);
                 }
             }
         },
         {}, &footprint);
}

// ---- Native indirect draws (S3): preflight proofs and capture tokens ----

namespace {
/// A native indirect capture the front sent as a packet: the back makes the real snapshot at the
/// packet's place in the order and publishes where its words land (the view).
struct NativeToken final : VideoCore::NativeIndirectBuffer {
    std::shared_ptr<VideoCore::NativeIndirectBuffer> inner; ///< Back: the real snapshot
    VideoCore::NativeIndirectHostView view;                  ///< Back: where its words land
    u64 end_position{};                                      ///< Front: the end of its packet
    std::thread::id front_thread;
    std::atomic<bool> filled{}; ///< Back: inner and view set (release)

    ~NativeToken() override {
        // The real snapshot returns to the back's pool (its deleter): released on the back.
        auto& split = GpuSplit::Get();
        if (inner && split.Active() && !GpuSplit::IsBackThread() &&
            std::this_thread::get_id() == front_thread) {
            auto* const heap =
                new std::shared_ptr<VideoCore::NativeIndirectBuffer>(std::move(inner));
            split.Defer([heap] { delete heap; });
        }
    }
};

NativeToken* AsToken(const std::shared_ptr<VideoCore::NativeIndirectBuffer>& snapshot) {
    return static_cast<NativeToken*>(snapshot.get());
}

std::shared_ptr<VideoCore::NativeIndirectBuffer> TokenSnapshot(
    const std::shared_ptr<VideoCore::NativeIndirectBuffer>& token) {
    return AsToken(token)->inner;
}

/// A program set (its footprint for the native indirect preflight; sessions and shader
/// invalidations change it).
u64 NativeKey(const Maxwell3D& maxwell3d, bool native) {
    return Mix(Mix(GraphicsKey(maxwell3d, native),
                   shader_generation.load(std::memory_order_acquire)),
               removal_seq.load(std::memory_order_acquire));
}

/// A storage binding made from a descriptor's two words (and the mapping: sizes clamp to it), as
/// a table entry or not (EDEN_NX2_TABLE_PTR_REACH_MIB).
u64 BindingKey(const Tegra::MemoryManager& memory, bool native, bool table, u64 word0,
               u64 word1) {
    return Mix(Mix(Mix(u64{memory.GetID()} << 2 | (table ? 2 : 0) | (native ? 1 : 0),
                       memory.MappingGeneration()),
                   word0),
               word1);
}
} // Anonymous namespace

bool PrepChannel::FrontAliases(GPUVAddr address, u64 size,
                               std::span<const std::pair<DAddr, u64>> target) {
    // BufferCache::GuestBuffersAlias: page tables only (an unmapped byte aliases anything).
    if (size == 0) {
        return false;
    }
    const u64 generation = memory_manager.MappingGeneration();
    auto& memo = sent->native_segments;
    const u64 key = Mix(Mix(address, size), generation);
    auto it = memo.find(key);
    if (it == memo.end() || it->second.generation != generation || it->second.address != address ||
        it->second.size != size) {
        if (memo.size() >= 4096) {
            memo.clear();
        }
        Sent::Segments segments{generation, address, size, true, {}};
        if (!memory_manager.IsFullyMappedRange(address, size)) {
            segments.mapped = false;
        } else {
            for (const auto& [part, bytes] : memory_manager.GetSubmappedRange(address, size)) {
                const auto physical = memory_manager.GpuToCpuAddress(part);
                if (!physical) {
                    segments.mapped = false;
                    break;
                }
                segments.ranges.emplace_back(*physical, bytes);
            }
        }
        it = memo.insert_or_assign(key, std::move(segments)).first;
    }
    if (!it->second.mapped) {
        return true;
    }
    for (const auto& [begin, bytes] : it->second.ranges) {
        for (const auto& [target_begin, target_bytes] : target) {
            if (begin < target_begin + target_bytes && target_begin < begin + bytes) {
                return true;
            }
        }
    }
    return false;
}

bool PrepChannel::FrontStorageSafe(GPUVAddr descriptor, bool native,
                                   std::span<const std::pair<DAddr, u64>> target, bool table) {
    // BufferCache::StorageBufferAliases (negated): the descriptor mapped, holding no data the
    // back would flush, apart from the window, and the buffer it binds apart from it too.
    constexpr u64 bytes = 16;
    if ((descriptor & 0xfff) + bytes > 0x1000 ||
        !memory_manager.IsFullyMappedRange(descriptor, bytes)) {
        return false; // unsure: the back answers
    }
    const auto device = memory_manager.GpuToCpuAddress(descriptor);
    if (!device || FrontAliases(descriptor, bytes, target)) {
        return false;
    }
    // The words first: their reads drain to the queued writers over them (queued stores are
    // overlaid). Then the back's GPU-modified state there is what its check will see, once the
    // writers a newer store covers ran too (FrontClean reads it as of the drains).
    Nx2Perf::Add(Counter::FrontDescChecks);
    const u64 start = Nx2Perf::enabled ? NowNs() : 0;
    Ledger& ledger = GetLedger();
    const u64 records = ledger.checked_records;
    const u64 index_hits = ledger.index_hits;
    const u64 index_fallbacks = ledger.index_fallbacks;
    const u64 newest_records = ledger.newest_records;
    const u64 overlay_records = ledger.overlay_records;
    const u64 fallback_records = ledger.fallback_records;
    const u64 wide_records = ledger.wide_records;
    u32 overlays = 0;
    std::array<u64, 2> words{};
    for (size_t i = 0; i < words.size(); ++i) {
        // ReadFront64, its overlay counted.
        const GPUVAddr address = descriptor + i * sizeof(u64);
        const bool overlay = FrontRead(PrepRead::Cbuf, address, sizeof(u64), true);
        words[i] = memory_manager.Read<u64>(address);
        if (overlay) {
            Overlay(address, &words[i], sizeof(u64));
            ++overlays;
        }
    }
    const u64 word0 = words[0];
    const u64 word1 = words[1];
    Nx2Perf::Add(Counter::FrontDescLedgerRecords, ledger.checked_records - records);
    Nx2Perf::Add(Counter::FrontDescIndexHits, ledger.index_hits - index_hits);
    Nx2Perf::Add(Counter::FrontDescIndexFallbacks, ledger.index_fallbacks - index_fallbacks);
    Nx2Perf::Add(Counter::FrontDescOverlays, overlays);
    if (Nx2Perf::enabled) {
        Nx2Perf::Add(Counter::FrontDescCheckNs, NowNs() - start);
    }
    const u64 writer = ledger.NewestWriterEnd(*device, *device + bytes);
    Nx2Perf::Add(Counter::FrontDescNewestRecords, ledger.newest_records - newest_records);
    Nx2Perf::Add(Counter::FrontDescOverlayRecords, ledger.overlay_records - overlay_records);
    Nx2Perf::Add(Counter::FrontDescFallbackRecords, ledger.fallback_records - fallback_records);
    Nx2Perf::Add(Counter::FrontDescWideRecords, ledger.wide_records - wide_records);
    if (writer != 0) {
        GpuSplit::Get().DrainTo(writer, static_cast<u32>(Counter::PrepDrainOther));
    }
    if (!FrontClean(*device, bytes)) {
        return false;
    }
    const auto it =
        sent->native_bindings.find(BindingKey(memory_manager, native, table, word0, word1));
    if (it == sent->native_bindings.end()) {
        Nx2Perf::Add(Counter::PrepNativeBindingMisses);
        return false;
    }
    const auto [gpu_addr, size] = it->second;
    return gpu_addr == 0 || size == 0 || !FrontAliases(gpu_addr, size, target);
}

bool PrepChannel::FrontNativeAccepts(const VideoCore::NativeIndirectProof& footprint,
                                     u32 draw_count, bool native) {
    // GraphicsPipeline::SupportsNativeIndirectParameters over the pipeline's descriptors (the
    // back's footprint) with the front's bindings and window; only an accept is answered here.
    if (draw_count == 0 || draw_count > footprint.max_draw_count) {
        return false;
    }
    const GPUVAddr window = front3d.regs.const_buffer.Address() + 0x640;
    constexpr u64 window_bytes = 12;
    if (!memory_manager.IsFullyMappedRange(window, window_bytes)) {
        return false;
    }
    boost::container::small_vector<std::pair<DAddr, u64>, 2> target;
    for (const auto& [part, bytes] : memory_manager.GetSubmappedRange(window, window_bytes)) {
        const auto physical = memory_manager.GpuToCpuAddress(part);
        if (!physical) {
            return false;
        }
        target.emplace_back(*physical, bytes);
    }
    const auto& stages = front3d.state.shader_stages;
    for (const auto& handle : footprint.handles) {
        const auto& cbuf = stages[handle.stage].const_buffers[handle.bank];
        if (!cbuf.enabled || handle.offset > cbuf.size || handle.bytes > cbuf.size - handle.offset ||
            FrontAliases(cbuf.address + handle.offset, handle.bytes, target)) {
            return false;
        }
    }
    for (const auto& storage : footprint.storages) {
        const auto& cbuf = stages[storage.stage].const_buffers[storage.bank];
        if (!cbuf.enabled || storage.cbuf_offset > cbuf.size ||
            cbuf.size - storage.cbuf_offset < 16) {
            return false;
        }
        const GPUVAddr descriptor = cbuf.address + storage.cbuf_offset;
        if (!FrontStorageSafe(descriptor, native, target)) {
            return false;
        }
        if (storage.indirect_offset != ~0U) {
            const u64 start = Nx2Perf::enabled ? NowNs() : 0;
            Ledger& ledger = GetLedger();
            const u64 records = ledger.checked_records;
            const u64 index_hits = ledger.index_hits;
            const u64 index_fallbacks = ledger.index_fallbacks;
            const u64 overlay_records = ledger.overlay_records;
            const u64 fallback_records = ledger.fallback_records;
            const u64 wide_records = ledger.wide_records;
            // ReadFront64, its overlay counted.
            const bool overlay = FrontRead(PrepRead::Cbuf, descriptor, sizeof(u64), true);
            GPUVAddr table = memory_manager.Read<u64>(descriptor);
            if (overlay) {
                Overlay(descriptor, &table, sizeof(table));
                Nx2Perf::Add(Counter::FrontDescOverlays);
            }
            Nx2Perf::Add(Counter::FrontDescLedgerRecords, ledger.checked_records - records);
            Nx2Perf::Add(Counter::FrontDescIndexHits, ledger.index_hits - index_hits);
            Nx2Perf::Add(Counter::FrontDescIndexFallbacks,
                         ledger.index_fallbacks - index_fallbacks);
            Nx2Perf::Add(Counter::FrontDescOverlayRecords,
                         ledger.overlay_records - overlay_records);
            Nx2Perf::Add(Counter::FrontDescFallbackRecords,
                         ledger.fallback_records - fallback_records);
            Nx2Perf::Add(Counter::FrontDescWideRecords, ledger.wide_records - wide_records);
            if (Nx2Perf::enabled) {
                Nx2Perf::Add(Counter::FrontDescCheckNs, NowNs() - start);
            }
            if (table != 0 &&
                !FrontStorageSafe(table + storage.indirect_offset, native, target, true)) {
                return false;
            }
        }
    }
    return true;
}

bool PrepChannel::CanUseNativeDrawIndirect(u32 draw_count) {
    const bool native = front3d.GetNativeMacroEngine().native_turing;
    const u64 key = NativeKey(front3d, native);
    auto& footprints = sent->native_footprints;
    if (const auto it = footprints.find(key);
        it != footprints.end() && FrontNativeAccepts(it->second, draw_count, native)) {
        Nx2Perf::Add(Counter::PrepNativeCanHits);
        static u32 oracle_tick{};
        if (GpuSplit::Get().Active() && (++oracle_tick & 4095) == 0) {
            // Worker, one of 4096: the back's own answer at the draw's place in the order.
            Nx2Perf::Add(Counter::PrepWorkerOracle);
            bool back_result{};
            BackCall([&] { back_result = real.CanUseNativeDrawIndirect(draw_count); }, true,
                     SiteNativeCan);
            if (!back_result) {
                Nx2Perf::Add(Counter::PrepWorkerUnder);
                LatchPrepFailure(fmt::format("native indirect preflight accepted on the front, "
                                             "the back rejects (draw count {}, programs {:#x})",
                                             draw_count, key));
                return false;
            }
        }
        if (VerifyOn()) [[unlikely]] {
            // The back's own answer for the same state (the front's is used either way).
            bool back_result{};
            BackCall([&] { back_result = real.CanUseNativeDrawIndirect(draw_count); }, true,
                     SiteNativeCan);
            if (!back_result) {
                Nx2Perf::Add(Counter::PrepNativeCanMismatch);
                LatchPrepFailure(fmt::format("verify native indirect preflight mismatch (draw "
                                             "count {}, programs {:#x})",
                                             draw_count, key));
                static u32 logged{};
                if (logged++ < 16) {
                    LOG_ERROR(HW_GPU,
                              "Draw prep verify: native indirect preflight accepted on the front, "
                              "the back rejects (draw count {}, programs {:#x})",
                              draw_count, key);
                }
            }
        }
        return true;
    }
    // Misses and rejections: the back's answer, and what it checked for the next ones.
    bool result{};
    VideoCore::NativeIndirectProof proof;
    BackCall([&] { result = real.CanUseNativeDrawIndirectProven(draw_count, proof); }, true,
             SiteNativeCan);
    if (result) {
        auto& bindings = sent->native_bindings;
        if (bindings.size() >= 16384) {
            bindings.clear();
        }
        for (const auto& binding : proof.bindings) {
            bindings.insert_or_assign(BindingKey(memory_manager, native, binding.table_pointer,
                                                 binding.word0, binding.word1),
                                      std::pair{binding.gpu_addr, binding.size});
        }
        if (footprints.size() >= 4096) {
            footprints.clear();
        }
        proof.bindings.clear();
        footprints.insert_or_assign(key, std::move(proof));
    }
    return result;
}

std::shared_ptr<VideoCore::NativeIndirectBuffer> PrepChannel::CaptureNative(
    GPUVAddr source, u32 byte_size, bool dimensions, std::optional<std::array<u32, 2>> array) {
    // Where the back's capture makes no snapshot (the caller then rejects the draw, and the
    // parameters take the CPU read). The capture copies one device range from the first page's
    // address: the range must be mapped to device pages contiguous with it.
    if (byte_size == 0 || byte_size > 1_MiB || byte_size % sizeof(u32) != 0) {
        return {};
    }
    if (!memory_manager.IsContinuousRange(source, byte_size)) {
        if (memory_manager.IsFullyMappedRange(source, byte_size)) {
            Nx2Perf::Add(Counter::NativeCaptureDiscontig);
        }
        return {};
    }
    Nx2Perf::Add(Counter::PrepNativeTokens);
    auto token = std::make_shared<NativeToken>();
    token->id = ++sent->native_tokens;
    token->front_thread = std::this_thread::get_id();
    auto* const held = new std::shared_ptr<NativeToken>(token);
    token->end_position = Emit(
        Kind::Other,
        [this, held, source, byte_size, dimensions, array](std::span<const u8>) {
            const std::unique_ptr<std::shared_ptr<NativeToken>> owned{held};
            NativeToken& filled = **owned;
            filled.inner = array        ? real.CaptureNativeArrayDraw(source, (*array)[0], (*array)[1])
                           : dimensions ? real.CaptureNativeIndirectDimensions(source)
                                        : real.CaptureNativeIndirectParameters(source, byte_size);
            if (!filled.inner || !real.GetNativeIndirectHostView(filled.inner, filled.view)) {
                filled.view = {};
            }
            if (!filled.inner) {
                Nx2Perf::Add(Counter::PrepNativeTokenNull);
            }
            filled.filled.store(true, std::memory_order_release);
        },
        {}, nullptr);
    return token;
}

bool PrepChannel::ReadNative(const std::shared_ptr<VideoCore::NativeIndirectBuffer>& snapshot,
                             std::span<u32> output, bool wait, bool dimensions) {
    NativeToken* const token = AsToken(snapshot);
    if (token == nullptr) {
        return false;
    }
    if (!token->filled.load(std::memory_order_acquire)) {
        if (!wait) {
            return false; // polling never waits (as the back's)
        }
        Nx2Perf::Add(Counter::PrepNativeTokenDrains);
        GpuSplit::Get().DrainTo(token->end_position, static_cast<u32>(Counter::PrepDrainBackcall));
    }
    if (!token->inner) {
        return false;
    }
    // The host GPU finished the capture's copy: its words are in host memory (as the back reads
    // them), final.
    const auto& view = token->view;
    if (view.data != nullptr && output.size_bytes() <= view.bytes &&
        view.is_free(view.context, view.tick)) {
        Nx2Perf::Add(Counter::PrepNativeFrontReads);
        std::memcpy(output.data(), view.data, output.size_bytes());
        return true;
    }
    if (!wait) {
        return false;
    }
    // Not done (or not submitted): the back waits for it (or submits it), ahead of the queue.
    bool result{};
    UrgentCall(
        [&] {
            if (dimensions) {
                result = real.ReadNativeIndirectDimensions(
                    token->inner, std::span<u32, 3>{output.data(), 3});
            } else {
                result = real.ReadNativeIndirectParameters(token->inner, output);
            }
        },
        true, SiteNativeRead);
    return result;
}

std::shared_ptr<VideoCore::NativeIndirectBuffer> PrepChannel::CaptureNativeIndirectParameters(
    GPUVAddr source, u32 byte_size) {
    return CaptureNative(source, byte_size, false);
}

std::shared_ptr<VideoCore::NativeIndirectBuffer> PrepChannel::CaptureNativeArrayDraw(
    GPUVAddr source, u32 instances, u32 base_instance) {
    return CaptureNative(source, 2 * sizeof(u32), false, std::array{instances, base_instance});
}

bool PrepChannel::ReadNativeIndirectParameters(
    const std::shared_ptr<VideoCore::NativeIndirectBuffer>& snapshot, std::span<u32> output) {
    return ReadNative(snapshot, output, true, false);
}

bool PrepChannel::TryReadNativeIndirectParameters(
    const std::shared_ptr<VideoCore::NativeIndirectBuffer>& snapshot, std::span<u32> output) {
    return ReadNative(snapshot, output, false, false);
}

std::shared_ptr<VideoCore::NativeIndirectBuffer> PrepChannel::CaptureNativeIndirectDimensions(
    GPUVAddr source) {
    return CaptureNative(source, 12, true);
}

bool PrepChannel::ReadNativeIndirectDimensions(
    const std::shared_ptr<VideoCore::NativeIndirectBuffer>& snapshot, std::span<u32, 3> output) {
    return ReadNative(snapshot, output, true, true);
}

bool PrepChannel::IsNullNativeToken(
    const std::shared_ptr<VideoCore::NativeIndirectBuffer>& snapshot) {
    const NativeToken* const token = AsToken(snapshot);
    return token != nullptr && token->filled.load(std::memory_order_acquire) && !token->inner;
}

bool PrepChannel::CopyNativeIndirectDimensions(
    const std::shared_ptr<VideoCore::NativeIndirectBuffer>& snapshot, GPUVAddr destination,
    bool* direct_guest) {
    NativeToken* const token = AsToken(snapshot);
    if (token == nullptr) {
        return false;
    }
    // Queued after the capture: the back has the real snapshot when it runs.
    if (!GpuSplit::Get().Active()) {
        // A GPU write of the 12 bytes (the buffer cache marks them GPU-modified), newer than the
        // QMD's inline store under them: a ledger writer, as the worker's packet is, or a read
        // of the QMD would take the store's bytes for the dimensions.
        Footprint footprint;
        footprint.Add(destination, destination + 3 * sizeof(u32));
        next_origin = static_cast<u8>(Origin::Native);
        const Nx2Inline::Source source = Nx2Inline::source; // the front's, for the back's counters
        bool result{};
        BackCall(
            [&] {
                Nx2Inline::SourceScope inline_source{source};
                result = real.CopyNativeIndirectDimensions(token->inner, destination, direct_guest);
            },
            true, SiteNativeCapture, &footprint);
        return result;
    }
    // Worker: a packet, a writer of the 12 bytes (readers drain to it), not waited for. The
    // front answers what the back's copy checks first; the back falls back as the caller would
    // (KeplerCompute::CopyNativeDimensions: the dimensions read, written inline).
    constexpr u64 bytes = 3 * sizeof(u32);
    // The GPU copy writes one device range from the first page's address: a destination over
    // a page boundary to a non-adjacent page takes the caller's inline write.
    if ((token->filled.load(std::memory_order_acquire) && !token->inner) ||
        !memory_manager.IsContinuousRange(destination, bytes)) {
        return false;
    }
    Nx2Perf::Add(Counter::PrepNativeCopies);
    Footprint footprint;
    footprint.Add(destination, destination + bytes);
    footprint.native_dims = true;
    auto* const held = new std::shared_ptr<NativeToken>(
        std::static_pointer_cast<NativeToken>(snapshot));
    // Its outcome, for a dispatch that takes the grid words natively (FrontRead, DispatchCompute).
    ResetDims();
    auto copy = std::make_shared<DimsCopy>();
    if (Nx2Perf::FrontTrimCheck()) [[unlikely]] {
        copy->snapshot = snapshot;
    }
    auto* const kept = new std::shared_ptr<DimsCopy>(copy);
    // The front's attribution (Nx2Inline::source: Qmd for a QMD's grid words) for the back's
    // dimensions copy counters.
    const Nx2Inline::Source source = Nx2Inline::source;
    next_origin = static_cast<u8>(Origin::Native);
    Emit(Kind::Other,
         [this, held, kept, destination, source](std::span<const u8>) {
             const std::unique_ptr<std::shared_ptr<NativeToken>> owned{held};
             Nx2Inline::SourceScope inline_source{source};
             const std::unique_ptr<std::shared_ptr<DimsCopy>> outcome{kept};
             const auto set = [&](u8 made) {
                 (*outcome)->outcome.store(made, std::memory_order_release);
             };
             const auto& inner = (*owned)->inner;
             // EDEN_NX2_FAULT_DIMS_COPY: the GPU copy (and with `fail` its fallback) made to fail.
             const DimsCopyFault fault = InjectDimsCopyFault();
             if (Nx2Perf::FrontTrimCheck()) [[unlikely]] {
                 // EDEN_NX2_FRONT_TRIMS_CHECK: the words poisoned first (in order with the GPU
                 // work around them, as the inline fallback writes), so a copy that did not
                 // write them can't pass the check with the last launch's equal grid. The
                 // poison is an empty grid if a dispatch ever takes it: y and z masked to 16
                 // bits are 0 (the QMD read's and native_dispatch.comp's masks).
                 static constexpr std::array<u32, 3> poison{0xdead'0000, 0xdead'0000,
                                                            0xdead'0000};
                 real.AccelerateInlineToMemory(
                     destination, bytes, {reinterpret_cast<const u8*>(poison.data()), bytes});
             }
             bool direct = false;
             if (fault == DimsCopyFault::None &&
                 real.CopyNativeIndirectDimensions(inner, destination, &direct)) {
                 (*outcome)->direct_guest = direct;
                 set(DimsCopy::Gpu);
                 return;
             }
             std::array<u32, 3> dimensions{};
             if (fault != DimsCopyFault::Fail && inner &&
                 real.ReadNativeIndirectDimensions(inner, dimensions)) {
                 // As KeplerCompute::CopyNativeDimensions' own fallback counts it.
                 Nx2Inline::SourceScope fallback_source{Nx2Inline::Source::DimsFallback};
                 real.AccelerateInlineToMemory(
                     destination, bytes,
                     {reinterpret_cast<const u8*>(dimensions.data()), bytes});
                 (*outcome)->dimensions = dimensions;
                 set(DimsCopy::Inline);
                 return;
             }
             // Neither wrote the words: a zero grid there, in the same order, so the stale (or
             // poisoned) words are never dispatched, also by a dispatch that does not take this
             // outcome (a QMD read again after a drained read retired the copy).
             static constexpr std::array<u32, 3> empty_grid{};
             real.AccelerateInlineToMemory(
                 destination, bytes, {reinterpret_cast<const u8*>(empty_grid.data()), bytes});
             if (fault == DimsCopyFault::Fail) {
                 // Injected only when the fault disabled the fallback too: with `inline`, a
                 // fallback that fails on its own latches.
                 (*outcome)->injected = true;
             }
             set(DimsCopy::Failed);
             Nx2Perf::Add(Counter::PrepNativeCopyFailed);
             static std::atomic<u32> logged{};
             if (logged.fetch_add(1, std::memory_order_relaxed) < 8) {
                 LOG_ERROR(HW_GPU, "Draw prep back: native dimensions copy to {:#x} failed",
                           destination);
             }
         },
         {}, &footprint);
    // Found by the packet's sequence number (CheckResult::dims_seq; a miss drains).
    dims_copies[packet_seq % dims_copies.size()] = {packet_seq, std::move(copy)};
    return true;
}

void PrepChannel::ResetCounter(VideoCommon::QueryType type) {
    Emit(Kind::Other, [this, type](std::span<const u8>) { real.ResetCounter(type); }, {}, nullptr);
}

void PrepChannel::Query(GPUVAddr gpu_addr, VideoCommon::QueryType type,
                        VideoCommon::QueryPropertiesFlags flags, u32 payload, u32 subreport) {
    // A report with a timestamp writes 16 bytes, the others their 32-bit value.
    const u64 bytes = True(flags & VideoCommon::QueryPropertiesFlags::HasTimeout) ? 16 : 4;
    Footprint footprint;
    footprint.Add(gpu_addr, gpu_addr + bytes);
    // WaitQueryWrites: an MME DMA read only waits where a query wrote.
    NoteQueryPages(memory_manager, gpu_addr, bytes);
    if (type == VideoCommon::QueryType::Payload) {
        // A semaphore release: its value is known, an acquire of it needs no drain.
        footprint.release.emplace(gpu_addr, payload);
    }
    next_origin = static_cast<u8>(type == VideoCommon::QueryType::Payload ? Origin::Payload
                                                                         : Origin::Query);
    Emit(Kind::Other,
         [this, gpu_addr, type, flags, payload, subreport](std::span<const u8>) {
             real.Query(gpu_addr, type, flags, payload, subreport);
         },
         {}, &footprint);
}

void PrepChannel::BindGraphicsUniformBuffer(size_t stage, u32 index, GPUVAddr gpu_addr,
                                            u32 size) {
    // State the next packet carries: the bind tuple the front's ProcessCBBind stored (its
    // address and size are the call's).
    sent->bind_dirty[stage] |= 1U << index;
    sent->binds_dirty = true;
    if (UboTagsOn()) {
        sent->ubo.Bind(stage, index, memory_manager, true, gpu_addr, size);
    }
}

void PrepChannel::DisableGraphicsUniformBuffer(size_t stage, u32 index) {
    sent->bind_dirty[stage] |= 1U << index;
    sent->binds_dirty = true;
    if (UboTagsOn()) {
        sent->ubo.Bind(stage, index, memory_manager, false, 0, 0);
    }
}

std::optional<u32> PrepChannel::SignalFence(std::function<void()>&& func) {
    Footprint footprint;
    u64 ticket = 0;
    if (fence_footprint) {
        footprint.Add(fence_footprint->first, fence_footprint->first + fence_footprint->second);
        fence_footprint.reset();
        next_origin = static_cast<u8>(Origin::Fence);
        // The callback writes the footprint: front reads over it wait for it (WaitCompletion).
        ticket = ++last_ticket;
        next_ticket = ticket;
    }
    auto* const heap = new std::function<void()>(std::move(func));
    Emit(Kind::Other,
         [this, heap, ticket](std::span<const u8>) {
             const std::unique_ptr<std::function<void()>> owned{heap};
             if (ticket == 0) {
                 real.SignalFence(std::move(*owned));
                 return;
             }
             // A dropped packet (an exception) completes its ticket: reads stop waiting for it.
             bool handed = false;
             SCOPE_EXIT {
                 if (!handed) {
                     CompleteTicket(ticket);
                 }
             };
             real.SignalFence([callback = std::move(*owned), ticket] {
                 SCOPE_EXIT {
                     CompleteTicket(ticket);
                 };
                 callback();
             });
             handed = true;
         },
         {}, &footprint);
    return std::nullopt;
}

std::optional<u32> PrepChannel::SyncOperation(std::function<void()>&& func) {
    auto* const heap = new std::function<void()>(std::move(func));
    Emit(Kind::Other,
         [this, heap](std::span<const u8>) {
             const std::unique_ptr<std::function<void()>> owned{heap};
             real.SyncOperation(std::move(*owned));
         },
         {}, nullptr);
    return std::nullopt;
}

void PrepChannel::SignalSyncPoint(u32 value) {
    Emit(Kind::Other, [this, value](std::span<const u8>) { real.SignalSyncPoint(value); }, {},
         nullptr);
}

void PrepChannel::SignalReference() {
    Emit(Kind::Other, [this](std::span<const u8>) { real.SignalReference(); }, {}, nullptr);
}

void PrepChannel::ReleaseFences(bool force) {
    // The caller reads what the fences write next (semaphore acquires). Worker: the fences of
    // the packets run so far; a queued release over the read was drained to or is forwarded.
    UrgentCall([&] { real.ReleaseFences(force); }, false, SiteReleaseFences);
}

bool PrepChannel::QueryPagesSent(Tegra::MemoryManager& memory, GPUVAddr addr, u64 size) const {
    // Worker: the caller drained to the queued queries over the read (FrontRead); none was ever
    // sent for its pages: no report write to wait for.
    if (!GpuSplit::Get().Active()) {
        return true;
    }
    Segments segments;
    ToDevice(memory, addr, size, segments);
    for (const Segment& segment : segments) {
        for (u64 page = segment.begin >> 12; page <= (segment.end - 1) >> 12; ++page) {
            if (front_query_pages.contains(page)) {
                return true;
            }
        }
    }
    return false;
}

void PrepChannel::ReleaseFencesAsync() {
    // An acquire that checks its word again later (it parks, or goes on): the fences are
    // released on the back in order, with one more after the queued work, not waited for.
    Nx2Perf::Add(Counter::PrepFencesAsync);
    Emit(Kind::Other,
         [this](std::span<const u8>) {
             real.ReleaseFences(false);
             real.SignalFence([] {});
         },
         {}, nullptr);
}

VideoCore::QueryReadWait PrepChannel::WaitQueryWrites(Tegra::MemoryManager& memory, GPUVAddr addr,
                                                      u64 size) {
    VideoCore::QueryReadWait result{};
    if (QueryPagesSent(memory, addr, size)) {
        UrgentCall([&] { result = real.WaitQueryWrites(memory, addr, size); }, false,
                   SiteQueryWait);
    }
    return result;
}

VideoCore::QueryReadWait PrepChannel::WaitQueryWritesFenced(Tegra::MemoryManager& memory,
                                                            GPUVAddr addr, u64 size) {
    // As Maxwell3D::WaitQueryWritesFenced, all on the back: a fence the front sent as a packet
    // would only run after the second wait (which then took the value before the report, OoT's
    // sun glare flashed). The report packets over the read were drained to (FrontRead).
    VideoCore::QueryReadWait result{};
    if (!QueryPagesSent(memory, addr, size)) {
        return result;
    }
    UrgentCall(
        [&] {
            result = real.WaitQueryWrites(memory, addr, size);
            if (result.unfenced) {
                Nx2Perf::Add(Counter::PrepQueryFenceMade);
                real.SignalFence([] {});
                result = real.WaitQueryWrites(memory, addr, size);
                result.unfenced = true;
            }
        },
        false, SiteQueryWait);
    return result;
}

void PrepChannel::FlushAll() {
    BackCall([&] { real.FlushAll(); }, false, SiteFlush);
}

void PrepChannel::FlushRegion(DAddr addr, u64 size, VideoCommon::CacheType which) {
    if (!GpuSplit::Get().Active()) {
        BackCall([&] { real.FlushRegion(addr, size, which); }, false, SiteFlush);
        return;
    }
    // Worker: the readers drained to the queued writers over what they read (FrontRead); the
    // texture cache's writes are not predicted, so those flushes keep their place in the order.
    if (which != VideoCommon::CacheType::BufferCache) {
        LogOrderedFlush("FlushRegion", addr, size, which);
        BackCall([&] { real.FlushRegion(addr, size, which); }, false, SiteFlush);
    } else if (BufferQueryNeeded(addr, size, which)) {
        UrgentFlush(addr, size);
    }
}

void PrepChannel::UrgentFlush(DAddr addr, u64 size) {
    constexpr auto which = VideoCommon::CacheType::BufferCache;
    // The first ones, then one of 256 (64 more).
    static u64 flushes{};
    const u64 index = flushes++;
    if (index >= 32 && ((index & 255) != 0 || index >= 32 + 256 * 64)) {
        UrgentCall([&] { real.FlushRegion(addr, size, which); }, false, SiteUrgentFlush);
        return;
    }
    u32 trace = 0;
    const std::optional<bool> front = FrontDirty(addr, size, &trace);
    // The back's readback counters around the call (only the back reads back meanwhile; its
    // readback site is Other: the front's scope is the front's thread's).
    const auto counter = [](Counter which_counter) {
        return Nx2Perf::counters.values[static_cast<size_t>(which_counter)].load(
            std::memory_order_relaxed);
    };
    std::array<u64, 5> rb_before{};
    std::array<u64, 5> rb_after{};
    const auto read_rb = [&](std::array<u64, 5>& out) {
        out = {counter(Counter::RbOtherFree), counter(Counter::RbOtherWait),
               counter(Counter::RbOtherFlush), counter(Counter::RbWaitUs),
               counter(Counter::RbFlushUs)};
    };
    u64 reached = 0;
    u64 finished = 0;
    const u64 posted = NowNs();
    UrgentCall(
        [&] {
            reached = NowNs();
            read_rb(rb_before);
            real.FlushRegion(addr, size, which);
            read_rb(rb_after);
            finished = NowNs();
        },
        false, SiteUrgentFlush);
    const u64 returned = NowNs();
    std::array<u64, 5> rb{};
    for (size_t i = 0; i < rb.size(); ++i) {
        // The frame's counters may have been read out and cleared in between.
        rb[i] = rb_after[i] >= rb_before[i] ? rb_after[i] - rb_before[i] : rb_after[i];
    }
    std::string frames;
    if (index < 8) {
        // Return addresses as atos takes them (-o the binary -l 0x100000000).
        static const std::uintptr_t image_base = [] {
            Dl_info info{};
            return dladdr(reinterpret_cast<const void*>(&NowNs), &info) != 0
                       ? reinterpret_cast<std::uintptr_t>(info.dli_fbase)
                       : std::uintptr_t{};
        }();
        std::array<void*, 12> stack{};
        const int count = backtrace(stack.data(), static_cast<int>(stack.size()));
        for (int i = 1; i < count; ++i) {
            fmt::format_to(std::back_inserter(frames), "{}{:#x}", i == 1 ? "" : ",",
                           reinterpret_cast<std::uintptr_t>(stack[i]) - image_base +
                               0x100000000ULL);
        }
    }
    const auto& state = channel.payload->dma_pusher.dma_state;
    LOG_INFO(HW_GPU,
             "Draw prep urgent flush #{}: {:#x}+{:#x} caller {} method {:#x} sc {} front {} "
             "(buffer_dirty {} lock_miss {} direct {} pending {} unsure {}) reach_us {} "
             "flush_us {} return_us {} rb free {} wait {} flush {} wait_us {} flush_us {} "
             "stack {}",
             index, addr, size, caller_names[static_cast<size_t>(t_prep_caller)], state.method,
             state.subchannel, front ? (*front ? "dirty" : "clean") : "unsure",
             (trace & TraceBufferDirty) != 0, (trace & TraceLockMiss) != 0,
             (trace & TraceDirect) != 0, (trace & TraceDirectPending) != 0,
             (trace & TraceDirectUnsure) != 0, (reached - posted) / 1000,
             (finished - reached) / 1000, (returned - finished) / 1000,
             rb[0], rb[1], rb[2], rb[3], rb[4], frames.empty() ? "-" : frames);
}

bool PrepChannel::MustFlushRegion(DAddr addr, u64 size, VideoCommon::CacheType which) {
    // As RasterizerVulkan::MustFlushRegion: the buffer cache, the texture cache only at high GPU
    // accuracy, no other cache. A query without the texture cache then is a buffer query.
    const bool buffer = True(which & VideoCommon::CacheType::BufferCache);
    const bool texture =
        True(which & VideoCommon::CacheType::TextureCache) && Settings::IsGPULevelHigh();
    if (!buffer && !texture) {
        return false;
    }
    if (GpuSplit::Get().Active() && !texture) {
        if (which != VideoCommon::CacheType::BufferCache) {
            Nx2Perf::Add(Counter::PrepMfAllAsBuffer);
        }
        return WorkerMustFlush(addr, size);
    }
    if (texture) {
        LogOrderedFlush("MustFlushRegion", addr, size, which);
    }
    bool result{};
    BackCall([&] { result = real.MustFlushRegion(addr, size, which); }, false, SiteFlush);
    if (VerifyOn() && !texture) [[unlikely]] {
        // The worker's front answers against the back's: clean where the back finds data to
        // flush is a bug (0 expected); the cheap test's dirty costs a call, the precise one's
        // takes a native path or a flush the data didn't need.
        const bool clean = FrontClean(addr, size);
        const std::optional<bool> precise =
            clean ? std::optional<bool>{false} : FrontDirty(addr, size, nullptr);
        if (precise == false && result) {
            Nx2Perf::Add(Counter::PrepFrontDirtyUnder);
            LatchPrepFailure(fmt::format("verify front flush answer clean, the back must flush "
                                         "{:#x}+{:#x}",
                                         addr, size));
            static u32 logged{};
            if (logged++ < 16) {
                LOG_ERROR(HW_GPU,
                          "Draw prep verify: front flush answer clean ({}), the back must flush "
                          "{:#x}+{:#x}",
                          clean ? "cheap" : "precise", addr, size);
            }
        }
        if (!clean && !result) {
            Nx2Perf::Add(Counter::PrepFrontDirtyOver);
        }
        if (precise == true && !result) {
            Nx2Perf::Add(Counter::PrepFrontPreciseOver);
        }
    }
    return result;
}

VideoCore::RasterizerDownloadArea PrepChannel::GetFlushArea(DAddr addr, u64 size) {
    VideoCore::RasterizerDownloadArea result{};
    LogOrderedFlush("GetFlushArea", addr, size, VideoCommon::CacheType::All);
    BackCall([&] { result = real.GetFlushArea(addr, size); }, false, SiteFlush);
    return result;
}

u32 PrepChannel::GuestProfCacheOwner(DAddr addr, u64 size) {
    u32 result{};
    BackCall([&] { result = real.GuestProfCacheOwner(addr, size); }, false, SiteOwner);
    return result;
}

void PrepChannel::InvalidateRegion(DAddr addr, u64 size, VideoCommon::CacheType which) {
    const bool block = Coh::QueueBlockPacket(addr, size, static_cast<u32>(which));
    Emit(Kind::Other,
         [this, addr, size, which, block](std::span<const u8>) {
             Coh::ApplyingBlockPacket(block);
             SCOPE_EXIT { Coh::AppliedBlockPacket(block); };
             real.InvalidateRegion(addr, size, which);
         },
         {}, nullptr);
}

void PrepChannel::InnerInvalidation(std::span<const std::pair<DAddr, std::size_t>> sequences) {
    BackCall([&] { real.InnerInvalidation(sequences); }, false, SiteInvalidate);
}

void PrepChannel::OnCacheInvalidation(PAddr addr, u64 size) {
    Emit(Kind::Other,
         [this, addr, size](std::span<const u8>) { real.OnCacheInvalidation(addr, size); }, {},
         nullptr);
}

void PrepChannel::OnCachedWrite(DAddr addr, u64 size) {
    Emit(Kind::Other, [this, addr, size](std::span<const u8>) { real.OnCachedWrite(addr, size); },
         {}, nullptr);
}

std::optional<u32> PrepChannel::PendingSemaphoreRelease(DAddr addr) {
    // The releases run so far (a queued one over the word was forwarded or drained to by the
    // caller's read). Worker: the query cache's pending releases are read under their own lock
    // (any thread), the same answer an urgent call gets, without the round trip each acquire
    // poll made.
    if (GpuSplit::Get().Active()) {
        Nx2Perf::Add(Counter::PrepSemReleaseFront);
        return real.PendingSemaphoreRelease(addr);
    }
    std::optional<u32> result;
    UrgentCall([&] { result = real.PendingSemaphoreRelease(addr); }, false, SiteSemRelease);
    return result;
}

bool PrepChannel::TryCacheInvalidation(DAddr addr, u64 size) {
    bool result{};
    BackCall([&] { result = real.TryCacheInvalidation(addr, size); }, false, SiteInvalidate);
    return result;
}

bool PrepChannel::TryReadInvalidation(DAddr addr, u64 size, const std::function<bool()>& fresh) {
    bool result{};
    BackCall([&] { result = real.TryReadInvalidation(addr, size, fresh); }, false,
             SiteInvalidate);
    return result;
}

bool PrepChannel::OnCPUWrite(PAddr addr, u64 size) {
    bool result{};
    BackCall([&] { result = real.OnCPUWrite(addr, size); }, false, SiteInvalidate);
    return result;
}

bool PrepChannel::TryTransferGpuOwnership(DAddr addr, u64 size,
                                          const std::function<bool(u64&)>& cpu_chunks,
                                          u8* predicted, bool cpu_read) {
    bool result{};
    BackCall([&] {
        result = real.TryTransferGpuOwnership(addr, size, cpu_chunks, predicted, cpu_read);
    }, false, SiteInvalidate);
    return result;
}

std::string PrepChannel::DescribeGpuOwnership(DAddr addr, u64 size) {
    std::string result;
    BackCall([&] { result = real.DescribeGpuOwnership(addr, size); }, false, SiteOwner);
    return result;
}

void PrepChannel::ApplyDeferredCpuWrites() {
    Emit(Kind::Other, [this](std::span<const u8>) { real.ApplyDeferredCpuWrites(); }, {}, nullptr);
}

void PrepChannel::AcknowledgeDirectLeases() {
    Emit(Kind::Other, [this](std::span<const u8>) { real.AcknowledgeDirectLeases(); }, {}, nullptr);
}

void PrepChannel::InvalidateGPUCache() {
    Emit(Kind::Other, [this](std::span<const u8>) { real.InvalidateGPUCache(); }, {}, nullptr);
}

void PrepChannel::UnmapMemory(DAddr addr, u64 size) {
    Emit(Kind::Other, [this, addr, size](std::span<const u8>) { real.UnmapMemory(addr, size); }, {},
         nullptr);
}

void PrepChannel::ModifyGPUMemory(size_t as_id, GPUVAddr addr, u64 size) {
    Emit(Kind::Other,
         [this, as_id, addr, size](std::span<const u8>) {
             real.ModifyGPUMemory(as_id, addr, size);
         },
         {}, nullptr);
}

void PrepChannel::FlushAndInvalidateRegion(DAddr addr, u64 size, VideoCommon::CacheType which) {
    LogOrderedFlush("FlushAndInvalidateRegion", addr, size, which);
    BackCall([&] { real.FlushAndInvalidateRegion(addr, size, which); }, false, SiteFlush);
}

void PrepChannel::WaitForIdle() {
    Emit(Kind::Other, [this](std::span<const u8>) { real.WaitForIdle(); }, {}, nullptr);
}

void PrepChannel::FragmentBarrier() {
    Emit(Kind::Other, [this](std::span<const u8>) { real.FragmentBarrier(); }, {}, nullptr);
}

void PrepChannel::TiledCacheBarrier() {
    Emit(Kind::Other, [this](std::span<const u8>) { real.TiledCacheBarrier(); }, {}, nullptr);
}

void PrepChannel::FlushCommands() {
    Emit(Kind::Other, [this](std::span<const u8>) { real.FlushCommands(); }, {}, nullptr);
}

void PrepChannel::TickFrame() {
    Emit(Kind::Other, [this](std::span<const u8>) { real.TickFrame(); }, {}, nullptr);
}

bool PrepChannel::AccelerateConditionalRendering() {
    bool result{};
    BackCall([&] { result = real.AccelerateConditionalRendering(); }, false, SiteCondRender);
    return result;
}

bool PrepChannel::AccelerateSurfaceCopy(const Tegra::Engines::Fermi2D::Surface& src,
                                        const Tegra::Engines::Fermi2D::Surface& dst,
                                        const Tegra::Engines::Fermi2D::Config& copy_config) {
    bool result{};
    BackCall([&] { result = real.AccelerateSurfaceCopy(src, dst, copy_config); }, false,
             SiteSurfaceCopy);
    return result;
}

Tegra::Engines::AccelerateDMAInterface& PrepChannel::AccessAccelerateDMA() {
    // The front's DMA engine sends its copies (DmaLaunch): nothing should get here.
    Nx2Perf::Add(Counter::PrepUnorderedDma);
    static bool logged = false;
    if (!std::exchange(logged, true)) {
        LOG_ERROR(HW_GPU, "Draw prep: the front asked for the DMA accelerator (unordered)");
    }
    GpuSplit::Get().Drain();
    return real.AccessAccelerateDMA();
}

void PrepChannel::ServiceSubmitRequest() {
    Emit(Kind::Other, [this](std::span<const u8>) { real.ServiceSubmitRequest(); }, {}, nullptr);
}

void PrepChannel::LoadDiskResources(u64 title_id, std::stop_token stop_loading,
                                    const VideoCore::DiskResourceLoadCallback& callback) {
    real.LoadDiskResources(title_id, stop_loading, callback);
}

void PrepChannel::InitializeChannel(Tegra::Control::ChannelState& channel_state) {
    real.InitializeChannel(channel_state);
}

void PrepChannel::BindChannel(Tegra::Control::ChannelState& channel_state) {
    real.BindChannel(channel_state);
}

void PrepChannel::ReleaseChannel(s32 channel_id) {
    real.ReleaseChannel(channel_id);
}

void PrepChannel::RegisterTransformFeedback(GPUVAddr tfb_object_addr) {
    Emit(Kind::Other,
         [this, tfb_object_addr](std::span<const u8>) {
             real.RegisterTransformFeedback(tfb_object_addr);
         },
         {}, nullptr);
}

bool PrepChannel::HasDrawTransformFeedback() {
    bool result{};
    BackCall([&] { result = real.HasDrawTransformFeedback(); }, false, SiteTfb);
    return result;
}

} // namespace VideoCommon
