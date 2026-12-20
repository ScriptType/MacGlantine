// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <atomic>
#include <cstddef>
#include <mutex>

#include "common/common_types.h"

// EDEN_NX2_COH_HOLD (coherence plan stage 2C-c, point 3: the hold; nothing in the default run
// sets one before step 4).
//
// A hold keeps a device page write-protected while the GPU owns bytes on it that guest memory
// lacks: a guest store there traps and is served exactly (the hypervisor's precise store,
// published at its section's end) instead of landing unseen in an open write epoch.
//
// A logical hold borrows cached write protection when it exists. Only uncovered runs
// take a physical reference. The alias untrack edge honors either kind of hold.
//
// Certified: no vCPU can still store through a stale TLB entry. The +1 makes the covering
// cross-kick when another thread owes a revocation (Core::NoteTrackedAgain), so a hold set by a
// thread that owes none is certified when the +1 returns. A thread that owes one itself (an open
// KickDeferScope) may have protected the page in that very batch: its hold is pending, kept with
// the entry's nonce on that thread, and certified when that thread pays (its scope's end,
// CertifyOwed). An entry that ended meanwhile has no nonce to match: nothing is certified for a
// hold that was abandoned, released or unmapped, also when the page is held again.
//
// How a hold ends: settlement, supersession, retirement (an unmap), or an abandon. The two exits
// where the page cannot stay protected without looping the guest abandon it: a store the
// precise path cannot emulate, and the forced unprotect of a page that kept faulting. The
// deferred fault unprotection (cache locks busy) never unprotects a held page.
//
// A hold prevents writes, not reads. After a refused transfer the ordered read can drop the
// read block alone, unless a newer cache acquisition rearmed it while the read was in flight.
namespace VideoCommon::CohHold {

/// EDEN_NX2_COH_HOLD=trace (diagnostic, functional runs; with EDEN_NX2_COH_DIR, the census and
/// the fabric on; not together with EDEN_NX2_COH_DIR_TRACE): at every present the holds of
/// the interval before are released and the pages the directory names (under an unsettled
/// GPU-owned entry with a write epoch open) are held, so set, certify, release and both
/// abandon exits run on real pages.
enum class Mode : u8 { Off, Trace, Live };
[[nodiscard]] Mode GetMode() noexcept;

/// Why a hold ended (or which exit was taken)
enum class End : u8 {
    Settled,         ///< the GPU's bytes reached guest memory
    Superseded,      ///< newer content took the bytes
    Retired,         ///< the mapping went
    Interval,        ///< EDEN_NX2_COH_HOLD=trace: the present's interval ended
    AbandonFallback, ///< a store the precise path could not emulate
    AbandonForced,   ///< the forced unprotect of a page that kept faulting
    Count,
};

/// What the holds need from the device memory manager and the hypervisor (set once by the
/// first core's ArmHypervisor; nothing is held without them)
struct Ops {
    /// UpdatePagesCachedCount over the 4 KiB device page
    void (*count)(void* context, u64 device_page, s32 delta) = nullptr;
    /// The guest virtual page backing the device page (0: unmapped)
    u64 (*guest_page)(void* context, u64 device_page) = nullptr;
    /// Whether this thread owes a revocation now (an open KickDeferScope with a debt)
    bool (*owes)(void* context) = nullptr;
    void* context = nullptr;
    std::mutex* alias_guard = nullptr;
    bool (*protected_page)(void*, u64 guest) = nullptr;
    void (*range)(void*, u64 begin, u64 end, s32 delta) = nullptr;
    void (*cover)(void*) = nullptr;
};
void SetOps(const Ops& ops) noexcept;

/// Held pages now (0: every call below returns at once)
inline std::atomic<u32> live{0};

/// Holds the device page (4 KiB aligned). False: held already, unmapped, or no ops.
bool Set(u64 device_page) noexcept;
void SetRange(u64 begin, u64 end) noexcept;
void Changed(u64 begin, u64 end) noexcept;
#ifdef NX2_COH_DIAG
// A bind's acceptance and its eventual application are distinct. A shared
// operation stamp is not a delivery identity. Never used for authorization.
struct BindEvent { u64 op{}, accepted{}; };
struct BindScope {
    explicit BindScope(u64 op) noexcept;
    explicit BindScope(BindEvent event) noexcept;
    ~BindScope();
    BindEvent current, previous;
};
struct PulseScope {
    PulseScope(u64 begin, u64 end) noexcept;
    ~PulseScope();
    u64 begin, end;
    bool visited{};
    PulseScope* previous{};
};
#endif
void ReleaseUnused(u64 begin, u64 end) noexcept;
void Dump() noexcept;
bool Certified(u64 device_page) noexcept;
/// Ends the page's hold, if it has one.
bool Release(u64 device_page, End reason) noexcept;
/// DeviceMemoryManager::Unmap, before its invalidation (Coh::BeginRetire): the holds of the
/// range go while their pages are still mapped.
[[gnu::noinline]] void RetireRange(u64 device_addr, u64 size) noexcept;
[[gnu::noinline]] void EndRetire(u64 device_addr, u64 size) noexcept;
/// Permission is per guest page even when several device aliases have independent counters.
[[nodiscard]] bool HeldGuest(u64 guest_page) noexcept;
#ifndef NX2_COH_LEGACY_HOLD_WORDS
/// Only for adjacent, already-cached +1 joins under the alias guard. A false
/// result requires the ordinary per-page lookup; never grants permission.
[[nodiscard]] bool NoHeldGuests(u64 first_page, u64 pages) noexcept;
#endif
/// Same physical page is not enough: the permission belongs to this process and VA.
template <class Pages, class Owner, class Backing, class Cached>
bool CachedAlias(const Pages& aliases, size_t page, Owner owner, u64 guest, Backing backing,
                 Cached cached) {
    for (const auto other : aliases) {
        if (other == page) continue;
        const auto [process, address] = backing(other);
        if (process == owner && address == guest && cached(other)) return true;
    }
    return false;
}
/// Both fault paths can race a new hold after exiting. Recheck under the
/// same guard that makes a borrow's no-write sample and publication atomic.
template <class Covered, class Clear>
bool ClearIfUnused(std::mutex& guard, Covered covered, Clear clear) {
    std::scoped_lock lock{guard};
    if (covered()) return false;
    clear();
    return true;
}
/// A held read must complete the ordered slow read, never the forced store escape.
[[nodiscard]] u32 ForceRepeats(u32 repeats, u64 guest_page, bool write) noexcept;
/// The deferring thread's scope end, after its invalidation (Hv::Vm's g_kick_owed, where
/// Coh::CloseDeferred runs): its pending holds are certified.
[[gnu::noinline]] void CertifyOwed() noexcept;

// The hypervisor's fault handler, by guest virtual page. Each is one out-of-line call in an
// existing block there.
/// A precise store was served on the page (counted when the page is held).
[[gnu::noinline]] void NoteStoreGuest(u64 guest_page) noexcept;
/// One of the two mandatory exits is taken (counted); a hold on the page is abandoned.
[[gnu::noinline]] void ExitGuest(u64 guest_page, End reason) noexcept;
/// The deferred fault unprotection asks: true when the page is held (it stays protected; the
/// store comes again and takes the precise path).
[[gnu::noinline]] bool RefusesUnprotect(u64 guest_page) noexcept;

/// RasterizerVulkan::TickFrame (EDEN_NX2_COH_HOLD=trace; nothing otherwise).
[[gnu::noinline]] void Present() noexcept;

/// Once at boot: the certification rules against counting fakes (no real page or vCPU is
/// touched): the crossed-kick sequence, a pending certificate against an abandon, a re-hold
/// and an unmap.
void SelfTest() noexcept;
/// Directory boot test: force the real exit on a synthetic, mixed-owner page.
bool TestForced(u64 page) noexcept;
bool TestRefused(u64 page) noexcept;
/// Boot probe: exercise a refused transfer under a real certified hold on scratch backing.
bool TestHeldRead(const Ops& ops, bool (*read)(void*), u64 page) noexcept;

} // namespace VideoCommon::CohHold
