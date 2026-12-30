// SPDX-FileCopyrightText: Copyright 2026 MacGlantine Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <mutex>
#include <unordered_map>
#include <utility>
#include <vector>

#include <boost/container/small_vector.hpp>

#include "common/common_types.h"
#include "common/nx2_direct_hook.h"

/// The gate (sealed rules: formal-v3/gate-rule.txt). A memory page is closed to guest stores at every guest
/// address that maps it while a cache watches it, a buffer mark lies on it, or a download owes it bytes.
/// Watched is not stored here: any device page of the memory page has a cached count (DeviceMemoryManager).
/// A buffer mark keeps such a count (the tracker rule). So one word per 4 KiB page of the DRAM backing holds
/// what nothing else knows: the debts, and the guest address that maps the page.
///
/// Every test of the state with the protection change it leads to is one step under the
/// DeviceMemoryManager's alias_guard (rule 2). When the last reason goes the page stays closed: the next
/// guest store finds no reason and opens it (rule 7, CachedFaultPage::Clear).
///
/// Not covered:
/// - DMA into guest memory on a page no cache counts (a target not contiguous in device addresses, or its first
///   address unmapped) lands as before the gate and can overwrite a guest store.
/// - A guest store into an image with a download under way does not make the image read it again
///   (coh_deferred_marks), and any later GPU write of the image makes the store's cut void, whatever bytes it
///   reached. The store's old bytes can then land over it, as before the gate (void_differ counts them).
/// - A device unmap of a part of an image that is marked as a whole, with a download of it under way: read again
///   before that download has landed, the image loses the GPU bytes of its other parts, for good (reread_underway
///   counts such reads). Letting its own download land first would cure it, for a wait on the recorder.
namespace Common::PageGate {

struct Word {
    // guest page (39-bit addresses): 27, process: 12, many: 1, marked: 1, owed: 10, settled: 1, shut: 1, stored: 11
    static constexpr u64 VPageBits = 27;
    static constexpr u64 ProcessBits = 12;
    static constexpr u64 AddressMask = (u64{1} << (VPageBits + ProcessBits)) - 1;
    static constexpr u64 Many = u64{1} << 39; ///< The page's guest addresses are in a list (g_lists): several, or one the word can't hold
    static constexpr u64 OwedShift = 41;
    static constexpr u64 OwedOne = u64{1} << OwedShift;
    static constexpr u64 OwedMask = u64{0x3ff} << OwedShift;
    /// Counts up each time an address is put into the word, also the one that stands there: a RemoveAddress that began
    /// before must not find the word as it was (formal-v3/f7-gone). It only has to differ, so it wraps.
    static constexpr u64 StoredOne = u64{1} << 53;
    /// Somebody reads the page round the protection of its guest addresses (Common::EarlyDone::AskRound). Both stay for the session.
    static constexpr u64 Marked = u64{1} << 40;
    static constexpr u64 Settled = u64{1} << 51; ///< ... and who marked it has waited for the window writes from before the mark

    /// EDEN_NX2_EARLY_DONE: closed to reads too, at every address, for a "done" was told before a save owed to the page has landed. Stays
    /// until somebody opens the page. Changed under alias_guard; Hv::Vm::MarkCached works out the protection from it.
    static constexpr u64 Shut = u64{1} << 52;

    u64 raw{};

    [[nodiscard]] bool IsShut() const noexcept { return (raw & Shut) != 0; }
    [[nodiscard]] bool Owed() const noexcept { return (raw & OwedMask) != 0; }
    [[nodiscard]] bool HasAddress() const noexcept { return (raw & AddressMask) != 0; }
    [[nodiscard]] bool IsMany() const noexcept { return (raw & Many) != 0; }
    [[nodiscard]] u64 VPage() const noexcept { return raw & ((u64{1} << VPageBits) - 1); }
    [[nodiscard]] u64 Process() const noexcept {
        return (raw >> VPageBits) & ((u64{1} << ProcessBits) - 1);
    }
};

/// Owned by Core::DeviceMemory, beside Nx2Direct::g_map_refs (null before it exists).
inline std::atomic<u64>* g_words = nullptr;
inline u64 g_pages = 0;
inline const u8* g_backing = nullptr; ///< Of page 0
inline std::atomic<bool> g_used{false}; ///< A guest address was stored since the last Reset
/// Told by Core::DeviceMemory when the memory above has come into being, and before it goes. The central book lives with it (nx2_coh_book_feed.inc).
inline void (*g_memory_told)(bool there) noexcept = nullptr;

template <typename F>
Word Change(u64 page, F&& change) noexcept {
    if (page >= g_pages) {
        return {};
    }
    std::atomic<u64>& word = g_words[page];
    u64 old = word.load(std::memory_order_seq_cst);
    u64 next = change(old);
    while (next != old && !word.compare_exchange_weak(old, next, std::memory_order_seq_cst)) {
        next = change(old);
    }
    return {next};
}

[[nodiscard]] inline Word Load(u64 page) noexcept {
    return page < g_pages ? Word{g_words[page].load(std::memory_order_seq_cst)} : Word{};
}

/// The address spaces (Core::Memory::Memory) by the number a word names them with. A number is never used
/// again; from ProcessBits on they do not fit and their addresses are kept in a list.
inline std::array<std::atomic<void*>, size_t{1} << Word::ProcessBits> g_processes{};
inline std::atomic<u64> g_next_process{0};

struct Address {
    void* memory{}; ///< Core::Memory::Memory
    u64 process{};
    u64 vpage{};

    bool operator==(const Address&) const = default;
    [[nodiscard]] bool Fits() const noexcept {
        return vpage < (u64{1} << Word::VPageBits) && process < (u64{1} << Word::ProcessBits);
    }
    [[nodiscard]] u64 Raw() const noexcept {
        return vpage | process << Word::VPageBits;
    }
};
using Addresses = boost::container::small_vector<Address, 4>;
#ifdef NX2_COH_DIAG
inline std::atomic<u64> g_list_locks_met{0}; ///< A list lock taken with one in hand (0 expected)
inline thread_local int t_list_locks = 0;
#endif
/// The lock of a list of addresses: innermost, nothing is taken under it, no two are ever held together.
class ListLock {
public:
    explicit ListLock(std::mutex& mutex) : lock{mutex} {
#ifdef NX2_COH_DIAG
        if (t_list_locks++ != 0) {
            g_list_locks_met.fetch_add(1, std::memory_order_relaxed);
        }
#endif
    }
#ifdef NX2_COH_DIAG
    ~ListLock() {
        --t_list_locks;
    }
#endif
    ListLock(const ListLock&) = delete;
    ListLock& operator=(const ListLock&) = delete;

private:
    std::scoped_lock<std::mutex> lock;
};
/// The guest addresses of the pages with `Many`, under g_list_guard as that bit is: the bit is set exactly while the
/// page has a list. An unmap does not know which address went (RemoveAddress), so a list can hold dead ones: they are
/// dropped at the next closing, and when the list has doubled. Innermost lock: nothing is taken under it.
struct AddressList {
    std::vector<Address> all;
    size_t look_at = 4; ///< The length at which dead ones are looked for next
};
inline std::mutex g_list_guard;
inline std::unordered_map<u64, AddressList> g_lists;
/// Whether the page entry of a guest address leads to the memory page now, by one load and no lock
/// (Core::Memory::Memory, which sets it before the first address is stored).
inline bool (*g_maps)(const Address& address, u64 page) = nullptr;

/// Drops the dead addresses but `keep`, and the list itself when the word can hold what is left. @pre g_list_guard
inline void Prune(u64 page, AddressList& list, const Address* keep) noexcept {
    std::erase_if(list.all, [&](const Address& a) { return (keep == nullptr || a != *keep) && !g_maps(a, page); });
    list.look_at = (std::max<size_t>)(4, 2 * list.all.size());
    if (list.all.size() > 1 || (list.all.size() == 1 && !list.all[0].Fits())) {
        return;
    }
    const u64 address = list.all.empty() ? 0 : list.all[0].Raw();
    g_lists.erase(page);
    Change(page, [address](u64 old) { return ((old & ~(Word::AddressMask | Word::Many)) | address) + Word::StoredOne; });
}

/// Puts the address into the word, if the page has no list and no other address. (A page with a list is changed under
/// the list's lock only.)
inline bool AddAlone(u64 page, const Address& address) noexcept {
    const Word now = Change(page, [&](u64 old) {
        const u64 has = old & (Word::AddressMask | Word::Many);
        return address.Fits() && (has == 0 || has == address.Raw()) ? (old | address.Raw()) + Word::StoredOne : old;
    });
    return !now.IsMany() && address.Fits() && (now.raw & Word::AddressMask) == address.Raw();
}

/// AddAddress of a page with several. Not inline, as the other two with a list: their frame would cost each page with
/// one address.
[[gnu::noinline]] inline void AddListed(u64 page, const Address& address) {
    const ListLock lock{g_list_guard};
    while (!AddAlone(page, address)) {
        std::atomic<u64>& word = g_words[page];
        u64 old = word.load(std::memory_order_seq_cst);
        if ((old & Word::Many) != 0) {
            AddressList& list = g_lists[page];
            if (std::ranges::find(list.all, address) == list.all.end()) {
                list.all.push_back(address);
                if (list.all.size() >= list.look_at) {
                    Prune(page, list, &address);
                }
            }
            return;
        }
        AddressList first;
        if (const Word one{old}; one.HasAddress()) {
            first.all.push_back({g_processes[one.Process()].load(std::memory_order_acquire), one.Process(), one.VPage()});
        }
        first.all.push_back(address);
        g_lists[page] = std::move(first);
        if (word.compare_exchange_strong(old, old | Word::Many, std::memory_order_seq_cst)) {
            return;
        }
        // Its one address went meanwhile (RemoveAddress), or a debt changed: again.
        g_lists.erase(page);
    }
}

/// A guest address now maps the page (its entry is written). The caller closes the address if the page is
/// closed. guest page 0 is never mapped, so an address is never 0.
inline void AddAddress(u64 page, const Address& address) {
    if (page >= g_pages) {
        return;
    }
    if (!g_used.load(std::memory_order_relaxed)) {
        g_used.store(true, std::memory_order_relaxed);
    }
    if (!AddAlone(page, address)) [[unlikely]] {
        AddListed(page, address);
    }
}

[[gnu::noinline]] inline void RemoveListed(u64 page) noexcept {
    const ListLock lock{g_list_guard};
    if (Load(page).IsMany() && Nx2Direct::MapRefs(page) == 0) { // (an address is added under this lock)
        g_lists.erase(page);
        Change(page, [](u64 old) { return old & ~(Word::AddressMask | Word::Many); });
    }
}

/// A guest mapping of the page is gone. The address goes with the last one: with several nobody knows here which it
/// was. The count is looked at again on each try, and a mapping made meanwhile has changed the word (StoredOne), so it
/// keeps its own.
inline void RemoveAddress(u64 page) noexcept {
    const Word now = Change(page, [page](u64 old) {
        return (old & Word::Many) == 0 && Nx2Direct::MapRefs(page) == 0 ? old & ~Word::AddressMask : old;
    });
    if (now.IsMany() && Nx2Direct::MapRefs(page) == 0) [[unlikely]] {
        RemoveListed(page);
    }
}

/// ForEachAddress of a page with a list. Returns the word as read under its lock: without `Many` there was none any more.
template <typename F>
[[gnu::noinline]] Word ForEachListed(u64 page, F&& close) {
    Addresses living;
    {
        const ListLock lock{g_list_guard};
        // The word again, before the list and after the look: AddAddress can have dropped the others meanwhile and put
        // its own address back into it, and then there is no list (formal-v3/f8-glist, rule 3).
        if (const auto it = g_lists.find(page); it != g_lists.end()) {
            Prune(page, it->second, nullptr);
        }
        if (const Word word = Load(page); !word.IsMany()) {
            return word;
        }
        const auto& all = g_lists.at(page).all;
        living.assign(all.begin(), all.end());
    }
    for (const Address& address : living) {
        close(address.memory, address.vpage);
    }
    return Word{Word::Many};
}

/// `close(memory, vpage)` for every guest address that maps the page now. An address stored later finds the state that
/// is being closed for and closes itself. A dead one that is mapped again is added after its entry is written: either
/// it is alive here, or it is added after it was dropped. @pre the DeviceMemoryManager's alias_guard is held
template <typename F>
void ForEachAddress(u64 page, F&& close) {
    Word word = Load(page);
    if (word.IsMany()) [[unlikely]] {
        word = ForEachListed(page, close);
        if (word.IsMany()) {
            return;
        }
    }
    if (word.HasAddress()) {
        if (void* const memory = g_processes[word.Process()].load(std::memory_order_acquire)) {
            close(memory, word.VPage());
        }
    }
}

/// ForEachAddress for a count: it looks only, and leaves the dead addresses to the closings.
template <typename F>
void PeekAddresses(u64 page, F&& look) {
    Addresses living;
    {
        const ListLock lock{g_list_guard};
        if (const Word word = Load(page); word.IsMany()) {
            for (const Address& address : g_lists.at(page).all) {
                if (g_maps(address, page)) {
                    living.push_back(address);
                }
            }
        } else if (word.HasAddress()) {
            living.push_back({g_processes[word.Process()].load(std::memory_order_acquire), word.Process(), word.VPage()});
        }
    }
    for (const Address& address : living) {
        if (address.memory != nullptr) {
            look(address.memory, address.vpage);
        }
    }
}

inline u64 RegisterProcess(void* memory) noexcept {
    const u64 id = g_next_process.fetch_add(1, std::memory_order_relaxed);
    if (id < g_processes.size()) {
        g_processes[id].store(memory, std::memory_order_release);
    }
    return id;
}

/// Closes the pages of a new guest mapping [vaddr, vaddr + size) of the backing at `offset` that are closed
/// for the addresses before it (DeviceMemoryManager; null without a GPU). Called with the entries written and
/// the addresses stored, under g_close_mapped_mutex.
inline void (*g_close_mapped)(void* self, void* memory, u64 vaddr, u64 size, u64 offset) = nullptr;
/// Returns when no closing that began before is under way (it takes and lets go of alias_guard). As above.
inline void (*g_closings_over)(void* self) = nullptr;
inline void* g_close_mapped_self = nullptr;
inline std::mutex g_close_mapped_mutex;

/// The address space ends: afterwards nobody looks into its page table or closes a page there. Its page table must
/// still exist. (Its entries are not cleared before, and it dies before its Core::Memory::Memory.) Any number of times.
inline void ForgetProcess(u64 id) {
    if (id < g_processes.size()) {
        g_processes[id].store(nullptr, std::memory_order_release);
    }
    {
        const ListLock lock{g_list_guard};
        for (auto it = g_lists.begin(); it != g_lists.end();) {
            const u64 page = it->first;
            AddressList& list = (it++)->second; // (Prune can erase it)
            if (std::erase_if(list.all, [id](const Address& a) { return a.process == id; }) != 0) {
                Prune(page, list, nullptr);
            }
        }
    }
    std::scoped_lock lock{g_close_mapped_mutex};
    if (g_closings_over != nullptr) {
        g_closings_over(g_close_mapped_self);
    }
}

/// The page is opened (DeviceMemoryManager, under alias_guard): closed to reads no longer.
inline void EndShut(u64 page) noexcept {
    if (Load(page).IsShut()) [[unlikely]] {
        Change(page, [](u64 old) { return old & ~Word::Shut; });
    }
}

/// A download takes a debt over (add) or its record ends (rules 3 and 6: taken only on a closed page, ended once).
/// A count at its limit stays there for good: the page is never opened again (slow, not wrong).
inline Word Owe(u64 page, bool add) noexcept {
    return Change(page, [&](u64 old) {
        const u64 count = old & Word::OwedMask;
        if (count == Word::OwedMask || (!add && count == 0)) {
            return old;
        }
        return add ? old + Word::OwedOne : old - Word::OwedOne;
    });
}

/// The debts of one download: for each device page from `first` on the memory page it owes bytes to (+1), or 0.
/// Kept in the download's record and moved with it, so they end once, however the record ends (rule 6).
class Debt {
public:
    Debt() = default;
    Debt(Debt&& other) noexcept {
        *this = std::move(other);
    }
    Debt& operator=(Debt&& other) noexcept {
        std::swap(first, other.first);
        std::swap(pages, other.pages);
        return *this;
    }
    ~Debt() {
        for (const u32 page : pages) {
            if (page != 0) {
                Owe(page - 1, false);
            }
        }
    }

    /// Device pages [begin, end), none owed yet.
    void Cover(u64 begin, u64 end) {
        if (pages.empty()) {
            first = begin;
            pages.resize(end - begin);
        }
    }
    void Take(u64 device_page, u64 page) noexcept {
        Owe(page, true);
        pages[device_page - first] = static_cast<u32>(page + 1);
    }
    /// The debt on one page ends before the others.
    void Drop(u64 device_page) noexcept {
        if (Has(device_page)) {
            Owe(std::exchange(pages[device_page - first], 0U) - 1, false);
        }
    }
    [[nodiscard]] bool Has(u64 device_page) const noexcept {
        return device_page - first < pages.size() && pages[device_page - first] != 0;
    }
    [[nodiscard]] bool Covers(u64 device_page) const noexcept {
        return device_page - first < pages.size();
    }
    /// Whether the debt is on the memory `host` points into: the device page may lead elsewhere by now.
    [[nodiscard]] bool Owes(u64 device_page, const u8* host) const noexcept {
        return Has(device_page) && pages[device_page - first] - 1 == static_cast<u64>(host - g_backing) >> 12;
    }
    [[nodiscard]] bool HasAll() const noexcept {
        return !pages.empty() && Missing() == 0;
    }
    [[nodiscard]] size_t Missing() const noexcept {
        return static_cast<size_t>(std::ranges::count(pages, 0U));
    }
    [[nodiscard]] size_t Taken() const noexcept {
        return pages.size() - Missing();
    }

private:
    u64 first{};
    std::vector<u32> pages;
};

/// A new emulation session (beside Nx2Direct::ResetMapRefs): nothing of the last one maps or owes any more.
/// Returns how many pages were still owed bytes (0 expected). A first session has nothing to clear and
/// leaves the words untouched, so they stay without memory.
inline u64 Reset() noexcept {
    u64 owed = 0;
    if (g_used.exchange(false, std::memory_order_seq_cst)) {
        const ListLock lock{g_list_guard};
        g_lists.clear();
        for (u64 page = 0; page < g_pages; ++page) {
            if (const Word word{g_words[page].load(std::memory_order_relaxed)}; word.raw != 0) {
                owed += word.Owed() ? 1 : 0;
                g_words[page].store(0, std::memory_order_relaxed);
            }
        }
    }
    return owed;
}

} // namespace Common::PageGate
