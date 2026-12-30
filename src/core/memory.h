// SPDX-FileCopyrightText: Copyright 2025 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: 2014 Citra Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <atomic>
#include <cstddef>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "common/nx2_direct_hook.h"
#include "common/scratch_buffer.h"
#include "common/typed_address.h"
#include "core/guest_memory.h"
#include "core/hle/result.h"
#include "core/nx2_kernel_stores.h"

namespace Common {
enum class MemoryPermission : u32;
struct PageTable;
} // namespace Common

namespace Core {
class System;
class GPUDirtyMemoryManager;
} // namespace Core

namespace Kernel {
class KProcess;
} // namespace Kernel

namespace Tegra {
class MemoryManager;
}

namespace Core::Memory {

/// Counts unmapped reads on this host thread since the CPU callbacks last checked (debug aid).
u32& UnmappedReadFlag();

/**
 * Page size used by the ARM architecture. This is the smallest granularity with which memory can
 * be mapped.
 */
constexpr std::size_t YUZU_PAGEBITS = 12;
constexpr u64 YUZU_PAGESIZE = 1ULL << YUZU_PAGEBITS;
constexpr u64 YUZU_PAGEMASK = YUZU_PAGESIZE - 1;

/// Virtual user-space memory regions
enum : u64 {
    /// TLS (Thread-Local Storage) related.
    TLS_ENTRY_SIZE = 0x200,

    /// Application stack
    DEFAULT_STACK_SIZE = 0x100000,
};

/// Serializes CPU writes to a rasterizer-cached page (the GPU caches' notification and the store)
/// with an ownership transfer of it. Keyed by the host backing page, so aliases share it.
std::mutex& CachedWriteLock(const void* host_pointer);

/// Threads blocked on a CachedWriteLock while they hold a GPU cache lock (the download path): an
/// ownership transfer, which holds a page's lock while it retries the cache locks, gives up at
/// once while there are any, as their holder may be waiting for it.
std::atomic<u32>& CachedWriteLockWaiters();

/// The kernel's clear of guest memory it hands out, by DRAM offset (page aligned). A guest write:
/// a page that a device page still maps goes through Memory::StoreBacking. Not under the page
/// table lock of a process that uses the GPU: a GPU write that needs it gives up after 2 ms.
void ClearBacking(Core::System& system, u64 offset, u64 size, u32 fill_value, KernelStores::Case who = KernelStores::Case::ClearNew);

/// While one is open on this thread, Memory's reads take guest memory as it is and do not wait for
/// the GPU to write back what it holds of the page. For the kernel's reads under its scheduler
/// lock: the GPU thread takes that lock to signal an event, so waiting for it there may never end.
/// The kernel reads the word once the ordinary way before it takes the lock.
class PlainReadScope {
public:
    PlainReadScope() noexcept;
    ~PlainReadScope();
    PlainReadScope(const PlainReadScope&) = delete;
    PlainReadScope& operator=(const PlainReadScope&) = delete;

private:
    const bool outer;
};

/// Central class that handles all memory operations and state.
class Memory {
public:
    explicit Memory(Core::System& system);
    ~Memory();

    Memory(const Memory&) = delete;
    Memory& operator=(const Memory&) = delete;

    Memory(Memory&&) = default;
    Memory& operator=(Memory&&) = delete;

    static constexpr bool HAS_FLUSH_INVALIDATION = false;

    /**
     * Resets the state of the Memory system.
     */
    void Reset();

    /**
     * Changes the currently active page table to that of the given process instance.
     *
     * @param process The process to use the page table of.
     */
    void SetCurrentPageTable(Kernel::KProcess& process);

    /**
     * Maps an allocated buffer onto a region of the emulated process address space.
     *
     * @param page_table The page table of the emulated process.
     * @param base       The address to start mapping at. Must be page-aligned.
     * @param size       The amount of bytes to map. Must be page-aligned.
     * @param target     Buffer with the memory backing the mapping. Must be of length at least
     *                   `size`.
     * @param perms      The permissions to map the memory with.
     * @param in_flight  Backing the range gives up (it showed other memory) with GPU work in flight: the
     *                   caller holds it, as after UnmapRegion.
     */
    [[nodiscard]] bool MapMemoryRegion(Common::PageTable& page_table, Common::ProcessAddress base,
                                       u64 size, Common::PhysicalAddress target,
                                       Common::MemoryPermission perms, bool separate_heap,
                                       Common::Nx2Direct::InFlightList* in_flight);

    /**
     * Unmaps a region of the emulated process address space.
     *
     * @param page_table The page table of the emulated process.
     * @param base       The address to begin unmapping at.
     * @param size       The amount of bytes to unmap.
     */
    /// `in_flight` (may be null): the backing runs GPU work is still in flight over (direct
    /// guest memory), for the caller to hold until their tick is done.
    void UnmapRegion(Common::PageTable& page_table, Common::ProcessAddress base, u64 size,
                     bool separate_heap, Common::Nx2Direct::InFlightList* in_flight = nullptr);

    /// A page table torn down (KPageTableBase::Finalize): the guest mapping counts of the backing
    /// [base, base + size) maps drop and its GPU admissions are voided, without unmapping it;
    /// `in_flight` as for UnmapRegion.
    void RetireRegion(const Common::PageTable& page_table, Common::ProcessAddress base, u64 size,
                      Common::Nx2Direct::InFlightList* in_flight = nullptr);

    /// The process's page table ends (KPageTableBase::Finalize; it dies before this object): no page is looked up or
    /// closed at an address of it any more (Common::PageGate::ForgetProcess).
    void ForgetAddresses();

    /**
     * Protects a region of the emulated process address space with the new permissions.
     *
     * @param page_table The page table of the emulated process.
     * @param base       The start address to re-protect. Must be page-aligned.
     * @param size       The amount of bytes to protect. Must be page-aligned.
     * @param perms      The permissions the address range is mapped.
     */
    void ProtectRegion(Common::PageTable& page_table, Common::ProcessAddress base, u64 size,
                       Common::MemoryPermission perms);

    /**
     * Checks whether or not the supplied address is a valid virtual
     * address for the current process.
     *
     * @param vaddr The virtual address to check the validity of.
     *
     * @returns True if the given virtual address is valid, false otherwise.
     */
    [[nodiscard]] bool IsValidVirtualAddress(Common::ProcessAddress vaddr) const;

    /**
     * Checks whether or not the supplied range of addresses are all valid
     * virtual addresses for the current process.
     *
     * @param base The address to begin checking.
     * @param size The amount of bytes to check.
     *
     * @returns True if all bytes in the given range are valid, false otherwise.
     */
    [[nodiscard]] bool IsValidVirtualAddressRange(Common::ProcessAddress base, u64 size) const;

    /**
     * Gets a pointer to the given address, to read only: a store has to tell the caches (Write*, WriteBlock).
     *
     * @param vaddr Virtual address to retrieve a pointer to.
     *
     * @returns The pointer to the given address, if the address is valid.
     *          If the address is not valid, nullptr will be returned.
     */
    const u8* GetPointer(Common::ProcessAddress vaddr);
    const u8* GetPointerSilent(Common::ProcessAddress vaddr);

    template <typename T>
    const T* GetPointer(Common::ProcessAddress vaddr) {
        return reinterpret_cast<const T*>(GetPointer(vaddr));
    }

    /**
     * Gets a pointer to the given address.
     *
     * @param vaddr Virtual address to retrieve a pointer to.
     *
     * @returns The pointer to the given address, if the address is valid.
     *          If the address is not valid, nullptr will be returned.
     */
    [[nodiscard]] const u8* GetPointer(Common::ProcessAddress vaddr) const;

    template <typename T>
    const T* GetPointer(Common::ProcessAddress vaddr) const {
        return reinterpret_cast<const T*>(GetPointer(vaddr));
    }

    /**
     * Reads an 8-bit unsigned value from the current process' address space
     * at the given virtual address.
     *
     * @param addr The virtual address to read the 8-bit value from.
     *
     * @returns the read 8-bit unsigned value.
     */
    u8 Read8(Common::ProcessAddress addr);

    /**
     * Reads a 16-bit unsigned value from the current process' address space
     * at the given virtual address.
     *
     * @param addr The virtual address to read the 16-bit value from.
     *
     * @returns the read 16-bit unsigned value.
     */
    u16 Read16(Common::ProcessAddress addr);

    /**
     * Reads a 32-bit unsigned value from the current process' address space
     * at the given virtual address.
     *
     * @param addr The virtual address to read the 32-bit value from.
     *
     * @returns the read 32-bit unsigned value.
     */
    u32 Read32(Common::ProcessAddress addr);

    /// Reads an aligned 32-bit value another thread (a guest core) may be writing: one atomic
    /// load. False, and no log line, when the address is unaligned or not mapped.
    bool Read32Acquire(Common::ProcessAddress addr, u32& value);

    /**
     * Reads a 64-bit unsigned value from the current process' address space
     * at the given virtual address.
     *
     * @param addr The virtual address to read the 64-bit value from.
     *
     * @returns the read 64-bit value.
     */
    u64 Read64(Common::ProcessAddress addr);

    /**
     * Writes an 8-bit unsigned integer to the given virtual address in
     * the current process' address space.
     *
     * @param addr The virtual address to write the 8-bit unsigned integer to.
     * @param data The 8-bit unsigned integer to write to the given virtual address.
     *
     * @post The memory at the given virtual address contains the specified data value.
     */
    void Write8(Common::ProcessAddress addr, u8 data);

    /**
     * Writes a 16-bit unsigned integer to the given virtual address in
     * the current process' address space.
     *
     * @param addr The virtual address to write the 16-bit unsigned integer to.
     * @param data The 16-bit unsigned integer to write to the given virtual address.
     *
     * @post The memory range [addr, sizeof(data)) contains the given data value.
     */
    void Write16(Common::ProcessAddress addr, u16 data);

    /**
     * Writes a 32-bit unsigned integer to the given virtual address in
     * the current process' address space.
     *
     * @param addr The virtual address to write the 32-bit unsigned integer to.
     * @param data The 32-bit unsigned integer to write to the given virtual address.
     *
     * @post The memory range [addr, sizeof(data)) contains the given data value.
     */
    void Write32(Common::ProcessAddress addr, u32 data);

    /**
     * Writes a 64-bit unsigned integer to the given virtual address in
     * the current process' address space.
     *
     * @param addr The virtual address to write the 64-bit unsigned integer to.
     * @param data The 64-bit unsigned integer to write to the given virtual address.
     *
     * @post The memory range [addr, sizeof(data)) contains the given data value.
     */
    void Write64(Common::ProcessAddress addr, u64 data);

    /**
     * Writes a 8-bit unsigned integer to the given virtual address in
     * the current process' address space if and only if the address contains
     * the expected value. This operation is atomic.
     *
     * @param addr The virtual address to write the 8-bit unsigned integer to.
     * @param data The 8-bit unsigned integer to write to the given virtual address.
     * @param expected The 8-bit unsigned integer to check against the given virtual address.
     *
     * @post The memory range [addr, sizeof(data)) contains the given data value.
     */
    bool WriteExclusive8(Common::ProcessAddress addr, u8 data, u8 expected);

    /**
     * Writes a 16-bit unsigned integer to the given virtual address in
     * the current process' address space if and only if the address contains
     * the expected value. This operation is atomic.
     *
     * @param addr The virtual address to write the 16-bit unsigned integer to.
     * @param data The 16-bit unsigned integer to write to the given virtual address.
     * @param expected The 16-bit unsigned integer to check against the given virtual address.
     *
     * @post The memory range [addr, sizeof(data)) contains the given data value.
     */
    bool WriteExclusive16(Common::ProcessAddress addr, u16 data, u16 expected);

    /**
     * Writes a 32-bit unsigned integer to the given virtual address in
     * the current process' address space if and only if the address contains
     * the expected value. This operation is atomic.
     *
     * @param addr The virtual address to write the 32-bit unsigned integer to.
     * @param data The 32-bit unsigned integer to write to the given virtual address.
     * @param expected The 32-bit unsigned integer to check against the given virtual address.
     *
     * @post The memory range [addr, sizeof(data)) contains the given data value.
     */
    bool WriteExclusive32(Common::ProcessAddress addr, u32 data, u32 expected);

    /**
     * Writes a 64-bit unsigned integer to the given virtual address in
     * the current process' address space if and only if the address contains
     * the expected value. This operation is atomic.
     *
     * @param addr The virtual address to write the 64-bit unsigned integer to.
     * @param data The 64-bit unsigned integer to write to the given virtual address.
     * @param expected The 64-bit unsigned integer to check against the given virtual address.
     *
     * @post The memory range [addr, sizeof(data)) contains the given data value.
     */
    bool WriteExclusive64(Common::ProcessAddress addr, u64 data, u64 expected);

    /**
     * Writes a 128-bit unsigned integer to the given virtual address in
     * the current process' address space if and only if the address contains
     * the expected value. This operation is atomic.
     *
     * @param addr The virtual address to write the 128-bit unsigned integer to.
     * @param data The 128-bit unsigned integer to write to the given virtual address.
     * @param expected The 128-bit unsigned integer to check against the given virtual address.
     *
     * @post The memory range [addr, sizeof(data)) contains the given data value.
     */
    bool WriteExclusive128(Common::ProcessAddress addr, u128 data, u128 expected);

    /**
     * Reads a null-terminated string from the given virtual address.
     * This function will continually read characters until either:
     *
     * - A null character ('\0') is reached.
     * - max_length characters have been read.
     *
     * @note The final null-terminating character (if found) is not included
     *       in the returned string.
     *
     * @param vaddr      The address to begin reading the string from.
     * @param max_length The maximum length of the string to read in characters.
     *
     * @returns The read string.
     */
    std::string ReadCString(Common::ProcessAddress vaddr, std::size_t max_length);

    /**
     * Reads a contiguous block of bytes from the current process' address space.
     *
     * @param src_addr    The virtual address to begin reading from.
     * @param dest_buffer The buffer to place the read bytes into.
     * @param size        The amount of data to read, in bytes.
     *
     * @note If a size of 0 is specified, then this function reads nothing and
     *       no attempts to access memory are made at all.
     *
     * @pre dest_buffer must be at least size bytes in length, otherwise a
     *      buffer overrun will occur.
     *
     * @post The range [dest_buffer, size) contains the read bytes from the
     *       current process' address space.
     */
    bool ReadBlock(Common::ProcessAddress src_addr, void* dest_buffer, std::size_t size);

    /**
     * Reads a contiguous block of bytes from the current process' address space.
     * This unsafe version does not trigger GPU flushing.
     *
     * @param src_addr    The virtual address to begin reading from.
     * @param dest_buffer The buffer to place the read bytes into.
     * @param size        The amount of data to read, in bytes.
     *
     * @note If a size of 0 is specified, then this function reads nothing and
     *       no attempts to access memory are made at all.
     *
     * @pre dest_buffer must be at least size bytes in length, otherwise a
     *      buffer overrun will occur.
     *
     * @post The range [dest_buffer, size) contains the read bytes from the
     *       current process' address space.
     */
    bool ReadBlockUnsafe(Common::ProcessAddress src_addr, void* dest_buffer, std::size_t size);

    const u8* GetSpan(const VAddr src_addr, const std::size_t size) const;
    const u8* GetSpan(const VAddr src_addr, const std::size_t size);

    /**
     * Writes a range of bytes into the current process' address space at the specified
     * virtual address.
     *
     * @param dest_addr  The destination virtual address to begin writing the data at.
     * @param src_buffer The data to write into the current process' address space.
     * @param size       The size of the data to write, in bytes.
     *
     * @post The address range [dest_addr, size) in the current process' address space
     *       contains the data that was within src_buffer.
     *
     * @post If an attempt is made to write into an unmapped region of memory, the writes
     *       will be ignored and an error will be logged.
     *
     * @post If a write is performed into a region of memory that is considered cached
     *       rasterizer memory, will cause the currently active rasterizer to be notified
     *       and will mark that region as invalidated to caches that the active
     *       graphics backend may be maintaining over the course of execution.
     */
    bool WriteBlock(Common::ProcessAddress dest_addr, const void* src_buffer, std::size_t size);

    /**
     * Copies data within a process' address space to another location within the
     * same address space.
     *
     * @param dest_addr The destination virtual address to begin copying the data into.
     * @param src_addr  The source virtual address to begin copying the data from.
     * @param size      The size of the data to copy, in bytes.
     *
     * @post The range [dest_addr, size) within the process' address space contains the
     *       same data within the range [src_addr, size).
     */
    bool CopyBlock(Common::ProcessAddress dest_addr, Common::ProcessAddress src_addr,
                   std::size_t size);

    /**
     * Zeros a range of bytes within the current process' address space at the specified
     * virtual address.
     *
     * @param dest_addr The destination virtual address to zero the data from.
     * @param size      The size of the range to zero out, in bytes.
     *
     * @post The range [dest_addr, size) within the process' address space contains the
     *       value 0.
     */
    bool ZeroBlock(Common::ProcessAddress dest_addr, std::size_t size);

    /**
     * Invalidates a range of bytes within the current process' address space at the specified
     * virtual address.
     *
     * @param dest_addr The destination virtual address to invalidate the data from.
     * @param size      The size of the range to invalidate, in bytes.
     *
     */
    Result InvalidateDataCache(Common::ProcessAddress dest_addr, std::size_t size);

    /**
     * Stores a range of bytes within the current process' address space at the specified
     * virtual address.
     *
     * @param dest_addr The destination virtual address to store the data from.
     * @param size      The size of the range to store, in bytes.
     *
     */
    Result StoreDataCache(Common::ProcessAddress dest_addr, std::size_t size);

    /**
     * Flushes a range of bytes within the current process' address space at the specified
     * virtual address.
     *
     * @param dest_addr The destination virtual address to flush the data from.
     * @param size      The size of the range to flush, in bytes.
     *
     */
    Result FlushDataCache(Common::ProcessAddress dest_addr, std::size_t size);

    /**
     * Marks each page within the specified address range as cached or uncached.
     *
     * @param vaddr  The virtual address indicating the start of the address range.
     * @param size   The size of the address range in bytes.
     * @param cached Whether or not any pages within the address range should be
     *               marked as cached or uncached.
     */
    void RasterizerMarkRegionCached(Common::ProcessAddress vaddr, u64 size, bool cached);
    /// Hv::Vm::MarkShut. Nothing without the hypervisor.
    void RasterizerMarkRegionShut(Common::ProcessAddress vaddr, u64 size);

    /**
     * Makes the next guest read of each rasterizer cached page in the range take the slow path
     * (fastmem only), so that the read reaches the GPU's reactive flush once.
     */
    void RasterizerArmReadTraps(Common::ProcessAddress vaddr, u64 size);

    /// Direct guest memory leases (hypervisor only): guest writes to
    /// the pages fault while leased. A revocation takes effect once acknowledged
    /// (RasterizerAcknowledgeLeases waits until no vCPU can still write through an old entry).
    /// Returns, for mode 1 or 2, the pages it could not protect (Hv::Vm::MarkLeased; all of
    /// them unattached when this page table is not the hypervisor's).
    /// `expected_offset`: the DRAM backing offset vaddr must map (Hv::Vm::MarkLeased).
    Common::Nx2Direct::LeaseMiss RasterizerMarkRegionLeased(Common::ProcessAddress vaddr,
                                                            u64 size, u8 mode, u64 expected_offset);
    void RasterizerAcknowledgeLeases();

    /// EDEN_NX2_EARLY_DONE (else nothing): the caller reads (`store`: also stores) guest memory under a lock where nobody may
    /// wait for the GPU, or through a raw pointer. Called before that lock is taken (Common::EarlyDone).
    void AskBeforeLock(Common::ProcessAddress addr, std::size_t size, bool store) const;
    /// The lease domain (Common::Nx2Direct::g_lease_domain) while the hypervisor runs this page
    /// table, else 0: its leases protect guest memory for that attachment only.
    [[nodiscard]] u64 RasterizerLeaseDomain() const;

    /**
     * Marks each page within the specified address range as debug or non-debug.
     * Debug addresses are not accessible from fastmem pointers.
     *
     * @param vaddr The virtual address indicating the start of the address range.
     * @param size  The size of the address range in bytes.
     * @param debug Whether or not any pages within the address range should be
     *              marked as debug or non-debug.
     */
    void MarkRegionDebug(Common::ProcessAddress vaddr, u64 size, bool debug);

    void SetGPUDirtyManagers(std::span<Core::GPUDirtyMemoryManager> managers);

    /// A guest write by host pointer into the backing, inside one page that a device page maps
    /// (DeviceMemoryManager::HasDevicePage): announces it, runs `store` under the page's store
    /// lock and publishes it there (VideoCommon::Coh::StoreSection), as a host store by guest
    /// address. It waits for the GPU caches' locks, never for GPU work.
    /// Not to be called while holding one of those locks or a reservation of direct memory
    /// (DeviceWriteScope): it takes the store path's guard first, and the GPU thread waits for
    /// reservations while it holds the buffer cache's lock.
    void StoreBacking(void* host, std::size_t size, const std::function<void()>& store);

    bool InvalidateNCE(Common::ProcessAddress vaddr, size_t size);

    /// The device range a read fault last flushed, and the GPU thread's readback generation then
    /// (one per guest core).
    struct ReadFaultArea {
        DAddr start{};
        DAddr end{};
        u64 generation{};
    };

    /// A read fault of a page the GPU caches protect (reactive flushing): flushes the GPU's data
    /// as a coherent CPU read does (GPU::OnCPURead over every cache) and invalidates the page, in
    /// one ordered GPU-thread command. InvalidateNCE alone treats the access as a write. A page
    /// inside `area`, with no GPU work published since that flush, skips the round trip.
    /// False if no mapped alias was visited or the ordered read was deferred.
    bool ReadInvalidateNCE(Common::ProcessAddress vaddr, size_t size, ReadFaultArea& area);

    bool InvalidateSeparateHeap(void* fault_address);

private:
    Core::System& system;

    struct Impl;
    std::unique_ptr<Impl> impl;
    const u64 gate_process; ///< This address space in Common::PageGate's words
};

template <typename T, GuestMemoryFlags FLAGS>
using CpuGuestMemory = GuestMemory<Core::Memory::Memory, T, FLAGS>;

} // namespace Core::Memory
