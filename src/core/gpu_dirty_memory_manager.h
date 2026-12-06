// SPDX-FileCopyrightText: Copyright 2023 yuzu Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <atomic>
#include <bit>
#include <functional>
#include <mutex>
#include <utility>
#include <vector>

#include "core/device_memory_manager.h"

namespace Core {

class GPUDirtyMemoryManager {
public:
    GPUDirtyMemoryManager() : current{default_transform} {
        back_buffer.reserve(256);
        front_buffer.reserve(256);
    }

    ~GPUDirtyMemoryManager() = default;

    /// Collects a CPU write. A transform covers one 2 KiB page (one bit per 64 bytes), so a write
    /// past its page goes in a page at a time: built as one, its mask needed shifts of 32 or more
    /// and could come out empty (the write lost, `current` left with no bits). Block writes pass
    /// up to 4 KiB. True when the write crossed a page (counted by the caller).
    bool Collect(PAddr address, size_t size) {
        bool split = false;
        while (size != 0) {
            const size_t in_page = (std::min<size_t>)(size, page_size - (address & page_mask));
            CollectInPage(address, in_page);
            split |= in_page != size;
            address += in_page;
            size -= in_page;
        }
        return split;
    }

private:
    void CollectInPage(PAddr address, size_t size) {
        TransformAddress t = BuildTransform(address, size);
        TransformAddress tmp, original;
        do {
            tmp = current.load(std::memory_order_acquire);
            original = tmp;
            if (tmp.address != t.address) {
                if (IsValid(tmp.address)) {
                    std::scoped_lock lk(guard);
                    back_buffer.emplace_back(tmp);
                    current.exchange(t, std::memory_order_relaxed);
                    return;
                }
                tmp.address = t.address;
                tmp.mask = 0;
            }
            if ((tmp.mask | t.mask) == tmp.mask) {
                return;
            }
            tmp.mask |= t.mask;
        } while (!current.compare_exchange_weak(original, tmp, std::memory_order_release,
                                                std::memory_order_relaxed));
    }

public:
    /// ORs into `mask` the 64-byte chunks of the 4 KiB device page at `address` that hold
    /// collected writes not applied yet. False while the lock is held or a gather is applying them.
    bool PendingChunks(PAddr address, u64& mask) {
        std::unique_lock lk{guard, std::try_to_lock};
        if (!lk.owns_lock() || gathering.load(std::memory_order_acquire) != 0) {
            return false;
        }
        const auto add = [&](TransformAddress t) {
            const PAddr half = static_cast<PAddr>(t.address) << page_bits;
            if (IsValid(t.address) && (half & ~PAddr{page_mask | page_size}) == address) {
                mask |= static_cast<u64>(t.mask) << ((half & page_size) != 0 ? 32 : 0);
            }
        };
        add(current.load(std::memory_order_acquire));
        for (const TransformAddress& t : back_buffer) {
            add(t);
        }
        return true;
    }

    /// ORs into `mask` the 64-byte chunks of the 4 KiB device page at `address` that hold
    /// collected writes not known applied: pending ones, and those of a gather in progress
    /// (applied or not, as it was before the gather started). Always answers: waits for the
    /// lock, whose holders never wait for anything while holding it.
    void CollectedChunks(PAddr address, u64& mask) {
        std::scoped_lock lk{guard};
        const auto add = [&](TransformAddress t) {
            const PAddr half = static_cast<PAddr>(t.address) << page_bits;
            if (IsValid(t.address) && (half & ~PAddr{page_mask | page_size}) == address) {
                mask |= static_cast<u64>(t.mask) << ((half & page_size) != 0 ? 32 : 0);
            }
        };
        add(current.load(std::memory_order_acquire));
        for (const TransformAddress& t : back_buffer) {
            add(t);
        }
        // A gather reads front_buffer without the lock but only changes it under it.
        for (const TransformAddress& t : front_buffer) {
            add(t);
        }
    }

    /// False only when nothing is collected: `current` is the reset sentinel and no gather is in
    /// progress (back_buffer holds entries only while `current` is not the sentinel: every
    /// Collect leaves a real transform there, and a Gather empties back_buffer as it resets
    /// `current`). Lock-free. Only conclusive for a caller holding the lock the page's stores and
    /// their collect run under (CachedWriteLock): it sees every collect of that page made before
    /// it, so false means CollectedChunks would add nothing for the page. A gather's reset is
    /// released after its `gathering` increment, so seeing the reset means seeing the gather (or
    /// its end, when its writes are applied). (IsValid can't tell the sentinel: a u32 address is
    /// always below 2^39.)
    bool AnyCollected() {
        return current.load(std::memory_order_acquire).address != default_transform.address ||
               gathering.load(std::memory_order_acquire) != 0;
    }

    void Gather(std::function<void(PAddr, size_t)>& callback) {
        gathering.fetch_add(1, std::memory_order_acq_rel);
        {
            std::scoped_lock lk(guard);
            // Release: AnyCollected sees `gathering` raised when it sees the reset.
            TransformAddress t = current.exchange(default_transform, std::memory_order_release);
            front_buffer.swap(back_buffer);
            if (IsValid(t.address)) {
                front_buffer.emplace_back(t);
            }
        }
        for (auto& transform : front_buffer) {
            size_t offset = 0;
            u64 mask = transform.mask;
            while (mask != 0) {
                const size_t empty_bits = std::countr_zero(mask);
                offset += empty_bits << align_bits;
                mask = mask >> empty_bits;

                const size_t continuous_bits = std::countr_one(mask);
                callback((static_cast<PAddr>(transform.address) << page_bits) + offset,
                         continuous_bits << align_bits);
                mask = continuous_bits < align_size ? (mask >> continuous_bits) : 0;
                offset += continuous_bits << align_bits;
            }
        }
        {
            std::scoped_lock lk(guard); // CollectedChunks reads it under the lock
            front_buffer.clear();
        }
        gathering.fetch_sub(1, std::memory_order_acq_rel);
    }

private:
    struct alignas(8) TransformAddress {
        u32 address;
        u32 mask;
    };

    constexpr static size_t page_bits = DEVICE_PAGEBITS - 1;
    constexpr static size_t page_size = 1ULL << page_bits;
    constexpr static size_t page_mask = page_size - 1;

    constexpr static size_t align_bits = 6U;
    constexpr static size_t align_size = 1U << align_bits;
    constexpr static size_t align_mask = align_size - 1;
    constexpr static TransformAddress default_transform = {.address = ~0U, .mask = 0U};

    bool IsValid(PAddr address) {
        return address < (1ULL << 39);
    }

    template <typename T>
    T CreateMask(size_t top_bit, size_t minor_bit) {
        T mask = ~T(0);
        mask <<= (sizeof(T) * 8 - top_bit);
        mask >>= (sizeof(T) * 8 - top_bit);
        mask >>= minor_bit;
        mask <<= minor_bit;
        return mask;
    }

    TransformAddress BuildTransform(PAddr address, size_t size) {
        const size_t minor_address = address & page_mask;
        const size_t minor_bit = minor_address >> align_bits;
        const size_t top_bit = (minor_address + size + align_mask) >> align_bits;
        TransformAddress result{};
        result.address = static_cast<u32>(address >> page_bits);
        result.mask = CreateMask<u32>(top_bit, minor_bit);
        return result;
    }

    std::atomic<TransformAddress> current{};
    std::atomic<u32> gathering{};
    std::mutex guard;
    std::vector<TransformAddress> back_buffer;
    std::vector<TransformAddress> front_buffer;
};

} // namespace Core
