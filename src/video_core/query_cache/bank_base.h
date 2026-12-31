// SPDX-FileCopyrightText: Copyright 2023 yuzu Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <atomic>
#include <deque>
#include <optional>
#include <utility>

#include "common/assert.h"
#include "common/common_types.h"
#include "video_core/query_cache/stable_slots.h"

namespace VideoCommon {

class BankBase {
protected:
    const size_t base_bank_size{};
    size_t bank_size{};
    std::atomic<size_t> references{};
    size_t current_slot{};

public:
    explicit BankBase(size_t bank_size_) : base_bank_size{bank_size_}, bank_size(bank_size_) {}

    virtual ~BankBase() = default;

    virtual std::pair<bool, size_t> Reserve() {
        if (IsClosed()) {
            return {false, bank_size};
        }
        const size_t result = current_slot++;
        return {true, result};
    }

    virtual void Reset() {
        current_slot = 0;
        references = 0;
        bank_size = base_bank_size;
    }

    size_t Size() const {
        return bank_size;
    }

    void AddReference(size_t how_many = 1) {
        references.fetch_add(how_many, std::memory_order_relaxed);
    }

    /// Release: the bank's results the dropping thread (the fencing thread's frees) read come
    /// before a reuse that sees the references gone (IsDead, acquire).
    void CloseReference(size_t how_many = 1) {
        if (how_many > references.load(std::memory_order_relaxed)) {
            UNREACHABLE();
        }
        references.fetch_sub(how_many, std::memory_order_release);
    }

    /// Full. A bank goes on over the fences until then: what a fence reads are slots of its own.
    bool IsClosed() const {
        return current_slot >= bank_size;
    }

    bool IsDead() const {
        return IsClosed() && references.load(std::memory_order_acquire) == 0;
    }
};

template <typename BankType>
class BankPool {
private:
    /// Read by index on the fencing thread (PopUnsyncedQueries, frees) while ReserveBank appends.
    StableSlots<BankType> bank_pool;
    std::deque<size_t> bank_indices;

public:
    BankPool() = default;
    ~BankPool() = default;

    // Reserve a bank from the pool and return its index
    template <typename Func>
    size_t ReserveBank(Func&& builder) {
        if (!bank_indices.empty() && bank_pool[bank_indices.front()].IsDead()) {
            size_t new_index = bank_indices.front();
            bank_indices.pop_front();
            bank_pool[new_index].Reset();
            bank_indices.push_back(new_index);
            return new_index;
        }
        size_t new_index = bank_pool.size();
        builder(bank_pool, new_index);
        bank_indices.push_back(new_index);
        return new_index;
    }

    /// When no new one can be made: any bank that nobody needs, not only the one longest in the line.
    std::optional<size_t> ReuseAnyBank() {
        const auto it = std::ranges::find_if(bank_indices, [this](size_t index) { return bank_pool[index].IsDead(); });
        if (it == bank_indices.end()) {
            return std::nullopt;
        }
        const size_t index = *it;
        bank_indices.erase(it);
        bank_pool[index].Reset();
        bank_indices.push_back(index);
        return index;
    }

    // Get a reference to a bank using its index
    BankType& GetBank(size_t index) {
        return bank_pool[index];
    }

    // Get the total number of banks in the pool
    size_t BankCount() const {
        return bank_pool.size();
    }

    /// Calls func(bank, first slot, slots) for each bank a query's slots are in, from its first
    /// bank along the banks' next_bank (an index plus one). A bank's next_bank is read before
    /// func runs, which may drop its last references (a free on the fencing thread) and let the
    /// recording thread reset it (next_bank 0) and reuse it, and only when the query continues:
    /// the recording thread sets the last bank's next_bank when it reserves the bank after it.
    template <typename Query, typename Func>
    void ForEachBankOf(const Query& query, Func&& func) {
        size_t size_slots = query.size_slots;
        if (size_slots == 0) {
            return;
        }
        size_t bank_id = query.start_bank_id;
        const size_t banks_set = query.size_banks;
        size_t start_slot = query.start_slot;
        for (size_t i = 0; i < banks_set; i++) {
            auto& the_bank = GetBank(bank_id);
            const size_t amount = (std::min)(the_bank.Size() - start_slot, size_slots);
            const size_t next_id = i + 1 < banks_set ? the_bank.next_bank - 1 : 0;
            func(&the_bank, start_slot, amount);
            bank_id = next_id;
            start_slot = 0;
            size_slots -= amount;
        }
    }
};

} // namespace VideoCommon
