// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <chrono>

#include "common/thread.h"
#include "video_core/write_reach_table.h"

namespace VideoCommon {
namespace {
u64 HashOf(std::span<const u32> words, std::array<u32, 3> grid) {
    u64 hash{0x9e3779b97f4a7c15ULL};
    const auto mix{[&hash](u32 word) {
        hash = (hash ^ word) * 0xff51afd7ed558ccdULL;
        hash ^= hash >> 32;
    }};
    std::ranges::for_each(grid, mix);
    std::ranges::for_each(words, mix);
    return hash;
}
} // Anonymous namespace

bool WriteReachTable::Entry::Is(std::span<const u32> other_words,
                                std::array<u32, 3> other_grid) const {
    return grid == other_grid && std::ranges::equal(words, other_words);
}

WriteReachTable::~WriteReachTable() {
    stop.store(true, std::memory_order_relaxed);
    {
        std::scoped_lock lock{mutex};
        quit = true;
    }
    wake.notify_all();
    if (worker.joinable()) {
        worker.join();
    }
}

const std::vector<Shader::WriteReach>* WriteReachTable::Ask(const Program& program,
                                                            std::span<const u32> words,
                                                            std::array<u32, 3> grid) {
    ++stats.asked;
    PerProgram& owner{programs[program.get()]};
    if (owner.last != nullptr && owner.last->Is(words, grid)) {
        return Answer(owner, *owner.last);
    }
    const u64 hash{HashOf(words, grid)};
    const auto [begin, end]{owner.entries.equal_range(hash)};
    for (auto it = begin; it != end; ++it) {
        if (it->second->Is(words, grid)) {
            owner.last = it->second.get();
            return Answer(owner, *owner.last);
        }
    }
    if (owner.keys >= FREE_KEYS && owner.keys > owner.answers) {
        ++stats.restless;
        return nullptr;
    }
    auto entry{std::make_unique<Entry>()};
    entry->program = program;
    entry->words.assign(words.begin(), words.end());
    entry->grid = grid;
    {
        std::scoped_lock lock{mutex};
        if (waiting >= MAX_WAITING) {
            ++stats.full;
            return nullptr;
        }
        queue.push_back(entry.get());
        ++waiting;
    }
    wake.notify_one();
    if (!worker.joinable()) {
        worker = std::thread{[this] { Work(); }};
    }
    ++owner.keys;
    ++stats.keys;
    ++stats.waiting;
    owner.last = entry.get();
    owner.entries.emplace(hash, std::move(entry));
    if (++count > MAX_ENTRIES) {
        Sweep();
    }
    return nullptr;
}

const std::vector<Shader::WriteReach>* WriteReachTable::Answer(PerProgram& owner, Entry& entry) {
    entry.used = true;
    if (!entry.done.load(std::memory_order_acquire)) {
        ++stats.waiting;
        return nullptr;
    }
    ++stats.answered;
    ++owner.answers;
    return &entry.result;
}

/// Gives up the results nobody asked for since the last time (all that are done if there is none).
void WriteReachTable::Sweep() {
    const auto give_up{[this](bool also_used) {
        for (auto& [key, owner] : programs) {
            std::erase_if(owner.entries, [&](const auto& item) {
                Entry& entry{*item.second};
                const bool keep{!entry.done.load(std::memory_order_acquire) ||
                                (entry.used && !also_used)};
                entry.used = false;
                if (keep) {
                    return false;
                }
                if (owner.last == &entry) {
                    owner.last = nullptr;
                }
                --count;
                ++stats.dropped;
                return true;
            });
        }
        std::erase_if(programs, [](const auto& item) { return item.second.entries.empty(); });
    }};
    give_up(false);
    if (count > MAX_ENTRIES) {
        give_up(true);
    }
}

void WriteReachTable::Work() {
    Common::SetCurrentThreadName("WriteReach");
    Common::SetCurrentThreadPriority(Common::ThreadPriority::Normal);
    std::unique_lock lock{mutex};
    while (true) {
        wake.wait(lock, [this] { return quit || !queue.empty(); });
        if (quit) {
            return;
        }
        Entry& entry{*queue.front()};
        queue.pop_front();
        lock.unlock();
        const auto begin{std::chrono::steady_clock::now()};
        entry.result =
            Shader::EvaluateWriteReach(*entry.program, entry.words, entry.grid, {}, &stop);
        const u64 us{static_cast<u64>(std::chrono::duration_cast<std::chrono::microseconds>(
                                          std::chrono::steady_clock::now() - begin)
                                          .count())};
        total_us.fetch_add(us, std::memory_order_relaxed);
        if (us > worst_us.load(std::memory_order_relaxed)) {
            worst_us.store(us, std::memory_order_relaxed);
        }
        entry.done.store(true, std::memory_order_release);
        lock.lock();
        --waiting;
    }
}

WriteReachTable::Stats WriteReachTable::GetStats() const {
    Stats result{stats};
    result.worst_us = worst_us.load(std::memory_order_relaxed);
    result.total_us = total_us.load(std::memory_order_relaxed);
    return result;
}

} // namespace VideoCommon
