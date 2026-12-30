// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <memory>
#include <mutex>
#include <span>
#include <thread>
#include <unordered_map>
#include <vector>

#include "common/common_types.h"
#include "shader_recompiler/write_reach.h"

namespace VideoCommon {

/// The one owner of what a compute dispatch writes, by program, constant words and grid. A result
/// follows from those alone: it never becomes stale, and holds offsets from the buffers' pointers,
/// no guest address. The renderer thread asks; a thread of the table's own evaluates each new key
/// once. Nobody waits for it: until a key has its result, whoever asks uses the bound it had.
class WriteReachTable {
public:
    using Program = std::shared_ptr<const Shader::WriteReachProgram>;

    struct Stats {
        u64 asked{};
        u64 answered{};
        u64 waiting{};  ///< asked while the key had no result yet
        u64 restless{}; ///< asked for a new key of a program that hardly repeats one
        u64 full{};     ///< asked for a new key while too many were waiting
        u64 keys{};
        u64 dropped{}; ///< results given up to keep the table small
        u64 worst_us{};
        u64 total_us{};
    };

    WriteReachTable() = default;
    ~WriteReachTable();
    WriteReachTable(const WriteReachTable&) = delete;
    WriteReachTable& operator=(const WriteReachTable&) = delete;

    /// The reach of each of program->bindings (in their order), null while it is not known.
    /// `words`: program->words as the dispatch's uniform buffers hold them. Renderer thread only;
    /// valid until the next Ask.
    [[nodiscard]] const std::vector<Shader::WriteReach>* Ask(const Program& program,
                                                             std::span<const u32> words,
                                                             std::array<u32, 3> grid);

    [[nodiscard]] Stats GetStats() const;
#include "video_core/nx2_coh_image_reach.inc"

private:
    static constexpr size_t MAX_ENTRIES = 4096;
    static constexpr size_t MAX_WAITING = 256;
    /// New keys a program may bring before they have to pay: from then on no more of them than
    /// answers it got.
    static constexpr u64 FREE_KEYS = 64;

    struct Entry {
        Program program;
        std::vector<u32> words;
        std::array<u32, 3> grid{};
        bool used{}; ///< asked for again since the last sweep
        std::vector<Shader::WriteReach> result;
        std::atomic<bool> done{}; ///< released by the worker: result is final

        bool Is(std::span<const u32> other_words, std::array<u32, 3> other_grid) const;
    };
    struct PerProgram {
        std::unordered_multimap<u64, std::unique_ptr<Entry>> entries;
        Entry* last{};
        u64 keys{};
        u64 answers{};
    };

    const std::vector<Shader::WriteReach>* Answer(PerProgram& owner, Entry& entry);
    void Sweep();
    void Work();

    std::unordered_map<const Shader::WriteReachProgram*, PerProgram> programs;
    size_t count{};
    Stats stats;

    std::mutex mutex;
    std::condition_variable wake;
    std::deque<Entry*> queue;
    size_t waiting{}; ///< queued or being evaluated
    bool quit{};
    std::atomic<bool> stop{};
    std::atomic<u64> worst_us{};
    std::atomic<u64> total_us{};
    std::thread worker;
};

} // namespace VideoCommon
