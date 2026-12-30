// SPDX-FileCopyrightText: Copyright 2026 MacGlantine Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <vector>

#include "common/common_types.h"

namespace VideoCommon {

struct LoweredNativeCode;

/// The bytes and the lowered result of guest programs that were thrown away and read again WITHOUT a change. A page that is opened for a store (of anything on it)
/// takes every program on it out of the cache, for nobody hears the stores that follow. Star Fox stores beside two of its programs in every picture: 2.4 programs
/// a picture were lowered again to the same result.
/// Owner: the shader cache. What is kept says nothing about guest memory: it is the answer to "what do THESE bytes become", and whoever uses it has watched the
/// memory first and compared every byte after that (Use). The version of a program (its token, its view in the book) is never kept: each use gets new ones.
class KeptPrograms {
public:
    /// What a program becomes depends on these besides its bytes: its GPU address goes into the lowering, the stage chooses its rules.
    struct Key {
        u64 code{}; ///< GPU address of its first byte. 0: the place that is watched is not the one that is lowered, never kept
        u32 slot{}; ///< Stage slot, with MeshSlot; Compute
        bool operator==(const Key&) const = default;
    };
    static constexpr u32 MeshSlot = 0x100, Compute = 0x200;
    struct Program {
        Key key{};
        u64 hash{};
        size_t size_bytes{};
        std::shared_ptr<const LoweredNativeCode> lowered;
        bool store_free{};
        std::vector<u8> bytes; ///< Empty: read once so far, nothing is kept but its hash
        size_t weight{};       ///< Of the bytes and the lowered code
    };
    /// Of bytes and lowered code. Beyond it the ones that were not used for longest go, one by one; a program larger than all of it is not kept.
    static constexpr size_t Most = 32 << 20;
    explicit KeptPrograms(size_t most_ = Most) : most{most_} {}

    [[nodiscard]] std::shared_ptr<const Program> Find(u64 address, const Key& key) {
        std::scoped_lock lock{mutex};
        const auto it = programs.find(address);
        if (it == programs.end() || it->second.program->bytes.empty() || it->second.program->key != key) return nullptr;
        used.splice(used.end(), used, it->second.use);
        return it->second.program;
    }
    /// A program was read and lowered. Whether it is the second time in a row with one result: then its bytes are worth keeping (Keep). Most are read once.
    [[nodiscard]] bool Again(u64 address, const Key& key, u64 hash) {
        std::scoped_lock lock{mutex};
        Slot& slot = programs[address];
        if (slot.program && slot.program->key == key && slot.program->hash == hash) return true;
        Drop(slot);
        slot.program = std::make_shared<Program>(Program{.key = key, .hash = hash});
        return false;
    }
    void Keep(u64 address, Program program) {
        std::scoped_lock lock{mutex};
        if (program.weight > most || program.bytes.empty()) return;
        Slot& slot = programs[address];
        Drop(slot);
        while (held + program.weight > most) { // (its hash stays: read once more, it is kept again)
            Slot& oldest = programs.find(used.front())->second;
            Drop(oldest);
            oldest.program = std::make_shared<Program>(Program{.key = oldest.program->key, .hash = oldest.program->hash});
        }
        held += program.weight;
        longest = (std::max)(longest, program.bytes.size());
        slot.program = std::make_shared<Program>(std::move(program));
        slot.use = used.insert(used.end(), address);
    }
    /// The memory went away or is other memory now: equal bytes there later are no proof that it is the same program at the same place.
    void Forget(u64 address, u64 size) {
        std::scoped_lock lock{mutex};
        for (auto it = programs.lower_bound(address - (std::min<u64>)(address, longest)); it != programs.end() && it->first < address + size;) {
            if (it->first + (std::max<size_t>)(it->second.program->bytes.size(), 1) <= address) {
                ++it;
                continue;
            }
            Drop(it->second);
            it = programs.erase(it);
        }
    }
    [[nodiscard]] size_t Held() const {
        std::scoped_lock lock{mutex};
        return held;
    }

    /// The order that makes a kept result exact. `watch`: from here on a store there is heard (the page is closed, the program is entered in the book and is current).
    /// Then `equal` compares the bytes; then `current` asks whether a store came since `watch`. Compared before it was watched, a store between the two would be lost.
    template <class Watch, class Equal, class Current>
    [[nodiscard]] static bool Use(Watch&& watch, Equal&& equal, Current&& current) {
        return watch() && equal() && current();
    }

private:
    struct Slot {
        std::shared_ptr<const Program> program;
        std::list<u64>::iterator use{}; ///< In `used`, only where bytes are kept
    };
    /// Its bytes count no more. The caller puts something else into the slot, or takes it out.
    void Drop(Slot& slot) {
        if (!slot.program || slot.program->bytes.empty()) return;
        held -= slot.program->weight;
        used.erase(slot.use);
    }
    mutable std::mutex mutex; ///< The recorder reads programs; any thread unmaps
    std::map<u64, Slot> programs; ///< By device address
    std::list<u64> used;          ///< Addresses of those with bytes, the one not used for longest first
    const size_t most;
    size_t held{}, longest{};
};

} // namespace VideoCommon
