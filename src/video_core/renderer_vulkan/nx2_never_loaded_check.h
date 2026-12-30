// SPDX-FileCopyrightText: Copyright 2026 MacGlantine Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <bit>
#include <map>
#include <mutex>
#include <span>
#include <string>
#include <vector>

#include <fmt/format.h>

#include "common/common_types.h"
#include "common/logging.h"
#include "shader_recompiler/shader_info.h"

/// Diagnosis builds: StorageBufferDescriptor::never_loaded against the finished SPIR-V, which knows nothing of the proof. Each program once, when it is built.
namespace Vulkan::NeverLoadedCheck {
/// The storage bindings some instruction loads from (a bit by rank of the binding; where one table holds them all, by the element). False: this module
/// cannot be judged. An atomic counts as a load.
/// `store`: where the first plain store into one of `wanted` stands in the module, for the plant.
inline bool Loaded(std::span<const u32> code, size_t bindings, u64& loaded, u64 wanted = 0, size_t* store = nullptr) {
    constexpr u32 StorageBuffer = 12, PhysicalStorageBuffer = 5349, None = ~0U;
    std::map<u32, u32> binding_of, constant, of; // variable -> Binding; id -> value; pointer -> descriptor
    std::vector<u32> variables;
    const auto each = [&](auto&& visit) {
        for (size_t at = 5; at < code.size();) {
            const u32 words = code[at] >> 16;
            if (words == 0 || at + words > code.size()) return false;
            if (!visit(code[at] & 0xffff, code.subspan(at, words))) return false;
            at += words;
        }
        return true;
    };
    if (!each([&](u32 op, std::span<const u32> w) {
            if (op == 71 && w.size() > 3 && w[2] == 33) binding_of[w[1]] = w[3];
            else if (op == 43 && w.size() == 4) constant[w[2]] = w[3];
            else if (op == 59 && w[3] == StorageBuffer) variables.push_back(w[2]);
            return !(op == 32 && w[2] == PhysicalStorageBuffer);
        })) return false;
    std::vector<u32> ranks;
    for (const u32 v : variables) ranks.push_back(binding_of[v]);
    std::ranges::sort(ranks);
    ranks.erase(std::unique(ranks.begin(), ranks.end()), ranks.end());
    const bool table = ranks.size() == 1 && bindings > 1;
    if (bindings > 64 || (!table && ranks.size() != bindings)) return false;
    for (const u32 v : variables) of[v] = table ? None : static_cast<u32>(std::ranges::lower_bound(ranks, binding_of[v]) - ranks.begin());
    loaded = 0;
    return each([&](u32 op, std::span<const u32> w) {
        const auto is = [&](size_t i) { return i < w.size() && of.contains(w[i]); };
        const auto load = [&](size_t i) {
            if (!is(i)) return true;
            if (of[w[i]] >= bindings) return false;
            loaded |= u64{1} << of[w[i]];
            return true;
        };
        if (op == 65 || op == 66 || op == 67 || op == 83) { // access chains, a copied id
            if (!is(3)) return true;
            u32 descriptor = of[w[3]];
            if (descriptor == None && op != 83) {
                const auto it = w.size() > 4 ? constant.find(w[4]) : constant.end();
                if (it == constant.end() || it->second >= bindings) return false; // (picked at run time)
                descriptor = it->second;
            }
            of[w[2]] = descriptor;
            return true;
        }
        if (op == 61 || op == 227 || (op >= 229 && op <= 242) || op == 5614 || op == 5615 || op == 6035) return load(3);
        if (op == 62 && store && *store == 0 && is(1) && of[w[1]] < 64 && (wanted >> of[w[1]] & 1)) *store = static_cast<size_t>(w.data() - code.data());
        if (op == 63 || op == 64) return load(2);
        if (op == 57) { // given to a function: it may load (the loop that stands for a narrow store does)
            for (size_t i = 4; i < w.size(); ++i) if (!load(i)) return false;
            return true;
        }
        if (op == 169 || op == 245) { // a pointer selected or merged
            for (size_t i = 3; i < w.size(); ++i) if (is(i)) return false;
        }
        return true;
    });
}
struct Counts {
    u64 programs, unjudged, bindings, proven, open, wrong, planted, found;
};
inline Counts counts{};
inline std::mutex counts_mutex; ///< Programs are built on several threads

inline void Look(std::span<const u32> code, const Shader::Info& info, u64 hash, const char* what = "compute") {
    const auto& descriptors = info.storage_buffers_descriptors;
    if (descriptors.empty()) return;
    u64 loaded = 0, never = 0, written = 0;
    for (size_t i = 0; i < descriptors.size() && i < 64; ++i) {
        never |= u64{descriptors[i].never_loaded} << i;
        written |= u64{descriptors[i].is_written} << i;
    }
    const bool judged = Loaded(code, descriptors.size(), loaded);
    std::scoped_lock lock{counts_mutex};
    ++counts.programs;
    if (!judged) {
        ++counts.unjudged;
        if (never == 0) return;
    }
    const u64 all = descriptors.size() >= 64 ? ~u64{0} : (u64{1} << descriptors.size()) - 1;
    counts.bindings += descriptors.size();
    counts.proven += std::popcount(never);
    counts.open += judged ? std::popcount(all & ~loaded & ~never) : 0;
    size_t store = 0;
    if (u64 again = 0; judged && never != 0 && Loaded(code, descriptors.size(), again, never, &store) && store != 0) {
        // Planted: in a copy of the module a store into a binding of the proof becomes a copy OUT of it (OpStore pointer value -> OpCopyMemory value pointer).
        // Reading that module must find the load.
        std::vector<u32> module{code.begin(), code.end()};
        std::swap(module[store + 1], module[store + 2]);
        module[store] = 3U << 16 | 63;
        ++counts.planted;
        counts.found += Loaded(module, descriptors.size(), again) && (never & again) != 0;
    }
    const bool wrong = judged && (never & loaded) != 0;
    counts.wrong += wrong;
    if (wrong || (written != 0 && counts.programs <= 512)) {
        LOG_INFO(Render_Vulkan, "never loaded {}: {} {:016x} bindings={} written={:#x} proven never loaded={:#x} loaded in the SPIR-V={}; so far programs={} not judged={} proven={} left open={} WRONG={} planted={} found={}",
                 wrong ? "WRONG" : judged ? "RIGHT" : "NOT_JUDGED", what, hash, descriptors.size(), written, never, judged ? fmt::format("{:#x}", loaded) : "?", counts.programs, counts.unjudged, counts.proven, counts.open,
                 counts.wrong, counts.planted, counts.found);
    }
}
} // namespace Vulkan::NeverLoadedCheck
