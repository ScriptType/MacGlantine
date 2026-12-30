// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// EDEN_NX2_DEP_CENSUS (the dump of a few frames) and EDEN_NX2_DEP_VERIFY (the check of the edges):
// diagnosis only, part of nx2_dep_edges.cpp (its anonymous namespace). See nx2_dep_census.h.

/// Presents the window stays open (KK dumps 3; the slack covers the queue depth).
constexpr u64 WINDOW_PRESENTS = 12;

const char* TriggerPath() noexcept {
    static const char* const path = [] {
        if (EdgesMode()) {
            return static_cast<const char*>(nullptr); // the edges take the machinery
        }
        const char* const census = std::getenv("EDEN_NX2_DEP_CENSUS");
        return census != nullptr && census[0] != '\0' ? census : nullptr;
    }();
    return path;
}

/// One operation as a line of the dump.
void CensusWriteOp(Op& op) {
    auto& acc = op.acc;
    const auto tie = [](const Access& a) {
        return std::tie(a.type, a.key, a.begin, a.end, a.reach_end, a.layer_begin, a.layer_end,
                        a.write, a.unproven);
    };
    std::sort(acc.begin(), acc.end(),
              [&](const Access& a, const Access& b) { return tie(a) < tie(b); });
    acc.erase(std::unique(acc.begin(), acc.end(),
                          [&](const Access& a, const Access& b) { return tie(a) == tie(b); }),
              acc.end());
    std::string line;
    line.reserve(96 + acc.size() * 56);
    char buf[256];
    std::snprintf(buf, sizeof(buf),
                  "{\"t\":%u,\"k\":\"%c\",\"d\":%u,\"nd\":%u,\"ic\":%u,\"ru\":%u,\"au\":%d,"
                  "\"tf\":%d,\"a\":[",
                  op.tag, op.kind, op.draws, op.no_desc, op.incomplete, op.reused,
                  op.att_unknown ? 1 : 0, op.tf ? 1 : 0);
    line += buf;
    bool first = true;
    for (const Access& a : acc) {
        // [type, key, begin, end, reach_end, write, unproven, layer_begin, layer_end]
        std::snprintf(buf, sizeof(buf), "%s[%u,%llu,%llu,%llu,%llu,%d,%d,%u,%u]",
                      first ? "" : ",", static_cast<u32>(a.type),
                      static_cast<unsigned long long>(a.key),
                      static_cast<unsigned long long>(a.begin),
                      static_cast<unsigned long long>(a.end),
                      static_cast<unsigned long long>(a.reach_end), a.write ? 1 : 0,
                      a.unproven ? 1 : 0, a.layer_begin, a.layer_end);
        line += buf;
        first = false;
    }
    line += "]}\n";
    std::fwrite(line.data(), 1, line.size(), out);
    acc.clear();
}

/// EDEN_NX2_DEP_VERIFY: operation `op` got `handed` (and `flags`) from the tracker; every
/// earlier operation its census accesses `slow` conflict with must be one it is ordered after.
void VerifyCommand(bool new_op, u32 op, std::span<const u32> handed, u32 flags,
                   std::span<const Access> slow) {
    Verify& v = cb->verify;
    if (v.after.size() <= op) {
        v.after.resize(op + 1);
        v.kinds.resize(op + 1, '?');
    }
    v.kinds[op] = cb->op.kind;
    const size_t words = op / 64 + 1;
    if (v.after[op].size() < words) {
        v.after[op].resize(words, 0);
    }
    const auto merge = [&](u32 p) {
        if (p == 0 || p >= op) {
            return;
        }
        std::vector<u64>& mine = v.after[op];
        mine[p / 64] |= u64{1} << (p % 64);
        const std::vector<u64>& theirs = v.after[p];
        for (size_t i = 0; i < theirs.size() && i < mine.size(); ++i) {
            mine[i] |= theirs[i];
        }
    };
    if (new_op) {
        merge(v.sync);
    }
    for (const u32 p : handed) {
        merge(p);
    }
    if ((flags & (DEP_FLAG_FULL | DEP_FLAG_WAIT_ALL)) != 0) {
        std::vector<u64>& mine = v.after[op];
        for (u32 p = 1; p < op; ++p) {
            mine[p / 64] |= u64{1} << (p % 64);
        }
    }
    if ((flags & DEP_FLAG_FULL) != 0) {
        v.sync = op;
    }
    const std::vector<u64>& mine = v.after[op];
    for (const Access& a : slow) {
        if (a.type == Access::Query) {
            continue; // the driver orders query slots itself
        }
        const u64 end = TrackedEnd(a);
        if (end <= a.begin) {
            continue;
        }
        const u64 sig = (a.key * 0x9E3779B97F4A7C15ULL) ^ (a.begin * 0xC2B2AE3D27D4EB4FULL) ^
                        (end * 0x165667B19E3779F9ULL) ^
                        ((u64{a.layer_begin} << 32 | a.layer_end) * 0x27D4EB2F165667C5ULL) ^
                        (u64{a.type} << 1 | (a.write ? 1 : 0));
        if (!cb->op_seen.insert(sig).second) {
            continue;
        }
        ++edge_stats.verify_checks;
        std::vector<Verify::Entry>& list = v.history[a.key * 4 + a.type];
        const bool image = a.type == Access::Image;
        for (const Verify::Entry& e : list) {
            if (e.op == op || !(e.write || a.write) || e.begin >= end || a.begin >= e.end) {
                continue;
            }
            if (image && !(e.layer_begin < a.layer_end && a.layer_begin < e.layer_end)) {
                continue;
            }
            if ((mine[e.op / 64] >> (e.op % 64) & 1) != 0) {
                continue;
            }
            if (edge_stats.verify_missing++ < 32) {
                LOG_ERROR(Render_Vulkan,
                          "dep edges verify: op {} ({}{}) misses producer op {} ({}): {} key "
                          "{:#x} [{:#x},{:#x}) layers [{},{}) {}{} against [{:#x},{:#x}) {}; "
                          "sync {} tracker:{}",
                          op, cb->op.kind, cb->op_full ? " full" : "", e.op,
                          e.op < v.kinds.size() ? v.kinds[e.op] : '?', image ? "image" : "buffer",
                          a.key, a.begin, end, a.layer_begin, a.layer_end,
                          a.write ? "write" : "read", a.strict ? " strict" : "", e.begin, e.end,
                          e.write ? "write" : "read", v.sync,
                          cb->tracker.Describe(a.key, a.type));
            }
        }
        list.push_back({a.begin, end, a.layer_begin, a.layer_end, op, a.write});
    }
}

/// RecordTick without the edges.
int CensusRecordTick() noexcept {
    if (record_phase == Phase::Done) {
        return 0;
    }
    const u64 present = Core::g_nx2_present_count.load(std::memory_order_relaxed);
    if (record_phase == Phase::Waiting) {
        if (access(TriggerPath(), F_OK) != 0) {
            return 0;
        }
        record_phase = Phase::Open;
        record_stop_present = present + WINDOW_PRESENTS;
        return 1;
    }
    if (present < record_stop_present) {
        return 0;
    }
    record_phase = Phase::Done;
    return -1;
}

/// WorkerStart without the edges.
void CensusWorkerStart() {
#ifdef __APPLE__
    for (u32 i = 0, n = _dyld_image_count(); i < n && set_tag == nullptr; ++i) {
        const char* const name = _dyld_get_image_name(i);
        if (name == nullptr || std::strstr(name, "libvulkan_kosmickrisp") == nullptr) {
            continue;
        }
        if (void* const handle = dlopen(name, RTLD_LAZY | RTLD_NOLOAD)) {
            set_tag = reinterpret_cast<SetTagFn>(dlsym(handle, "kk_seq_set_tag"));
        }
    }
#endif
    const std::string path = std::string{TriggerPath()} + ".dep.jsonl";
    out = std::fopen(path.c_str(), "w");
    worker_tid = pthread_self();
    next_tag = 1;
    ops_written = 0;
    cbs.fill(CbState{});
    cb = &cbs[0];
    use_clock = 0;
    cur_tag = 0;
    pass_attach.clear();
    pass_attach_set = false;
    draw_attach.reset();
    last_draw_attach.reset();
    last_draw_attach_tag = 0;
    pending_render_reads.clear();
    dispatch_attach.reset();
    dispatch_sticky = false;
    if (out != nullptr) {
        std::fprintf(out, "{\"start\":1,\"present\":%llu,\"driver_tags\":%d}\n",
                     static_cast<unsigned long long>(
                         Core::g_nx2_present_count.load(std::memory_order_relaxed)),
                     set_tag != nullptr ? 1 : 0);
    }
    LOG_INFO(Render_Vulkan, "dep census: window open, {} (driver tags {})", path,
             set_tag != nullptr ? "on" : "MISSING");
    g_on.store(true, std::memory_order_release);
}

/// Only the census window ends: the edges stay on until the renderer goes.
void CensusWorkerStop() {
    for (CbState& state : cbs) {
        WriteOp(state.op);
    }
    g_on.store(false, std::memory_order_release);
    if (set_tag != nullptr) {
        set_tag(0);
    }
    if (out != nullptr) {
        std::fprintf(out, "{\"stop\":1,\"present\":%llu,\"ops\":%llu,\"tags\":%u}\n",
                     static_cast<unsigned long long>(
                         Core::g_nx2_present_count.load(std::memory_order_relaxed)),
                     static_cast<unsigned long long>(ops_written), next_tag - 1);
        std::fclose(out);
        out = nullptr;
    }
    LOG_INFO(Render_Vulkan, "dep census: window closed, {} operations", ops_written);
}
