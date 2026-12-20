// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <array>
#include <span>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <map>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <dlfcn.h>
#include <pthread.h>
#include <unistd.h>
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif

#include "common/logging.h"
#include "core/core.h"
#include "video_core/nx2_coh_census.h"
#include "video_core/nx2_dep_census.h"

namespace VideoCommon::DepCensus {

std::atomic<bool> g_on{false};
thread_local VkCommandBuffer t_cmd = VK_NULL_HANDLE;

namespace {

/// Presents the window stays open (KK dumps 3; the slack covers the queue depth).
constexpr u64 WINDOW_PRESENTS = 12;
constexpr u64 WHOLE = ~u64{0};

/// EDEN_NX2_DEP_EDGES=off|safe|full (read once; default full): 0 off,
/// 1 safe, 2 full
u32 EdgeLevelEnv() noexcept {
    static const u32 level = [] {
        const char* const value = std::getenv("EDEN_NX2_DEP_EDGES");
        if (value == nullptr || value[0] == '\0') {
            return 2U;
        }
        if (std::strcmp(value, "safe") == 0 || std::strcmp(value, "1") == 0) {
            return 1U;
        }
        if (std::strcmp(value, "full") == 0 || std::strcmp(value, "2") == 0) {
            return 2U;
        }
        return 0U;
    }();
    return level;
}

bool EdgesMode() noexcept {
    return EdgeLevelEnv() != 0;
}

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

// KK 0209 (kk_cmd_buffer.h enum kk_dep_kind, KK_DEP_FLAG_*)
enum DepKind : u32 {
    KindAdd = 0, ///< not a driver kind: more producers of the open pass (kk_dep_add)
    KindPass = 1,
    KindDispatch = 3,
    KindCopy = 4,
    KindFill = 5,
    KindClear = 6,
    KindBlit = 7,
    KindResolve = 8,
    KindQuery = 9,
};
constexpr u32 DEP_FLAG_FULL = 1;
constexpr u32 DEP_FLAG_WAIT_ALL = 2;
constexpr size_t MAX_PRODUCERS = 64;
using DepBeginFn = u32 (*)(VkCommandBuffer);
using DepOpFn = void (*)(VkCommandBuffer, u32, u32, const u32*, u32, u32);
using DepAddFn = void (*)(VkCommandBuffer, const u32*, u32, u32);
/// kk_dep_view: a view's image handle and {first level, levels, first layer, layers}
using DepViewFn = void (*)(VkImageView, u64*, u32*);
DepBeginFn dep_begin = nullptr;
DepOpFn dep_op = nullptr;
DepAddFn dep_add = nullptr;
DepViewFn dep_view = nullptr;

// Recording thread
enum class Phase { Waiting, Open, Done };
Phase record_phase = Phase::Waiting;
u64 record_stop_present = 0;

// Worker thread (all below only on worker_tid while g_on)
using SetTagFn = void (*)(u32);
SetTagFn set_tag = nullptr;
pthread_t worker_tid{};
std::FILE* out = nullptr;
u32 next_tag = 1;
u64 ops_written = 0;

struct Op {
    u32 tag = 0;
    char kind = 0; ///< R render pass, D dispatch, C copy, F fill, L clear, B blit, S resolve, Q query
    u32 draws = 0;
    u32 no_desc = 0;       ///< draws/dispatches without a captured descriptor list (helpers)
    u32 incomplete = 0;    ///< ... with a capture that missed a descriptor
    u32 reused = 0;        ///< draws without a capture of their own that took the previous one
    bool att_unknown = false; ///< render pass begun without its attachments
    bool tf = false;          ///< transform feedback (writes of bound feedback buffers added)
    bool open = false;
    std::vector<Access> acc;
};

std::vector<Access> pass_attach;
bool pass_attach_set = false;
std::shared_ptr<Capture> draw_attach;
std::shared_ptr<Capture> last_draw_attach;
u32 last_draw_attach_tag = 0; ///< the render op whose draw consumed last_draw_attach
VkCommandBuffer last_draw_attach_cmd = VK_NULL_HANDLE; ///< ... and its command buffer
/// Reads begun outside a pass that belong to the next render pass's draws (conditional rendering).
std::vector<Access> pending_render_reads;
std::shared_ptr<Capture> dispatch_attach;
bool dispatch_sticky = false; ///< kept for the following dispatch calls until other work

constexpr u64 SPAN_GRANULES = 16;

/// EDEN_NX2_DEP_EDGES: per command buffer, the earlier operations' accesses still relevant.
/// Reads and writes are kept apart: a read only looks at writes. Buffer ranges of up to
/// SPAN_GRANULES granules hang in the list of every granule they touch, longer ones and images
/// in their resource's long lists; every entry also hangs in its resource's list. A write
/// kills the entries it covers: the writer itself waited for them, later work waiting for the
/// writer waits for them too. An operation's accesses inside one granule grow one entry per
/// granule and kind (their hull) instead of adding entries. No allocation after warm-up (a hash
/// table with generation stamps over two arenas).
class Tracker {
public:
    void Reset() {
        if (++gen == 0) {
            for (Slot& slot : slots) {
                slot.gen = 0;
            }
            gen = 1;
        }
        used = 0;
        entries.clear();
        nodes.clear();
    }

    /// Calls found(op, inexact_write) for every earlier operation the access conflicts with (a
    /// write on either side; possibly more than once), then records the access for `op`.
    template <typename F>
    void Track(const Access& a, u64 end, bool inexact, u32 op, F&& found) {
        if (slots.empty()) {
            slots.resize(1024);
        }
        if ((used + SPAN_GRANULES + 2) * 2 > slots.size()) {
            Grow();
        }
        const bool buffer = a.type == Access::Buffer;
        const u64 g0 = a.begin >> GRANULE_SHIFT;
        const u64 g1 = end == WHOLE ? WHOLE : (end - 1) >> GRANULE_SHIFT;
        const bool wide = !buffer || g1 - g0 >= SPAN_GRANULES;
        const u32 res = Find(a.key, WHOLE - a.type);
        const u32 kind = a.write ? 1 : 0;
        const auto visit = [&](Entry& e) {
            if (e.begin >= end || a.begin >= e.end) {
                return;
            }
            if (!buffer && !(e.layer_begin < a.layer_end && a.layer_begin < e.layer_end)) {
                return;
            }
            if (e.op != op) {
                found(e.op, e.write && e.inexact);
            }
            if (a.write && a.begin <= e.begin && e.end <= end &&
                (buffer || (a.layer_begin <= e.layer_begin && e.layer_end <= a.layer_end))) {
                e.op = 0;
            }
        };
        // Entry lists (the resource's, by all or by long entries); dead entries leave them here
        const auto walk = [&](u32& head, u32 Entry::* next) {
            u32* link = &head;
            while (*link != 0) {
                Entry& e = entries[*link - 1];
                if (e.op == 0) {
                    *link = e.*next;
                    continue;
                }
                visit(e);
                link = &(e.*next);
            }
        };
        const auto walk_nodes = [&](u32& head) {
            u32* link = &head;
            while (*link != 0) {
                Node& node = nodes[*link - 1];
                Entry& e = entries[node.entry];
                if (e.op == 0) {
                    *link = node.next;
                    continue;
                }
                visit(e);
                link = &node.next;
            }
        };
        // A read conflicts with writes, a write with both
        for (u32 other = a.write ? 0 : 1; other < 2; ++other) {
            if (wide) {
                walk(slots[res].all[other], &Entry::next);
            } else {
                walk(slots[res].wide[other], &Entry::next_wide);
                for (u64 g = g0; g <= g1; ++g) {
                    walk_nodes(slots[Find(a.key, g)].all[other]);
                }
            }
        }
        // The same access of the same operation again, right after the first: nothing new
        if (const u32 head = slots[res].all[kind]; head != 0) {
            const Entry& e = entries[head - 1];
            if (e.op == op && e.begin == a.begin && e.end == end &&
                e.layer_begin == a.layer_begin && e.layer_end == a.layer_end) {
                return;
            }
        }
        if (!wide && g0 == g1) {
            // Inside one granule: the operation's entry of this kind there grows to the hull
            if (const u32 n = slots[Find(a.key, g0)].all[kind]; n != 0) {
                Entry& e = entries[nodes[n - 1].entry];
                if (e.op == op && e.begin >> GRANULE_SHIFT == g0 &&
                    (e.end - 1) >> GRANULE_SHIFT == g0) {
                    e.begin = (std::min)(e.begin, a.begin);
                    e.end = (std::max)(e.end, end);
                    e.inexact |= inexact;
                    return;
                }
            }
        }
        entries.push_back({a.begin, end, a.layer_begin, a.layer_end, op, slots[res].all[kind],
                           wide ? slots[res].wide[kind] : 0U, a.write, inexact});
        const u32 index = static_cast<u32>(entries.size());
        slots[res].all[kind] = index;
        if (wide) {
            slots[res].wide[kind] = index;
            return;
        }
        for (u64 g = g0; g <= g1; ++g) {
            Slot& slot = slots[Find(a.key, g)];
            nodes.push_back({index - 1, slot.all[kind]});
            slot.all[kind] = static_cast<u32>(nodes.size());
        }
    }

    /// EDEN_NX2_DEP_VERIFY: the resource's entries, newest first (writes, then reads), as text
    std::string Describe(u64 key, u8 type) {
        std::string text;
        const u32 res = Find(key, WHOLE - type);
        for (u32 kind = 2; kind-- > 0;) {
            u32 count = 0;
            for (u32 i = slots[res].all[kind]; i != 0 && count < 8;
                 i = entries[i - 1].next, ++count) {
                const Entry& e = entries[i - 1];
                char line[96];
                std::snprintf(line, sizeof(line), " [op %u %s%s %llx-%llx]", e.op,
                              e.write ? "w" : "r", e.inexact ? " inexact" : "",
                              static_cast<unsigned long long>(e.begin),
                              static_cast<unsigned long long>(e.end));
                text += line;
            }
        }
        return text;
    }

private:
    struct Entry {
        u64 begin;
        u64 end;
        u32 layer_begin;
        u32 layer_end;
        u32 op;        ///< 0: dead
        u32 next;      ///< the resource's next entry of the kind (index + 1, 0: none)
        u32 next_wide; ///< the resource's next long entry of the kind
        bool write;
        bool inexact; ///< a write of guessed size
    };
    struct Node {
        u32 entry;
        u32 next; ///< index + 1, 0: none
    };
    /// (key, WHOLE - type) -> the resource's entries (all, and the long ones) by kind (0 read,
    /// 1 write); (key, granule) -> the granule's nodes by kind (in `all`)
    struct Slot {
        u64 a = 0;
        u64 b = 0;
        u32 gen = 0;
        std::array<u32, 2> all{};
        std::array<u32, 2> wide{};
    };

    static u64 Hash(u64 a, u64 b) noexcept {
        return ((a * 0x9E3779B97F4A7C15ULL) ^ (b * 0xC2B2AE3D27D4EB4FULL)) >> 24;
    }

    u32 Find(u64 a, u64 b) {
        const u64 mask = slots.size() - 1;
        for (u64 i = Hash(a, b) & mask;; i = (i + 1) & mask) {
            Slot& slot = slots[i];
            if (slot.gen != gen) {
                slot = {a, b, gen, {}, {}};
                ++used;
                return static_cast<u32>(i);
            }
            if (slot.a == a && slot.b == b) {
                return static_cast<u32>(i);
            }
        }
    }

    void Grow() {
        std::vector<Slot> old(slots.size() * 2);
        old.swap(slots);
        const u64 mask = slots.size() - 1;
        for (const Slot& slot : old) {
            if (slot.gen != gen) {
                continue;
            }
            u64 i = Hash(slot.a, slot.b) & mask;
            while (slots[i].gen == gen) {
                i = (i + 1) & mask;
            }
            slots[i] = slot;
        }
    }

    std::vector<Slot> slots;
    std::vector<Entry> entries;
    std::vector<Node> nodes;
    u32 gen = 1;
    size_t used = 0;
};

/// EDEN_NX2_DEP_VERIFY: the census accesses of the command buffer so far, and per operation the
/// earlier operations it is ordered after through the edges handed on (a bit per tag).
struct Verify {
    struct Entry {
        u64 begin;
        u64 end;
        u32 layer_begin;
        u32 layer_end;
        u32 op;
        bool write;
    };
    std::unordered_map<u64, std::vector<Entry>> history; ///< by key and type
    std::vector<std::vector<u64>> after;
    std::vector<char> kinds; ///< per tag
    u32 sync = 0; ///< the last unknown operation: every later one waits for it

    void Reset() {
        history.clear();
        after.clear();
        kinds.clear();
        sync = 0;
    }
};

struct BoundBuffer {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceSize offset = 0;
    VkDeviceSize size = WHOLE;
};
/// Per command buffer (the main one and the upload one interleave on the worker): the open
/// operation and the bound vertex, index and transform feedback buffers.
struct CbState {
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    u64 use = 0;
    Op op;
    BoundBuffer index_buffer;
    VkIndexType index_type = VK_INDEX_TYPE_UINT16;
    std::array<BoundBuffer, 32> vertex_buffers{};
    std::array<BoundBuffer, 4> tf_buffers{};
    /// EDEN_NX2_DEP_EDGES: begun under the edges with the driver in dependency mode for it
    bool active = false;
    /// EDEN_NX2_DEP_EDGES: its recording ended (the state may serve another command buffer)
    bool ended = false;
    /// The operation tags handed to the driver so far (per command buffer, from 1)
    u32 edge_tags = 0;
    Tracker tracker;
    /// Per producer tag: the operation it was last handed to
    std::vector<u32> prod_seen;
    /// The open operation was handed DEP_FLAG_FULL
    bool op_full = false;
    /// The pass one of whose draws had a complete descriptor capture
    u32 captured_tag = 0;
    /// The vertex bindings changed since the draw that last noted them, for pass vb_tag
    bool vb_dirty = true;
    u32 vb_tag = 0;
    /// The draws' descriptor, index, vertex, indirect, count and predicate ranges and the
    /// sampled views (lo = VIEW_SLOT) the open pass noted
    struct DrawSlot {
        u64 key = 0;
        u64 lo = 0;
        u64 hi = 0;
        u32 tag = 0;
        u32 recording = 0;
        bool strict = false;
    };
    std::array<DrawSlot, 1024> draw_cache{};
    /// Counts the recordings of this command buffer (tags start over with each)
    u32 recording = 0;
    /// The conditional rendering predicate read by draws until it ends (census form and raw)
    std::vector<Access> cond_reads;
    std::vector<std::pair<VkBuffer, VkDeviceSize>> cond_raw;
    /// EDEN_NX2_DEP_VERIFY: signatures of the open operation's census accesses already checked
    std::unordered_set<u64> op_seen;
    Verify verify;
};
std::array<CbState, 8> cbs{};
CbState* cb = &cbs[0];
u64 use_clock = 0;
u32 cur_tag = 0; ///< the tag the driver holds

/// EDEN_NX2_DEP_EDGES: the command being hooked has accesses that are not all known
bool cmd_full = false;
/// Why the next DEP_FLAG_FULL is handed on (edge_stats.full_by; reset by EmitEdges)
enum FullWhy : u8 {
    WhyOther,              ///< an incomplete helper capture, a draw outside a hooked pass
    WhyPassNoAttach,       ///< a pass begin without its attachment list
    WhyDrawIncomplete,     ///< a draw whose capture missed a descriptor
    WhyDrawWrites,         ///< a draw that writes a buffer or image
    WhyDrawNoCapture,      ///< a draw without descriptors, none captured in its pass before it
    WhyDispatchIncomplete, ///< a dispatch whose capture missed a descriptor
    WhyDispatchNoCapture,  ///< a dispatch without capture (a helper's)
    WhyTransformFeedback,  ///< a pass that writes buffers by transform feedback
};
u8 full_why = WhyOther;
std::vector<u32> producers;
/// ... the next draw's capture verdict and new accesses, the next dispatch's accesses
u8 draw_flags = 0;
/// The next draw's descriptor payload (WorkerDrawPayload); the entries stay valid until the
/// payload ring comes round (UpdateDescriptorQueue: frames later)
struct DrawPayload {
    const u8* kinds = nullptr;
    const u8* entries = nullptr;
    u32 count = 0;
    u32 stride = 0;
} draw_payload;
/// DrawSlot::lo of a view (no granule index gets there)
constexpr u64 VIEW_SLOT = ~u64{0} - 1;
std::vector<Access> dispatch_accesses;
bool dispatch_accesses_set = false;
bool dispatch_accesses_complete = false;
bool dispatch_accesses_sticky = false;
std::vector<Access> fast_list;
bool mode_warned = false;

struct EdgeStats {
    u64 cbs = 0;
    u64 inactive_cbs = 0;
    u64 ops = 0;
    u64 draws = 0;
    u64 adds = 0;
    u64 producers = 0;
    u64 full = 0;
    u64 full_by[8] = {}; ///< by FullWhy
    u64 wait_all = 0;
    u64 strict_inexact = 0;
    u64 orphan_draws = 0;
    u64 evicted_active = 0;
    u64 taken_over = 0; ///< command buffer states handed to another handle
    u64 verify_checks = 0;
    u64 verify_missing = 0;
    u64 verify_no_reference = 0; ///< dispatches without a complete census capture
} edge_stats;

std::mutex window_mutex;
std::unordered_map<u64, std::pair<u64, u64>> window_bases; ///< handle -> host base, size
/// Bumped (under the mutex) when the windows change: the per-thread lookup cache below is
/// valid for one value.
std::atomic<u64> window_epoch{1};
/// How many registered windows hash to each cell: a buffer whose cell is 0 is no window (most
/// buffers both hot threads ask about), without lock or cache.
std::array<std::atomic<u32>, 4096> window_filter{};
size_t WindowCell(u64 handle) noexcept {
    return (handle * 0x9E3779B97F4A7C15ULL) >> 52;
}
struct WindowCache {
    struct Slot {
        u64 handle = 0;
        u64 base = 0;
        u64 size = 0;
        bool window = false;
    };
    u64 epoch = 0;
    std::array<Slot, 64> slots{};
};
thread_local WindowCache t_window_cache;

bool OnWorker() noexcept {
    return pthread_equal(pthread_self(), worker_tid) != 0;
}

u64 Key(VkBuffer buffer) noexcept {
    return reinterpret_cast<u64>(buffer);
}
u64 Key(VkImage image) noexcept {
    return reinterpret_cast<u64>(image);
}

Access BufferAccess(VkBuffer buffer, u64 begin, u64 end, bool write) {
    Access access{Key(buffer), begin, end, end, 0, 0, Access::Buffer, write, false};
    KeyBuffer(access);
    return access;
}

Access ImageAccess(VkImage image, u64 level, u64 levels, u32 layer, u32 layers, bool write) {
    const u64 level_end = levels == VK_REMAINING_MIP_LEVELS ? WHOLE : level + levels;
    const u32 layer_end = layers == VK_REMAINING_ARRAY_LAYERS ? ~0U : layer + layers;
    return Access{Key(image), level, level_end, level_end, layer, layer_end, Access::Image, write,
                  false};
}

void WriteOp(Op& op) {
    if (!op.open) {
        return;
    }
    op.open = false;
    ++ops_written;
    if (out == nullptr) {
        op.acc.clear();
        return;
    }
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

/// Selects the state of the command buffer the hook records into (t_cmd); its open operation
/// gets its tag back if another command buffer's operation took the driver's.
/// EDEN_NX2_DEP_EDGES: a new recording in this state: nothing of the last one matters (the
/// driver ends every command buffer drained). The containers keep their memory; the draw
/// cache is told apart by `recording`.
void ResetRecording(CbState& state) {
    state.op.acc.clear();
    std::vector<Access> acc;
    acc.swap(state.op.acc);
    state.op = Op{};
    state.op.acc.swap(acc);
    state.index_buffer = {};
    state.index_type = VK_INDEX_TYPE_UINT16;
    state.vertex_buffers.fill({});
    state.tf_buffers.fill({});
    state.edge_tags = 0;
    state.tracker.Reset();
    std::fill(state.prod_seen.begin(), state.prod_seen.end(), 0U);
    state.op_full = false;
    state.captured_tag = 0;
    state.vb_dirty = true;
    state.vb_tag = 0;
    if (++state.recording == 0) {
        // Wrapped: no slot of an earlier recording may pass for this one's
        state.draw_cache.fill({});
        state.recording = 1;
    }
    state.cond_reads.clear();
    state.cond_raw.clear();
    state.op_seen.clear();
    state.verify.Reset();
}

void Select() {
    if (cb->cmd == t_cmd && set_tag == nullptr) {
        cb->use = ++use_clock;
        return;
    }
    CbState* found = nullptr;
    CbState* lru = &cbs[0];
    CbState* ended = nullptr;
    for (CbState& state : cbs) {
        if (state.cmd == t_cmd) {
            found = &state;
            break;
        }
        if (state.use < lru->use) {
            lru = &state;
        }
        if (state.ended && (ended == nullptr || state.use > ended->use)) {
            ended = &state;
        }
    }
    if (found == nullptr) {
        if (ended != nullptr) {
            // EDEN_NX2_DEP_EDGES: the command buffer that ended last hands its state on, with
            // the memory of its tracker, draw cache and lists (warm; the handles of the pool
            // come round far more slowly than there are states)
            ++edge_stats.taken_over;
            ResetRecording(*ended);
            ended->active = false;
            ended->ended = false;
            found = ended;
        } else {
            WriteOp(lru->op);
            if (lru->active) {
                ++edge_stats.evicted_active;
            }
            *lru = CbState{};
            found = lru;
        }
        found->cmd = t_cmd;
    }
    cb = found;
    cb->use = ++use_clock;
    if (cb->op.open && cur_tag != cb->op.tag && set_tag != nullptr) {
        set_tag(cb->op.tag);
        cur_tag = cb->op.tag;
    }
}

void OpenOp(char kind) {
    WriteOp(cb->op);
    if (kind != 'D' && dispatch_sticky) {
        dispatch_attach.reset();
        dispatch_sticky = false;
    }
    cb->op.tag = EdgesMode() ? ++cb->edge_tags : next_tag++;
    cb->op.kind = kind;
    cb->op_full = false;
    if (EdgesMode()) {
        if (kind != 'D' && dispatch_accesses_sticky) {
            dispatch_accesses_set = false;
            dispatch_accesses_sticky = false;
        }
        // A new pass: what a skipped draw of the last one left behind is not its own (other
        // operations, also the upload command buffer's, come between a draw's capture and
        // the draw)
        if (kind == 'R') {
            draw_flags = 0;
            draw_payload = {};
        }
    }
    cb->op.draws = 0;
    cb->op.no_desc = 0;
    cb->op.incomplete = 0;
    cb->op.reused = 0;
    cb->op.att_unknown = false;
    cb->op.tf = false;
    cb->op.open = true;
    cb->op.acc.clear();
    cb->op_seen.clear();
    if (kind == 'R' && !pending_render_reads.empty()) {
        cb->op.acc.insert(cb->op.acc.end(), pending_render_reads.begin(), pending_render_reads.end());
        pending_render_reads.clear();
    }
    if (set_tag != nullptr) {
        set_tag(cb->op.tag);
        cur_tag = cb->op.tag;
    }
}

/// A copy command's operation. EDEN_NX2_DEP_EDGES: the copies of a command buffer that follow
/// each other are one operation (the driver records them into one encoder anyway, where the
/// barriers between them order them; a copy that lands in a new encoder follows the previous
/// encoder of its operation), which keeps the tracker's lists short.
void OpenCopyOp() {
    if (!(EdgesMode() && cb->op.open && cb->op.kind == 'C')) {
        OpenOp('C');
    }
}

void AddCapture(const Capture& capture) {
    cb->op.acc.insert(cb->op.acc.end(), capture.accesses.begin(), capture.accesses.end());
    if (!capture.complete) {
        ++cb->op.incomplete;
        cmd_full = true;
    }
}

/// A draw outside any pass the census saw begin: its own render op, attachments unknown.
void EnsureRenderOp() {
    if (!cb->op.open || cb->op.kind != 'R') {
        OpenOp('R');
        cb->op.att_unknown = true;
        cmd_full = true;
    }
}

void AddIndirect(VkBuffer buffer, VkDeviceSize offset, u32 count, u32 stride, u32 size) {
    if (buffer == VK_NULL_HANDLE) {
        return;
    }
    const u64 bytes = count <= 1 ? size : u64{stride} * (count - 1) + size;
    cb->op.acc.push_back(BufferAccess(buffer, offset, offset + bytes, false));
}


// ---- EDEN_NX2_DEP_EDGES -------------------------------------------------------------------

void EdgeStatsLine() {
    LOG_INFO(Render_Vulkan,
             "dep edges: presents {} cbs {} (inactive {}) ops {} draws {} adds {} producers {} "
             "full {} (pass_no_attach {} draw_incomplete {} draw_writes {} draw_no_capture {} "
             "dispatch_incomplete {} dispatch_no_capture {} transform_feedback {} other {}) "
             "wait_all {} strict_inexact {} orphan_draws {} evicted_active {} taken_over {} verify_checks {} "
             "verify_no_reference {} verify_missing {}",
             Core::g_nx2_present_count.load(std::memory_order_relaxed), edge_stats.cbs,
             edge_stats.inactive_cbs, edge_stats.ops, edge_stats.draws, edge_stats.adds,
             edge_stats.producers, edge_stats.full, edge_stats.full_by[WhyPassNoAttach],
             edge_stats.full_by[WhyDrawIncomplete], edge_stats.full_by[WhyDrawWrites],
             edge_stats.full_by[WhyDrawNoCapture], edge_stats.full_by[WhyDispatchIncomplete],
             edge_stats.full_by[WhyDispatchNoCapture], edge_stats.full_by[WhyTransformFeedback],
             edge_stats.full_by[WhyOther], edge_stats.wait_all,
             edge_stats.strict_inexact, edge_stats.orphan_draws, edge_stats.evicted_active,
             edge_stats.taken_over,
             edge_stats.verify_checks, edge_stats.verify_no_reference,
             edge_stats.verify_missing);
}

/// The end the tracker uses: a guessed storage size counts as far as proven, else to the end
/// of its bound range (reach_end is the end then), which the driver's bounds checks enforce.
u64 TrackedEnd(const Access& a) noexcept {
    return a.type != Access::Buffer ? a.end : a.reach_end;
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

/// Tracks `list` for the open operation and hands the driver what is new: `kind` names the
/// operation's command (kk_dep_op), KindAdd adds to the open pass (kk_dep_add). `slow`: the
/// census accesses of the same command (EDEN_NX2_DEP_VERIFY).
void EmitEdges(u32 kind, std::span<const Access> list, u32 flags, std::span<const Access> slow) {
    producers.clear();
    const u32 op = cb->op.tag;
    if (cb->prod_seen.size() <= op) {
        cb->prod_seen.resize(op + 256, 0);
    }
    bool strict_inexact = false;
    for (const Access& a : list) {
        if (a.type == Access::Query) {
            continue; // the driver orders query slots itself
        }
        const u64 end = TrackedEnd(a);
        if (end <= a.begin) {
            continue;
        }
        const bool inexact =
            a.write && a.type == Access::Buffer && (a.unproven || end == WHOLE);
        cb->tracker.Track(a, end, inexact, op, [&](u32 producer, bool inexact_write) {
            strict_inexact |= a.strict && inexact_write;
            if (cb->prod_seen[producer] != op) {
                cb->prod_seen[producer] = op;
                producers.push_back(producer);
            }
        });
    }
    if (strict_inexact) {
        // Index, indirect, count or predicate data from a write of guessed size
        flags |= DEP_FLAG_WAIT_ALL;
        ++edge_stats.strict_inexact;
    }
    if (producers.size() > MAX_PRODUCERS) {
        flags |= DEP_FLAG_WAIT_ALL;
    }
    if (EdgesVerify()) {
        VerifyCommand(kind != KindAdd, op, producers, flags, slow);
    }
    if ((flags & DEP_FLAG_WAIT_ALL) != 0) {
        ++edge_stats.wait_all;
        if (producers.size() > MAX_PRODUCERS) {
            producers.clear(); // waiting for all earlier work covers them
        }
    }
    edge_stats.producers += producers.size();
    if (kind != KindAdd) {
        ++edge_stats.ops;
        cb->op_full = (flags & DEP_FLAG_FULL) != 0;
        const u8 why = std::exchange(full_why, u8{WhyOther});
        if (cb->op_full) {
            ++edge_stats.full;
            ++edge_stats.full_by[why];
        }
        dep_op(t_cmd, kind, op, producers.data(), static_cast<u32>(producers.size()), flags);
        return;
    }
    const u8 why = std::exchange(full_why, u8{WhyOther});
    if ((flags & DEP_FLAG_FULL) != 0) {
        if (cb->op_full) {
            flags &= ~DEP_FLAG_FULL; // the pass is unknown already
        } else {
            cb->op_full = true;
            ++edge_stats.full;
            ++edge_stats.full_by[why];
        }
    }
    if (!producers.empty() || flags != 0) {
        ++edge_stats.adds;
        dep_add(t_cmd, producers.data(), static_cast<u32>(producers.size()), flags);
    }
}

/// Hands the driver the hooked command's operation and producers; the command's accesses are
/// the open operation's not yet handed on (cb->op.acc, emptied).
void Emit(u32 kind) {
    if (!EdgesMode()) {
        return; // the census keeps the accesses for its dump
    }
    auto& acc = cb->op.acc;
    if (cb->active && dep_op != nullptr) {
        EmitEdges(kind, acc, cmd_full ? DEP_FLAG_FULL : 0, acc);
    }
    acc.clear();
    cmd_full = false;
    full_why = WhyOther;
}

/// EDEN_NX2_DEP_EDGES: a draw of the open pass. Its capture's verdict, the accesses the
/// recording thread found new for the pass, and the index, vertex, indirect, count and
/// predicate ranges (widened to granules, once per pass). `slow`: its census accesses.
void DrawEdges(VkBuffer indirect, VkDeviceSize offset, u32 draw_count, u32 stride,
               VkBuffer count_buffer, VkDeviceSize count_offset, bool indexed, u32 index_count,
               u32 first_index, std::span<const Access> slow) {
    const u8 verdict = std::exchange(draw_flags, u8{0});
    const DrawPayload payload = std::exchange(draw_payload, DrawPayload{});
    fast_list.clear();
    if (!cb->active || dep_add == nullptr) {
        return;
    }
    if (!cb->op.open || cb->op.kind != 'R') {
        // No pass begin was hooked for it: the driver has no operation for it either and
        // treats its pass as unknown
        ++edge_stats.orphan_draws;
        return;
    }
    ++edge_stats.draws;
    const u32 op = cb->op.tag;
    u32 flags = 0;
    const auto read = [&](VkBuffer buffer, u64 begin, u64 end, bool strict) {
        if (buffer == VK_NULL_HANDLE || end <= begin) {
            return;
        }
        if (end == WHOLE) {
            // An open-ended range (a binding without size, an indirect draw's indices): the
            // whole buffer, so the pass notes it once whatever the offsets of its draws
            begin = 0;
        }
        const u64 key = Key(buffer);
        const u64 lo = begin >> GRANULE_SHIFT;
        const u64 hi = end == WHOLE ? WHOLE : (end - 1) >> GRANULE_SHIFT;
        const u64 hash = (key * 0x9E3779B97F4A7C15ULL) ^ (lo * 0xC2B2AE3D27D4EB4FULL) ^
                         (hi * 0x165667B19E3779F9ULL);
        CbState::DrawSlot& slot = cb->draw_cache[hash >> 54];
        if (slot.key == key && slot.lo == lo && slot.hi == hi && slot.tag == op &&
            slot.recording == cb->recording && (slot.strict || !strict)) {
            return;
        }
        slot = {key, lo, hi, op, cb->recording, strict};
        Access access = BufferAccess(buffer, lo << GRANULE_SHIFT,
                                     hi == WHOLE ? WHOLE : (hi + 1) << GRANULE_SHIFT, false);
        access.strict = strict;
        fast_list.push_back(access);
    };
    if ((verdict & DRAW_CAPTURED) != 0) {
        // Its descriptor payload, entry by entry: the reads new to the pass. A write (a storage
        // buffer or image the shader stores to, any texel buffer) makes the pass unknown.
        bool complete = (verdict & DRAW_COMPLETE) != 0;
        bool writes = false;
        for (u32 i = 0; complete && i < payload.count; ++i) {
            const u8 kind = payload.kinds[i];
            const u8* const entry = payload.entries + size_t{i} * payload.stride;
            switch (kind & PAYLOAD_KIND_MASK) {
            case PAYLOAD_BUFFER: {
                VkDescriptorBufferInfo info;
                std::memcpy(&info, entry, sizeof(info));
                if (info.buffer == VK_NULL_HANDLE || info.range == 0) {
                    break;
                }
                if ((kind & PAYLOAD_WRITE) != 0) {
                    writes = true;
                    break;
                }
                // To the end of the bound range (the driver's bounds checks keep it there)
                read(info.buffer, info.offset,
                     info.range == VK_WHOLE_SIZE ? WHOLE : info.offset + info.range, false);
                break;
            }
            case PAYLOAD_VIEW: {
                VkDescriptorImageInfo info;
                std::memcpy(&info, entry, sizeof(info));
                if (info.imageView == VK_NULL_HANDLE) {
                    break;
                }
                if ((kind & PAYLOAD_WRITE) != 0) {
                    writes = true;
                    break;
                }
                // Once per pass and view; the driver names the view's image and range
                const u64 key = reinterpret_cast<u64>(info.imageView);
                CbState::DrawSlot& slot = cb->draw_cache[(key * 0x9E3779B97F4A7C15ULL) >> 54];
                if (slot.key == key && slot.lo == VIEW_SLOT && slot.tag == op &&
                    slot.recording == cb->recording) {
                    break;
                }
                slot = {key, VIEW_SLOT, 0, op, cb->recording, false};
                u64 image = 0;
                u32 range[4]{};
                dep_view(info.imageView, &image, range);
                const u64 level_end = u64{range[0]} + range[1];
                fast_list.push_back({image, range[0], level_end, level_end, range[2],
                                     range[2] + range[3], Access::Image, false, false});
                break;
            }
            case PAYLOAD_TEXEL: {
                VkBufferView view;
                std::memcpy(&view, entry, sizeof(view));
                writes |= view != VK_NULL_HANDLE;
                break;
            }
            default:
                complete = false;
                break;
            }
        }
        if (!complete || writes) {
            flags |= DEP_FLAG_FULL;
            full_why = !complete ? WhyDrawIncomplete : WhyDrawWrites;
        } else {
            cb->captured_tag = op;
        }
    } else if (cb->captured_tag != op) {
        // No descriptors of its own (a helper's draw) and none of the pass before it
        flags |= DEP_FLAG_FULL;
        full_why = WhyDrawNoCapture;
    }
    const bool direct = indirect == VK_NULL_HANDLE;
    if (indexed && cb->index_buffer.buffer != VK_NULL_HANDLE) {
        const u64 size = cb->index_type == VK_INDEX_TYPE_UINT32  ? 4
                         : cb->index_type == VK_INDEX_TYPE_UINT8 ? 1
                                                             : 2;
        if (direct) {
            const u64 begin = cb->index_buffer.offset + u64{first_index} * size;
            read(cb->index_buffer.buffer, begin, begin + u64{index_count} * size, true);
        } else {
            read(cb->index_buffer.buffer, cb->index_buffer.offset, WHOLE, true);
        }
    }
    if (cb->vb_dirty || cb->vb_tag != op) {
        cb->vb_dirty = false;
        cb->vb_tag = op;
        for (const BoundBuffer& vb : cb->vertex_buffers) {
            if (vb.buffer != VK_NULL_HANDLE) {
                read(vb.buffer, vb.offset, vb.size == WHOLE ? WHOLE : vb.offset + vb.size, false);
            }
        }
    }
    if (!direct) {
        const u32 size = indexed ? sizeof(VkDrawIndexedIndirectCommand)
                                 : sizeof(VkDrawIndirectCommand);
        const u64 bytes = draw_count <= 1 ? size : u64{stride} * (draw_count - 1) + size;
        read(indirect, offset, offset + bytes, true);
    }
    if (count_buffer != VK_NULL_HANDLE) {
        read(count_buffer, count_offset, count_offset + 4, true);
    }
    for (const auto& [buffer, cond_offset] : cb->cond_raw) {
        read(buffer, cond_offset, cond_offset + 4, true);
    }
    if (fast_list.empty() && flags == 0 && !EdgesVerify()) {
        return; // nothing new: most draws
    }
    EmitEdges(KindAdd, fast_list, flags, slow);
}

} // Anonymous namespace

bool Enabled() noexcept {
    return TriggerPath() != nullptr || EdgesMode();
}

u32 EdgeLevel() noexcept {
    return EdgeLevelEnv();
}

bool EdgesVerify() noexcept {
    static const bool on = [] {
        const char* const value = std::getenv("EDEN_NX2_DEP_VERIFY");
        return EdgesMode() && value != nullptr && value[0] == '1';
    }();
    return on;
}

void RegisterWindow(VkBuffer buffer, u64 host_base, u64 size) {
    std::scoped_lock lock{window_mutex};
    if (window_bases.insert_or_assign(reinterpret_cast<u64>(buffer), std::pair{host_base, size})
            .second) {
        window_filter[WindowCell(reinterpret_cast<u64>(buffer))].fetch_add(
            1, std::memory_order_release);
    }
    window_epoch.fetch_add(1, std::memory_order_release);
}

void UnregisterWindow(VkBuffer buffer) {
    // Called when the window is destroyed (DirectMemory::DestroyRetired: its last tick is free),
    // so the worker has recorded every command that names it
    std::scoped_lock lock{window_mutex};
    if (window_bases.erase(reinterpret_cast<u64>(buffer)) != 0) {
        window_filter[WindowCell(reinterpret_cast<u64>(buffer))].fetch_sub(
            1, std::memory_order_release);
    }
    window_epoch.fetch_add(1, std::memory_order_release);
}

void KeyBuffer(Access& access) {
    // Both hot threads ask for every buffer they note. A window is registered before any
    // command names its buffer and unregistered after the last one was recorded, so a zero
    // cell means: not a window.
    if (window_filter[WindowCell(access.key)].load(std::memory_order_acquire) == 0) {
        return;
    }
    // A per-thread cache in front of the map
    WindowCache& cache = t_window_cache;
    const u64 epoch = window_epoch.load(std::memory_order_acquire);
    if (cache.epoch != epoch) {
        cache.slots.fill({});
        cache.epoch = epoch;
    }
    WindowCache::Slot& slot = cache.slots[(access.key * 0x9E3779B97F4A7C15ULL) >> 58];
    if (slot.handle != access.key || access.key == 0) {
        std::scoped_lock lock{window_mutex};
        if (window_epoch.load(std::memory_order_relaxed) != epoch) {
            // Changed since the cache was validated: answer from the map, cache nothing
            const auto it = window_bases.find(access.key);
            if (it == window_bases.end()) {
                return;
            }
            const auto [base, size] = it->second;
            const auto rebase = [&](u64 value) { return value == WHOLE ? base + size : base + value; };
            access.key = 1;
            access.begin = base + access.begin;
            access.end = rebase(access.end);
            access.reach_end = rebase(access.reach_end);
            return;
        }
        const auto it = window_bases.find(access.key);
        slot.handle = access.key;
        slot.window = it != window_bases.end();
        if (slot.window) {
            slot.base = it->second.first;
            slot.size = it->second.second;
        }
    }
    if (!slot.window) {
        return;
    }
    const u64 base = slot.base;
    const u64 size = slot.size;
    const auto rebase = [&](u64 value) { return value == WHOLE ? base + size : base + value; };
    access.key = 1;
    access.begin = base + access.begin;
    access.end = rebase(access.end);
    access.reach_end = rebase(access.reach_end);
}

int RecordTick() noexcept {
    if (EdgesMode()) {
        // Open from the first submit on, never closed
        if (record_phase != Phase::Waiting) {
            return 0;
        }
        record_phase = Phase::Open;
        return 1;
    }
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

void WorkerStart() {
    if (EdgesMode()) {
#ifdef __APPLE__
        for (u32 i = 0, n = _dyld_image_count(); i < n && dep_op == nullptr; ++i) {
            const char* const name = _dyld_get_image_name(i);
            if (name == nullptr || std::strstr(name, "libvulkan_kosmickrisp") == nullptr) {
                continue;
            }
            if (void* const handle = dlopen(name, RTLD_LAZY | RTLD_NOLOAD)) {
                dep_begin = reinterpret_cast<DepBeginFn>(dlsym(handle, "kk_dep_begin"));
                dep_op = reinterpret_cast<DepOpFn>(dlsym(handle, "kk_dep_op"));
                dep_add = reinterpret_cast<DepAddFn>(dlsym(handle, "kk_dep_add"));
                dep_view = reinterpret_cast<DepViewFn>(dlsym(handle, "kk_dep_view"));
            }
        }
#endif
        if (dep_begin == nullptr || dep_op == nullptr || dep_add == nullptr ||
            dep_view == nullptr) {
            dep_begin = nullptr;
            dep_op = nullptr;
            dep_add = nullptr;
            dep_view = nullptr;
            LOG_ERROR(Render_Vulkan, "dep edges: the driver has no "
                                     "kk_dep_begin/kk_dep_op/kk_dep_add/kk_dep_view, off");
            return;
        }
        worker_tid = pthread_self();
        next_tag = 1;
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
        cmd_full = false;
        draw_flags = 0;
        draw_payload = {};
        dispatch_accesses_set = false;
        dispatch_accesses_sticky = false;
        edge_stats = {};
        LOG_INFO(Render_Vulkan, "dep edges: on, {}{} (EDEN_NX2_DEP_EDGES)",
                 EdgeLevel() == 2 ? "full" : "safe", EdgesVerify() ? ", verify" : "");
        g_on.store(true, std::memory_order_release);
        return;
    }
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

void FinalStats() noexcept {
    // A short run ends before the periodic line's first turn (every 8192 command buffers), and
    // in the edges mode nothing stops the census before the renderer goes. The worker is idle
    // by then; its counters are read as they are.
    if (EdgesMode() && edge_stats.cbs != 0) {
        EdgeStatsLine();
    }
}

void WorkerStop() {
    if (!g_on.load(std::memory_order_relaxed) || !OnWorker()) {
        return;
    }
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

void WorkerPassAttach(const std::vector<Access>& attachments) {
    if (!g_on.load(std::memory_order_relaxed) || !OnWorker()) {
        return;
    }
    pass_attach = attachments;
    pass_attach_set = true;
}

void WorkerAttach(const std::shared_ptr<Capture>& capture, bool compute, bool sticky) {
    if (!g_on.load(std::memory_order_relaxed) || !OnWorker()) {
        return;
    }
    if (compute) {
        dispatch_attach = capture;
        dispatch_sticky = sticky;
    } else {
        draw_attach = capture;
    }
}

void WorkerDrawPayload(const u8* kinds, const void* entries, u32 count, u32 stride, u8 flags) {
    if (!g_on.load(std::memory_order_relaxed) || !OnWorker()) {
        return;
    }
    draw_flags = flags;
    draw_payload = {kinds, static_cast<const u8*>(entries), count, stride};
}

void WorkerDispatchAccesses(const std::vector<Access>& accesses, bool complete, bool sticky) {
    if (!g_on.load(std::memory_order_relaxed) || !OnWorker()) {
        return;
    }
    dispatch_accesses.assign(accesses.begin(), accesses.end());
    dispatch_accesses_set = true;
    dispatch_accesses_complete = complete;
    dispatch_accesses_sticky = sticky;
}

void WorkerDispatchDone() {
    dispatch_accesses_set = false;
    dispatch_accesses_sticky = false;
    if (EdgesMode()) {
        dispatch_attach.reset(); // EDEN_NX2_DEP_VERIFY: the census capture of the same dispatch
        dispatch_sticky = false;
    }
}

/// EDEN_NX2_COH_CENSUS: what a vkCmdClearAttachments clears (a predicated one may not run: the
/// oracle takes it as run, but not as a known constant). Out of line: the hook keeps its shape.
[[gnu::noinline]] void CohClearAttachments(std::span<const VkClearAttachment> attachments,
                                           std::span<const VkClearRect> rects,
                                           bool predicated) noexcept {
    if (!CohCensus::on) {
        return;
    }
    for (const VkClearAttachment& attachment : attachments) {
        const bool color = (attachment.aspectMask & VK_IMAGE_ASPECT_COLOR_BIT) != 0;
        const auto& value = attachment.clearValue.color.uint32;
        const bool zero = color && (value[0] | value[1] | value[2] | value[3]) == 0;
        for (const VkClearRect& rect : rects) {
            CohCensus::WorkerClearAttachment(color ? attachment.colorAttachment : ~0U,
                                             rect.rect.offset.x, rect.rect.offset.y,
                                             rect.rect.extent.width, rect.rect.extent.height,
                                             rect.baseArrayLayer, rect.layerCount,
                                             zero && !predicated,
                                             color ? std::array<u32, 4>{value[0], value[1],
                                                                        value[2], value[3]}
                                                   : std::array<u32, 4>{},
                                             !predicated);
        }
    }
}

void HookClearAttachments(std::span<const VkClearAttachment> attachments,
                          std::span<const VkClearRect> rects) {
    // EDEN_NX2_DEP_EDGES: a predicated clear reads the predicate like a draw (the driver draws
    // it); its attachments are the pass's
    if (!OnWorker() || !EdgesMode()) {
        return;
    }
    Select();
    CohClearAttachments(attachments, rects, !cb->cond_raw.empty());
    if (!cb->active || dep_add == nullptr || !cb->op.open || cb->op.kind != 'R' ||
        cb->cond_raw.empty()) {
        return;
    }
    fast_list.clear();
    for (const auto& [buffer, offset] : cb->cond_raw) {
        Access access = BufferAccess(buffer, offset, offset + 4, false);
        access.strict = true;
        fast_list.push_back(access);
    }
    EmitEdges(KindAdd, fast_list, 0, fast_list);
}

void HookBegin() {
    if (!OnWorker() || !EdgesMode()) {
        return;
    }
    Select();
    ResetRecording(*cb);
    cb->ended = false;
    if (last_draw_attach_cmd == t_cmd) {
        // Tags start over: the last recording's capture is not this one's
        last_draw_attach.reset();
        last_draw_attach_tag = 0;
    }
    const u32 mode = dep_begin != nullptr ? dep_begin(t_cmd) : 0;
    cb->active = mode != 0;
    if (mode != EdgeLevel() && !mode_warned) {
        mode_warned = true;
        LOG_ERROR(Render_Vulkan,
                  "dep edges: the driver's command buffer is in mode {} (MESA_KK_DEP_FENCES), "
                  "EDEN_NX2_DEP_EDGES is {}",
                  mode, EdgeLevel());
    }
    if (cb->active) {
        ++edge_stats.cbs;
    } else {
        ++edge_stats.inactive_cbs;
    }
}

void HookEndConditionalRendering() {
    if (!OnWorker()) {
        return;
    }
    Select();
    cb->cond_reads.clear();
    cb->cond_raw.clear();
}

void HookBeginRenderPass() {
    if (!OnWorker()) {
        return;
    }
    Select();
    OpenOp('R');
    if (pass_attach_set) {
        cb->op.acc.insert(cb->op.acc.end(), pass_attach.begin(), pass_attach.end());
        pass_attach_set = false;
        CohCensus::WorkerPass(pass_attach.data(), pass_attach.size());
    } else {
        cb->op.att_unknown = true;
        cmd_full = true;
        full_why = WhyPassNoAttach;
        CohCensus::WorkerPass(nullptr, 0);
    }
    Emit(KindPass);
}

void HookEndRenderPass() {
    if (!OnWorker()) {
        return;
    }
    Select();
    WriteOp(cb->op);
    CohCensus::WorkerPassEnd();
}

void HookEnd() {
    if (!OnWorker()) {
        return;
    }
    Select();
    WriteOp(cb->op);
    cb->ended = EdgesMode();
    if (cb->active) {
        cb->active = false;
        cb->op.open = false;
        if ((edge_stats.cbs & 0x1FFF) == 0) {
            EdgeStatsLine();
        }
    }
}

void HookDraw(VkBuffer indirect, VkDeviceSize offset, u32 draw_count, u32 stride,
              VkBuffer count_buffer, VkDeviceSize count_offset, bool indexed, u32 index_count,
              u32 first_index, u32 vertex_count, u32 first_vertex) {
    if (!OnWorker()) {
        return;
    }
    Select();
    if (EdgesMode()) {
        if (!EdgesVerify()) {
            DrawEdges(indirect, offset, draw_count, stride, count_buffer, count_offset, indexed,
                      index_count, first_index, {});
            return;
        }
        if (!cb->active || !cb->op.open || cb->op.kind != 'R') {
            DrawEdges(indirect, offset, draw_count, stride, count_buffer, count_offset, indexed,
                      index_count, first_index, {});
            draw_attach.reset();
            return;
        }
    } else {
        EnsureRenderOp();
    }
    ++cb->op.draws;
    // EDEN_NX2_COH_CENSUS: the draw's own accesses start here (outside the edges the list
    // holds the whole pass); the oracle is told what follows by the list's length at each
    // step (calls only: the hook keeps its shape)
    const size_t coh_first = cb->op.acc.size();
    if (draw_attach) {
        CohCensus::WorkerDrawCapture(draw_attach.get());
        AddCapture(*draw_attach);
        last_draw_attach = std::move(draw_attach);
        last_draw_attach_tag = cb->op.tag;
        last_draw_attach_cmd = t_cmd;
    } else if (last_draw_attach && last_draw_attach_tag == cb->op.tag &&
               last_draw_attach_cmd == t_cmd) {
        // A further draw in the same pass without a configure of its own (a draw split, or a
        // helper's attachment clear): the previous list stands in.
        CohCensus::WorkerDrawCapture(last_draw_attach.get());
        AddCapture(*last_draw_attach);
        ++cb->op.reused;
    } else {
        CohCensus::WorkerDrawCapture(nullptr);
        ++cb->op.no_desc;
        cmd_full = true;
    }
    const size_t coh_captured = cb->op.acc.size();
    const bool direct = indirect == VK_NULL_HANDLE;
    if (indexed && cb->index_buffer.buffer != VK_NULL_HANDLE) {
        const u64 size = cb->index_type == VK_INDEX_TYPE_UINT32  ? 4
                         : cb->index_type == VK_INDEX_TYPE_UINT8 ? 1
                                                             : 2;
        if (direct) {
            const u64 begin = cb->index_buffer.offset + u64{first_index} * size;
            cb->op.acc.push_back(
                BufferAccess(cb->index_buffer.buffer, begin, begin + u64{index_count} * size, false));
        } else {
            cb->op.acc.push_back(BufferAccess(cb->index_buffer.buffer, cb->index_buffer.offset, WHOLE, false));
        }
    }
    const size_t coh_indexed = cb->op.acc.size();
    for (const BoundBuffer& vb : cb->vertex_buffers) {
        if (vb.buffer == VK_NULL_HANDLE) {
            continue;
        }
        const u64 end = vb.size == WHOLE ? WHOLE : vb.offset + vb.size;
        cb->op.acc.push_back(BufferAccess(vb.buffer, vb.offset, end, false));
    }
    const size_t coh_vertex = cb->op.acc.size();
    (void)vertex_count;
    (void)first_vertex;
    if (!direct) {
        const u32 size = indexed ? sizeof(VkDrawIndexedIndirectCommand)
                                 : sizeof(VkDrawIndirectCommand);
        AddIndirect(indirect, offset, draw_count, stride, size);
        if (count_buffer != VK_NULL_HANDLE) {
            cb->op.acc.push_back(BufferAccess(count_buffer, count_offset, count_offset + 4, false));
        }
    }
    cb->op.acc.insert(cb->op.acc.end(), cb->cond_reads.begin(), cb->cond_reads.end());
    CohCensus::WorkerDraw(cb->op.acc.data() + coh_first, cb->op.acc.size() - coh_first,
                          coh_captured - coh_first, coh_indexed - coh_captured,
                          coh_vertex - coh_indexed);
    if (EdgesMode()) {
        // EDEN_NX2_DEP_VERIFY: the fast edges against the census accesses collected above
        cmd_full = false;
        DrawEdges(indirect, offset, draw_count, stride, count_buffer, count_offset, indexed,
                  index_count, first_index, cb->op.acc);
        cb->op.acc.clear();
    }
}

void HookDispatch(VkBuffer indirect, VkDeviceSize offset) {
    if (!OnWorker()) {
        return;
    }
    Select();
    OpenOp('D');
    cb->op.draws = 1;
    if (EdgesMode()) {
        fast_list.clear();
        u32 flags = 0;
        if (dispatch_accesses_set) {
            fast_list = dispatch_accesses;
            if (!dispatch_accesses_complete) {
                flags = DEP_FLAG_FULL;
                full_why = WhyDispatchIncomplete;
            }
            if (!dispatch_accesses_sticky) {
                dispatch_accesses_set = false;
            }
        } else {
            flags = DEP_FLAG_FULL;
            full_why = WhyDispatchNoCapture;
        }
        // EDEN_NX2_DEP_VERIFY: the census capture of the same dispatch is the reference (none,
        // or one that missed a descriptor: counted as not verified)
        const bool census = EdgesVerify() && dispatch_attach != nullptr;
        if (EdgesVerify() && cb->active && (!census || !dispatch_attach->complete)) {
            ++edge_stats.verify_no_reference;
        }
        if (census) {
            CohCensus::WorkerDispatchCapture(dispatch_attach.get()); // EDEN_NX2_COH_CENSUS
            cb->op.acc.insert(cb->op.acc.end(), dispatch_attach->accesses.begin(),
                              dispatch_attach->accesses.end());
            if (!dispatch_sticky) {
                dispatch_attach.reset();
            }
        }
        if (indirect != VK_NULL_HANDLE) {
            Access args = BufferAccess(indirect, offset,
                                       offset + sizeof(VkDispatchIndirectCommand), false);
            args.strict = true; // the group counts
            fast_list.push_back(args);
            cb->op.acc.push_back(args);
        }
        CohCensus::WorkerDispatch(cb->op.acc.data(), cb->op.acc.size());
        if (cb->active && dep_op != nullptr) {
            EmitEdges(KindDispatch, fast_list, flags,
                      census ? std::span<const Access>{cb->op.acc}
                             : std::span<const Access>{fast_list});
        }
        cb->op.acc.clear();
        cmd_full = false;
        return;
    } else if (dispatch_attach) {
        CohCensus::WorkerDispatchCapture(dispatch_attach.get()); // EDEN_NX2_COH_CENSUS
        AddCapture(*dispatch_attach);
        CohCensus::WorkerDispatch(cb->op.acc.data(), cb->op.acc.size());
        if (!dispatch_sticky) {
            dispatch_attach.reset();
        }
    } else {
        CohCensus::WorkerDispatch(nullptr, 0);
        ++cb->op.no_desc;
        cmd_full = true;
    }
    AddIndirect(indirect, offset, 1, 0, sizeof(VkDispatchIndirectCommand));
    if (indirect != VK_NULL_HANDLE) {
        cb->op.acc.back().strict = true; // the group counts
    }
    Emit(KindDispatch);
}

void HookBindIndexBuffer(VkBuffer buffer, VkDeviceSize offset, VkIndexType type) {
    if (!OnWorker()) {
        return;
    }
    Select();
    cb->index_buffer = {buffer, offset, WHOLE};
    cb->index_type = type;
}

void HookBindVertexBuffers(u32 first, u32 count, const VkBuffer* buffers,
                           const VkDeviceSize* offsets, const VkDeviceSize* sizes) {
    if (!OnWorker()) {
        return;
    }
    Select();
    for (u32 i = 0; i < count && first + i < cb->vertex_buffers.size(); ++i) {
        const VkDeviceSize size = sizes != nullptr ? sizes[i] : WHOLE;
        const BoundBuffer bound{buffers[i], offsets[i], size == VK_WHOLE_SIZE ? WHOLE : size};
        BoundBuffer& slot = cb->vertex_buffers[first + i];
        if (slot.buffer != bound.buffer || slot.offset != bound.offset || slot.size != bound.size) {
            slot = bound;
            cb->vb_dirty = true; // EDEN_NX2_DEP_EDGES: the next draw notes the bindings again
        }
    }
}

void HookCopyBuffer(VkBuffer src, VkBuffer dst, std::span<const VkBufferCopy> regions) {
    if (!OnWorker()) {
        return;
    }
    Select();
    OpenCopyOp();
    for (const VkBufferCopy& r : regions) {
        cb->op.acc.push_back(BufferAccess(src, r.srcOffset, r.srcOffset + r.size, false));
        cb->op.acc.push_back(BufferAccess(dst, r.dstOffset, r.dstOffset + r.size, true));
        CohCensus::WorkerCopy(cb->op.acc.data() + cb->op.acc.size() - 2, CohCensus::KindCopy);
    }
    Emit(KindCopy);
}

void HookCopyImage(VkImage src, VkImage dst, std::span<const VkImageCopy> regions) {
    if (!OnWorker()) {
        return;
    }
    Select();
    OpenCopyOp();
    for (const VkImageCopy& r : regions) {
        const auto& s = r.srcSubresource;
        const auto& d = r.dstSubresource;
        cb->op.acc.push_back(ImageAccess(src, s.mipLevel, 1, s.baseArrayLayer, s.layerCount, false));
        cb->op.acc.push_back(ImageAccess(dst, d.mipLevel, 1, d.baseArrayLayer, d.layerCount, true));
        CohCensus::WorkerCopy(cb->op.acc.data() + cb->op.acc.size() - 2, CohCensus::KindCopy);
    }
    Emit(KindCopy);
}

void HookCopyBufferToImage(VkBuffer src, VkImage dst,
                           std::span<const VkBufferImageCopy> regions) {
    if (!OnWorker()) {
        return;
    }
    Select();
    OpenCopyOp();
    for (const VkBufferImageCopy& r : regions) {
        // The byte size needs the format: from the offset to the buffer's end.
        cb->op.acc.push_back(BufferAccess(src, r.bufferOffset, WHOLE, false));
        const auto& d = r.imageSubresource;
        cb->op.acc.push_back(ImageAccess(dst, d.mipLevel, 1, d.baseArrayLayer, d.layerCount, true));
        CohCensus::WorkerCopy(cb->op.acc.data() + cb->op.acc.size() - 2, CohCensus::KindCopy);
    }
    Emit(KindCopy);
}

void HookCopyImageToBuffer(VkImage src, VkBuffer dst,
                           std::span<const VkBufferImageCopy> regions) {
    if (!OnWorker()) {
        return;
    }
    Select();
    OpenCopyOp();
    for (const VkBufferImageCopy& r : regions) {
        const auto& s = r.imageSubresource;
        cb->op.acc.push_back(ImageAccess(src, s.mipLevel, 1, s.baseArrayLayer, s.layerCount, false));
        cb->op.acc.push_back(BufferAccess(dst, r.bufferOffset, WHOLE, true));
        CohCensus::WorkerCopy(cb->op.acc.data() + cb->op.acc.size() - 2, CohCensus::KindCopy);
    }
    Emit(KindCopy);
}

void HookFillBuffer(VkBuffer dst, VkDeviceSize offset, VkDeviceSize size, u32 data) {
    if (!OnWorker()) {
        return;
    }
    Select();
    OpenOp('F');
    cb->op.acc.push_back(BufferAccess(dst, offset, size == VK_WHOLE_SIZE ? WHOLE : offset + size, true));
    CohCensus::WorkerFill(cb->op.acc.data() + cb->op.acc.size() - 1, data);
    Emit(KindFill);
}

void HookClearColorImage(VkImage image, std::span<const VkImageSubresourceRange> ranges,
                         const VkClearColorValue& color) {
    if (!OnWorker()) {
        return;
    }
    const bool zero = (color.uint32[0] | color.uint32[1] | color.uint32[2] | color.uint32[3]) == 0;
    Select();
    OpenOp('L');
    for (const VkImageSubresourceRange& r : ranges) {
        cb->op.acc.push_back(ImageAccess(image, r.baseMipLevel, r.levelCount, r.baseArrayLayer,
                                     r.layerCount, true));
        CohCensus::WorkerClearImage(cb->op.acc.data() + cb->op.acc.size() - 1, zero);
    }
    Emit(KindClear);
}

void HookCohClearDepthStencilImage(VkCommandBuffer cmd, VkImage image,
                                   const VkImageSubresourceRange* ranges, u32 count) noexcept {
    if (!CohCensus::on || !g_on.load(std::memory_order_relaxed)) {
        return;
    }
    t_cmd = cmd;
    if (!OnWorker()) {
        return;
    }
    for (const VkImageSubresourceRange& r : std::span{ranges, count}) {
        const Access access =
            ImageAccess(image, r.baseMipLevel, r.levelCount, r.baseArrayLayer, r.layerCount, true);
        CohCensus::WorkerClearImage(&access, false);
    }
}

void HookBlitImage(VkImage src, VkImage dst, std::span<const VkImageBlit> regions) {
    if (!OnWorker()) {
        return;
    }
    Select();
    OpenOp('B');
    for (const VkImageBlit& r : regions) {
        const auto& s = r.srcSubresource;
        const auto& d = r.dstSubresource;
        cb->op.acc.push_back(ImageAccess(src, s.mipLevel, 1, s.baseArrayLayer, s.layerCount, false));
        cb->op.acc.push_back(ImageAccess(dst, d.mipLevel, 1, d.baseArrayLayer, d.layerCount, true));
        CohCensus::WorkerCopy(cb->op.acc.data() + cb->op.acc.size() - 2, CohCensus::KindBlit);
    }
    Emit(KindBlit);
}

void HookResolveImage(VkImage src, VkImage dst, std::span<const VkImageResolve> regions) {
    if (!OnWorker()) {
        return;
    }
    Select();
    OpenOp('S');
    for (const VkImageResolve& r : regions) {
        const auto& s = r.srcSubresource;
        const auto& d = r.dstSubresource;
        cb->op.acc.push_back(ImageAccess(src, s.mipLevel, 1, s.baseArrayLayer, s.layerCount, false));
        cb->op.acc.push_back(ImageAccess(dst, d.mipLevel, 1, d.baseArrayLayer, d.layerCount, true));
        CohCensus::WorkerCopy(cb->op.acc.data() + cb->op.acc.size() - 2, CohCensus::KindBlit);
    }
    Emit(KindResolve);
}

void HookBeginQuery(VkQueryPool pool, u32 query) {
    // EDEN_NX2_DEP_EDGES: the driver orders the encoders that use a query slot itself
    if (!OnWorker() || EdgesMode()) {
        return;
    }
    Select();
    if (!cb->op.open) {
        OpenOp('Q');
    }
    cb->op.acc.push_back(Access{reinterpret_cast<u64>(pool), query, u64{query} + 1,
                                u64{query} + 1, 0, 0, Access::Query, true, false});
}

void HookEndQuery(VkQueryPool, u32) {}

void HookResetQueryPool(VkQueryPool pool, u32 first, u32 count) {
    if (!OnWorker()) {
        return;
    }
    Select();
    OpenOp('Q');
    cb->op.acc.push_back(Access{reinterpret_cast<u64>(pool), first, u64{first} + count,
                            u64{first} + count, 0, 0, Access::Query, true, false});
    Emit(KindQuery);
}

void HookCopyQueryPoolResults(VkQueryPool pool, u32 first, u32 count, VkBuffer dst,
                              VkDeviceSize offset, VkDeviceSize stride, VkQueryResultFlags flags) {
    if (!OnWorker()) {
        return;
    }
    Select();
    OpenOp('Q');
    cb->op.acc.push_back(Access{reinterpret_cast<u64>(pool), first, u64{first} + count,
                            u64{first} + count, 0, 0, Access::Query, false, false});
    const u64 value = (flags & VK_QUERY_RESULT_64_BIT) != 0 ? 8 : 4;
    const u64 item = (flags & VK_QUERY_RESULT_WITH_AVAILABILITY_BIT) != 0 ? 2 * value : value;
    const u64 bytes = count == 0 ? 0 : stride * (count - 1) + item;
    cb->op.acc.push_back(BufferAccess(dst, offset, offset + bytes, true));
    Emit(KindQuery);
}

void HookBindTransformFeedback(u32 first, u32 count, const VkBuffer* buffers,
                               const VkDeviceSize* offsets, const VkDeviceSize* sizes) {
    if (!OnWorker()) {
        return;
    }
    Select();
    for (u32 i = 0; i < count && first + i < cb->tf_buffers.size(); ++i) {
        const VkDeviceSize size = sizes != nullptr ? sizes[i] : WHOLE;
        cb->tf_buffers[first + i] = {buffers[i], offsets[i], size == VK_WHOLE_SIZE ? WHOLE : size};
    }
}

void HookBeginTransformFeedback() {
    if (!OnWorker()) {
        return;
    }
    Select();
    if (EdgesMode()) {
        // A pass that writes buffers is unknown
        if (cb->active && cb->op.open && cb->op.kind == 'R') {
            full_why = WhyTransformFeedback;
            EmitEdges(KindAdd, {}, DEP_FLAG_FULL, {});
        }
        return;
    }
    EnsureRenderOp();
    cb->op.tf = true;
    for (const BoundBuffer& b : cb->tf_buffers) {
        if (b.buffer != VK_NULL_HANDLE) {
            const u64 end = b.size == WHOLE ? WHOLE : b.offset + b.size;
            cb->op.acc.push_back(BufferAccess(b.buffer, b.offset, end, true));
        }
    }
}

void HookConditionalRendering(VkBuffer buffer, VkDeviceSize offset) {
    if (!OnWorker()) {
        return;
    }
    Select();
    const Access read = BufferAccess(buffer, offset, offset + 4, false);
    if (EdgesMode()) {
        // With every draw until it ends
        cb->cond_reads.push_back(read);
        cb->cond_raw.emplace_back(buffer, offset);
        return;
    }
    if (cb->op.open && cb->op.kind == 'R') {
        cb->op.acc.push_back(read);
    } else {
        pending_render_reads.push_back(read);
    }
}

} // namespace VideoCommon::DepCensus
