// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <fmt/format.h>

#include "common/logging.h"
#include "video_core/nx2_page_census.h"

namespace VideoCommon::PageCensus {

namespace {

constexpr u64 PageBits = 12;
using Bits = std::bitset<PageSize>;

const char* KindName(Kind kind) {
    switch (kind) {
    case Kind::None:
        return "none";
    case Kind::SsboGfx:
        return "ssbo-gfx";
    case Kind::SsboCompute:
        return "ssbo-cs";
    case Kind::TexBufGfx:
        return "texbuf-gfx";
    case Kind::TexBufCompute:
        return "texbuf-cs";
    case Kind::Xfb:
        return "xfb";
    case Kind::Obtain:
        return "obtain";
    case Kind::DmaCopy:
        return "dma-copy";
    case Kind::Sync:
        return "sync";
    case Kind::CpuInvalidate:
        return "cpu-invalidate";
    case Kind::Inline:
        return "inline";
    case Kind::DmaCopyDst:
        return "dma-copy-dst";
    case Kind::DmaClear:
        return "dma-clear";
    case Kind::Discard:
        return "discard";
    case Kind::Download:
        return "download";
    case Kind::AsyncDownload:
        return "async-download";
    case Kind::Count:
        break;
    }
    return "?";
}

s64 NowNs() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

struct Seg {
    u64 end;
    u32 id; ///< Writer id + 1 (marks) or Kind (unmarks).
    u64 seq;
    u64 tick;
};

/// Last-event interval map over device addresses; segments never overlap.
struct IntervalMap {
    std::map<u64, Seg> map;

    void Assign(u64 begin, u64 end, Seg value) {
        if (begin >= end) {
            return;
        }
        auto it = map.lower_bound(begin);
        if (it != map.begin()) {
            const auto prev = std::prev(it);
            if (prev->second.end > begin) {
                const Seg old = prev->second;
                prev->second.end = begin;
                if (old.end > end) {
                    map.emplace(end, old);
                }
            }
        }
        it = map.lower_bound(begin);
        while (it != map.end() && it->first < end) {
            if (it->second.end > end) {
                const Seg tail = it->second;
                map.erase(it);
                map.emplace(end, tail);
                break;
            }
            it = map.erase(it);
        }
        value.end = end;
        map.emplace(begin, value);
    }

    const Seg* Find(u64 address) const {
        auto it = map.upper_bound(address);
        if (it == map.begin()) {
            return nullptr;
        }
        --it;
        return it->second.end > address ? &it->second : nullptr;
    }

    template <typename Func>
    void ForEach(u64 begin, u64 end, Func&& func) const {
        auto it = map.upper_bound(begin);
        if (it != map.begin()) {
            --it;
        }
        for (; it != map.end() && it->first < end; ++it) {
            if (it->second.end > begin) {
                func(std::max(it->first, begin), std::min(it->second.end, end), it->second);
            }
        }
    }
};

struct Ident {
    Kind kind;
    u8 stage;
    u8 index;
    bool written;
    u64 hash;
    u64 base;
    u64 size;
    bool operator==(const Ident&) const = default;
};
struct IdentHash {
    size_t operator()(const Ident& id) const {
        u64 h = (static_cast<u64>(id.kind) << 24) ^ (static_cast<u64>(id.stage) << 16) ^
                (static_cast<u64>(id.index) << 8) ^ (id.written ? 1 : 0);
        h = (h ^ id.hash) * 0x9E3779B97F4A7C15ULL;
        h = (h ^ id.base) * 0x9E3779B97F4A7C15ULL;
        return static_cast<size_t>((h ^ id.size) * 0x9E3779B97F4A7C15ULL);
    }
};

/// Fault-weighted statistics, per writer and in total.
struct Stat {
    u64 marks{};
    u64 mark_bytes{};
    u64 faults{};
    u64 epochs{};
    u64 f_full{};    ///< Faults in epochs that wrote the whole page.
    u64 f_cover{};   ///< ... that wrote all marked bytes of the page, not the whole page.
    u64 f_partial{}; ///< ... that left marked bytes unwritten.
    u64 f_stale{};   ///< First probe: no GPU-modified bytes left in the page.
    u64 f_equal{};   ///< First probe: GPU work done, GPU-modified bytes equal guest memory.
    u64 f_diff{};    ///< First probe: the buffer differs from guest memory there (real data).
    u64 f_unknown{}; ///< Not mapped, no buffer, or equal with the GPU work pending.
    u64 f_complete{};
    u64 f_pending{};
    u64 f_dead{}; ///< Real GPU data the CPU then overwrote completely.
    u64 f_next_read{};
    u64 f_next_write{};
    u64 f_next_none{};
    u64 transfer_saved{};     ///< Faults after the first of epochs whose GPU work was done.
    u64 transfer_saved_all{}; ///< Faults after the first of every epoch.

    void Add(const Stat& o) {
        marks += o.marks;
        mark_bytes += o.mark_bytes;
        faults += o.faults;
        epochs += o.epochs;
        f_full += o.f_full;
        f_cover += o.f_cover;
        f_partial += o.f_partial;
        f_stale += o.f_stale;
        f_equal += o.f_equal;
        f_diff += o.f_diff;
        f_unknown += o.f_unknown;
        f_complete += o.f_complete;
        f_pending += o.f_pending;
        f_dead += o.f_dead;
        f_next_read += o.f_next_read;
        f_next_write += o.f_next_write;
        f_next_none += o.f_next_none;
        transfer_saved += o.transfer_saved;
        transfer_saved_all += o.transfer_saved_all;
    }
};

struct Top {
    std::array<std::pair<u64, u64>, 4> e{};
    u64 other{};

    void Add(u64 key, u64 n = 1) {
        for (auto& [k, c] : e) {
            if (c != 0 && k == key) {
                c += n;
                return;
            }
        }
        for (auto& [k, c] : e) {
            if (c == 0) {
                k = key;
                c = n;
                return;
            }
        }
        other += n;
    }
};

enum class Content : u8 { Unknown, Stale, Equal, Diff };

struct Epoch {
    u64 serial{};
    u64 faults{};
    u32 writer{}; ///< Writer id + 1 of the mark under the first fault, 0 if none.
    bool complete{};
    bool probed{};
    Content content{};
    u32 mark_lo{PageSize};
    u32 mark_hi{};
    Bits marked;
    Bits cov;
    Bits diff;
};

struct PageStat {
    u64 va{}; ///< Page of the first faulting virtual address.
    u64 faults{};
    u64 bytes{};
    u64 f_live{};    ///< A GPU-modified mark is the last event at the address.
    u64 f_unmarked{}; ///< Marked, then unmarked (inline upload, invalidation, download).
    u64 f_nomark{};  ///< Never marked by the buffer cache (another cache protects it).
    u64 runs{};      ///< Contiguous same-loop store runs started here.
    Top pcs;
    Top writers;
    Top consumers; ///< (consumer id + 1) << 1 | written.
    std::unique_ptr<Epoch> open;
    u64 serial{};
    u64 probes{};
    u64 probes_no_gpu{};
    u64 probes_tracker_clear{};
    Stat stat;
    // The last closed epoch.
    u32 last_mark_lo{}, last_mark_hi{}, last_cov_lo{}, last_cov_hi{}, last_cov_bytes{};
    u32 last_diff_bytes{};
    u64 last_consumer{};
};

struct RunState {
    u64 next{~u64{0}};
    u64 pc{};
    u64 page{~u64{0}};
};
thread_local RunState t_run;
thread_local u32 t_writer; ///< Id + 1 of the binding Use made current on this thread.
thread_local std::array<u64, 6> t_gfx_hashes;
thread_local u64 t_cs_hash;

struct Census {
    std::mutex mutex;
    std::function<void(u64, Probe&)> probe;
    std::function<u64()> current_tick;
    std::function<bool(u64)> tick_done;

    IntervalMap marks;
    IntervalMap unmarks;
    u64 seq{};
    std::vector<Ident> idents;
    std::unordered_map<Ident, u32, IdentHash> ident_ids;
    std::vector<Stat> writer_stats;
    u32 sync_id{~0U};

    std::unordered_map<u64, PageStat> pages;
    std::set<u64> pending; ///< Pages with an open epoch.
    std::unordered_map<u64, std::pair<u64, u64>> pcs; ///< pc -> faults, bytes
    std::array<std::pair<u64, u64>, static_cast<size_t>(Kind::Count)> unmark_counts{};
    std::array<u64, static_cast<size_t>(Kind::Count)> use_counts{};
    u64 faults{};
    u64 runs{};
    u64 page_runs{};
    s64 start_ns{NowNs()};

    u32 Intern(const Ident& ident) {
        const auto [it, inserted] = ident_ids.try_emplace(ident, static_cast<u32>(idents.size()));
        if (inserted) {
            idents.push_back(ident);
            writer_stats.emplace_back();
        }
        return it->second;
    }

    Stat& WriterStat(u32 writer) {
        static Stat none;
        return writer != 0 && writer - 1 < writer_stats.size() ? writer_stats[writer - 1] : none;
    }

    /// Fault-weighted statistics of an epoch; `consumer` is id + 1 (0: still open).
    void Account(const Epoch& epoch, u32 consumer, bool written, Stat& out) const {
        const u64 f = epoch.faults;
        out.epochs += 1;
        out.faults += f;
        const bool full = epoch.cov.all();
        const bool cover = (epoch.marked & ~epoch.cov).none() && epoch.marked.any();
        (full ? out.f_full : cover ? out.f_cover : out.f_partial) += f;
        switch (epoch.content) {
        case Content::Stale:
            out.f_stale += f;
            break;
        case Content::Equal:
            out.f_equal += f;
            break;
        case Content::Diff:
            out.f_diff += f;
            if ((epoch.diff & ~epoch.cov).none()) {
                out.f_dead += f;
            }
            break;
        case Content::Unknown:
            out.f_unknown += f;
            break;
        }
        (epoch.complete ? out.f_complete : out.f_pending) += f;
        if (consumer == 0) {
            out.f_next_none += f;
        } else {
            (written ? out.f_next_write : out.f_next_read) += f;
        }
        if (f > 0) {
            out.transfer_saved_all += f - 1;
            if (epoch.complete) {
                out.transfer_saved += f - 1;
            }
        }
    }

    void Close(u64 page, u32 consumer_id, bool written) {
        const auto it = pages.find(page);
        if (it == pages.end() || !it->second.open) {
            return;
        }
        PageStat& ps = it->second;
        const Epoch& epoch = *ps.open;
        Account(epoch, consumer_id + 1, written, ps.stat);
        Account(epoch, consumer_id + 1, written, WriterStat(epoch.writer));
        ps.consumers.Add((static_cast<u64>(consumer_id + 1) << 1) | (written ? 1 : 0),
                         epoch.faults);
        ps.last_mark_lo = epoch.mark_lo;
        ps.last_mark_hi = epoch.mark_hi;
        ps.last_cov_bytes = static_cast<u32>(epoch.cov.count());
        ps.last_cov_lo = PageSize;
        ps.last_cov_hi = 0;
        for (u32 i = 0; i < PageSize; ++i) {
            if (epoch.cov[i]) {
                ps.last_cov_lo = std::min(ps.last_cov_lo, i);
                ps.last_cov_hi = i + 1;
            }
        }
        ps.last_diff_bytes = static_cast<u32>(epoch.diff.count());
        ps.last_consumer = (static_cast<u64>(consumer_id + 1) << 1) | (written ? 1 : 0);
        ps.open.reset();
        pending.erase(page);
    }

    void CloseRange(u64 daddr, u64 size, u32 consumer_id, bool written) {
        if (pending.empty() || size == 0) {
            return;
        }
        const u64 first = daddr >> PageBits;
        const u64 last = (daddr + size - 1) >> PageBits;
        std::vector<u64> hit;
        for (auto it = pending.lower_bound(first); it != pending.end() && *it <= last; ++it) {
            hit.push_back(*it);
        }
        for (const u64 page : hit) {
            Close(page, consumer_id, written);
        }
    }

    void ResetLocked() {
        pages.clear();
        pending.clear();
        pcs.clear();
        unmark_counts = {};
        use_counts = {};
        for (Stat& s : writer_stats) {
            s = {};
        }
        faults = 0;
        runs = 0;
        page_runs = 0;
        start_ns = NowNs();
    }

    void DumpLocked(std::FILE* f);
};

Census& Get() {
    static Census* census = new Census{}; // Never destroyed: hooks may run during exit.
    return *census;
}

std::string Pct(u64 part, u64 whole) {
    return whole == 0 ? std::string{"-"}
                      : fmt::format("{:.1f}%", 100.0 * static_cast<double>(part) /
                                                   static_cast<double>(whole));
}

std::string IdentText(const std::vector<Ident>& idents, u64 id_plus_one) {
    if (id_plus_one == 0 || id_plus_one - 1 >= idents.size()) {
        return "(none)";
    }
    const Ident& id = idents[id_plus_one - 1];
    return fmt::format("{}{} st{} b{} sh={:016x} base={:x} size={:x}", KindName(id.kind),
                       id.written ? "(w)" : "(r)", id.stage, id.index, id.hash, id.base, id.size);
}

void PrintStat(std::FILE* f, const char* indent, const Stat& s) {
    fmt::print(f,
               "{}faults {} in {} epochs ({:.1f}/epoch)\n"
               "{}  CPU overwrite: whole page {}, all marked bytes {}, partial {}\n"
               "{}  first probe: stale (no GPU bytes left) {}, GPU bytes equal guest {}, "
               "real GPU data {} (all overwritten by CPU {}), unknown {}\n"
               "{}  mark's GPU work complete at first fault {}, pending {}\n"
               "{}  next consumer: read-only {}, writes {}, none yet {}\n"
               "{}  removable: ownership transfer {} (done work) / {} (any), extent narrowing "
               "(stale+equal) {}\n",
               indent, s.faults, s.epochs,
               s.epochs ? static_cast<double>(s.faults) / static_cast<double>(s.epochs) : 0.0,
               indent, Pct(s.f_full, s.faults), Pct(s.f_cover, s.faults),
               Pct(s.f_partial, s.faults), indent, Pct(s.f_stale, s.faults),
               Pct(s.f_equal, s.faults), Pct(s.f_diff, s.faults), Pct(s.f_dead, s.faults),
               Pct(s.f_unknown, s.faults), indent, Pct(s.f_complete, s.faults),
               Pct(s.f_pending, s.faults), indent, Pct(s.f_next_read, s.faults),
               Pct(s.f_next_write, s.faults), Pct(s.f_next_none, s.faults), indent,
               Pct(s.transfer_saved, s.faults), Pct(s.transfer_saved_all, s.faults),
               Pct(s.f_stale + s.f_equal, s.faults));
}

void Census::DumpLocked(std::FILE* f) {
    const double secs = static_cast<double>(NowNs() - start_ns) / 1e9;
    // Open epochs count with "no consumer yet", without closing them.
    std::unordered_map<u64, Stat> page_totals;
    std::vector<Stat> writers = writer_stats;
    Stat total;
    for (auto& [page, ps] : pages) {
        Stat s = ps.stat;
        if (ps.open) {
            Stat none;
            Account(*ps.open, 0, false, s);
            Account(*ps.open, 0, false,
                    ps.open->writer != 0 && ps.open->writer - 1 < writers.size()
                        ? writers[ps.open->writer - 1]
                        : none);
        }
        total.Add(s);
        page_totals.emplace(page, s);
    }
    u64 f_live = 0, f_unmarked = 0, f_nomark = 0, probes = 0, probes_no_gpu = 0,
        probes_tracker_clear = 0;
    for (const auto& [page, ps] : pages) {
        f_live += ps.f_live;
        f_unmarked += ps.f_unmarked;
        f_nomark += ps.f_nomark;
        probes += ps.probes;
        probes_no_gpu += ps.probes_no_gpu;
        probes_tracker_clear += ps.probes_tracker_clear;
    }
    fmt::print(f, "# page census: {} precise-store faults on {} device pages in {:.1f} s ({:.0f}/s)\n\n",
               faults, pages.size(), secs, secs > 0 ? static_cast<double>(faults) / secs : 0.0);
    fmt::print(f, "## Summary\n");
    fmt::print(f, "fault address: live GPU mark {}, mark since unmarked {}, never marked by the buffer cache {}\n",
               Pct(f_live, faults), Pct(f_unmarked, faults), Pct(f_nomark, faults));
    fmt::print(f, "probes {}: page without GPU-modified bytes {}, tracker no longer GPU-modified {}\n",
               probes, Pct(probes_no_gpu, probes), Pct(probes_tracker_clear, probes));
    PrintStat(f, "", total);
    fmt::print(f, "store batching: {} runs ({:.1f} faults/run, removable {}), page-bounded {} runs "
                  "({:.1f} faults/run, removable {})\n",
               runs, runs ? static_cast<double>(faults) / static_cast<double>(runs) : 0.0,
               Pct(faults - std::min(faults, runs), faults), page_runs,
               page_runs ? static_cast<double>(faults) / static_cast<double>(page_runs) : 0.0,
               Pct(faults - std::min(faults, page_runs), faults));
    fmt::print(f, "unmarks:");
    for (size_t k = 0; k < unmark_counts.size(); ++k) {
        if (unmark_counts[k].first != 0) {
            fmt::print(f, " {}={}/{}KiB", KindName(static_cast<Kind>(k)), unmark_counts[k].first,
                       unmark_counts[k].second >> 10);
        }
    }
    fmt::print(f, "\nuses:");
    for (size_t k = 0; k < use_counts.size(); ++k) {
        if (use_counts[k] != 0) {
            fmt::print(f, " {}={}", KindName(static_cast<Kind>(k)), use_counts[k]);
        }
    }
    fmt::print(f, "\n\n");

    // Writers grouped by binding (kind, stage, index, shader), over all bases.
    struct Group {
        Stat stat;
        u64 bases{};
        u64 min_size{~u64{0}};
        u64 max_size{};
        u32 example{};
    };
    std::map<std::tuple<u8, u8, u8, bool, u64>, Group> groups;
    for (size_t i = 0; i < idents.size(); ++i) {
        const Ident& id = idents[i];
        if (writers[i].marks == 0 && writers[i].faults == 0) {
            continue;
        }
        Group& g = groups[{static_cast<u8>(id.kind), id.stage, id.index, id.written, id.hash}];
        g.stat.Add(writers[i]);
        ++g.bases;
        g.min_size = std::min(g.min_size, id.size);
        g.max_size = std::max(g.max_size, id.size);
        if (g.example == 0 || writers[i].faults > writers[g.example - 1].faults) {
            g.example = static_cast<u32>(i + 1);
        }
    }
    std::vector<const Group*> order;
    for (const auto& [key, g] : groups) {
        order.push_back(&g);
    }
    std::sort(order.begin(), order.end(),
              [](const Group* a, const Group* b) { return a->stat.faults > b->stat.faults; });
    fmt::print(f, "## Writers by faults (binding kind/stage/index/shader; bases = distinct ranges)\n");
    for (size_t i = 0; i < order.size() && i < 40; ++i) {
        const Group& g = *order[i];
        if (g.stat.faults == 0 && i >= 10) {
            break;
        }
        fmt::print(f, "W{} {} | faults {} ({}), marks {} ({:.1f} MiB), bases {}, size {:x}..{:x}\n",
                   i, IdentText(idents, g.example), g.stat.faults, Pct(g.stat.faults, faults),
                   g.stat.marks, static_cast<double>(g.stat.mark_bytes) / 1048576.0, g.bases,
                   g.min_size, g.max_size);
        if (g.stat.faults != 0) {
            PrintStat(f, "    ", g.stat);
        }
    }
    fmt::print(f, "\n## Top PCs\n");
    std::vector<std::pair<u64, std::pair<u64, u64>>> pc_order(pcs.begin(), pcs.end());
    std::sort(pc_order.begin(), pc_order.end(),
              [](const auto& a, const auto& b) { return a.second.first > b.second.first; });
    for (size_t i = 0; i < pc_order.size() && i < 30; ++i) {
        fmt::print(f, "pc {:x}: faults {} ({}), bytes {} ({:.1f}/fault)\n", pc_order[i].first,
                   pc_order[i].second.first, Pct(pc_order[i].second.first, faults),
                   pc_order[i].second.second,
                   static_cast<double>(pc_order[i].second.second) /
                       static_cast<double>(std::max<u64>(pc_order[i].second.first, 1)));
    }

    fmt::print(f, "\n## Top 100 pages by faults\n");
    std::vector<std::pair<u64, const PageStat*>> page_order;
    for (const auto& [page, ps] : pages) {
        page_order.emplace_back(page, &ps);
    }
    std::sort(page_order.begin(), page_order.end(),
              [](const auto& a, const auto& b) { return a.second->faults > b.second->faults; });
    for (size_t i = 0; i < page_order.size() && i < 100; ++i) {
        const auto& [page, ps_ptr] = page_order[i];
        const PageStat& ps = *ps_ptr;
        const Stat& s = page_totals[page];
        fmt::print(f,
                   "P{} da={:x} va={:x} faults {} bytes {} runs {} epochs {} ({:.1f} f/epoch) "
                   "live/unmarked/nomark {}/{}/{}\n",
                   i, page << PageBits, ps.va, ps.faults, ps.bytes, ps.runs, s.epochs,
                   s.epochs ? static_cast<double>(s.faults) / static_cast<double>(s.epochs) : 0.0,
                   ps.f_live, ps.f_unmarked, ps.f_nomark);
        fmt::print(f, "    pcs:");
        for (const auto& [pc, n] : ps.pcs.e) {
            if (n != 0) {
                fmt::print(f, " {:x}x{}", pc, n);
            }
        }
        fmt::print(f, "\n    writers:");
        for (const auto& [w, n] : ps.writers.e) {
            if (n != 0) {
                fmt::print(f, " [{}]x{}", IdentText(idents, w), n);
            }
        }
        fmt::print(f, "\n    last epoch: marked [{:x},{:x}) cpu-written [{:x},{:x}) {} B, gpu-diff {} B, "
                      "next {}\n",
                   ps.last_mark_lo, ps.last_mark_hi, ps.last_cov_lo, ps.last_cov_hi,
                   ps.last_cov_bytes, ps.last_diff_bytes,
                   ps.last_consumer == 0
                       ? std::string{"-"}
                       : IdentText(idents, ps.last_consumer >> 1) +
                             ((ps.last_consumer & 1) ? " WRITES" : " reads"));
        if (ps.open) {
            fmt::print(f, "    open epoch: {} faults, cpu-written {} B, content {}, complete {}\n",
                       ps.open->faults, ps.open->cov.count(), static_cast<int>(ps.open->content),
                       ps.open->complete ? 1 : 0);
        }
        fmt::print(f, "    consumers:");
        for (const auto& [c, n] : ps.consumers.e) {
            if (n != 0) {
                fmt::print(f, " [{}{}]x{}", IdentText(idents, c >> 1), (c & 1) ? " W" : " R", n);
            }
        }
        fmt::print(f, "\n    probes {} no-gpu-bytes {} tracker-clear {}\n", ps.probes,
                   ps.probes_no_gpu, ps.probes_tracker_clear);
        PrintStat(f, "    ", s);
    }
}

} // namespace

void SetGraphicsShaders(const std::array<u64, 6>& unique_hashes) {
    t_gfx_hashes = unique_hashes;
}

void SetComputeShader(u64 hash) {
    t_cs_hash = hash;
}

void Use(Kind kind, u32 stage, u32 index, u64 daddr, u64 size, bool written) {
    const bool compute = kind == Kind::SsboCompute || kind == Kind::TexBufCompute;
    u64 hash = 0;
    if (compute) {
        hash = t_cs_hash;
    } else if (kind == Kind::SsboGfx || kind == Kind::TexBufGfx || kind == Kind::Xfb) {
        hash = t_gfx_hashes[std::min<size_t>(stage + 1, t_gfx_hashes.size() - 1)];
    }
    const Ident ident{kind, static_cast<u8>(stage), static_cast<u8>(index), written, hash, daddr,
                      size};
    Census& c = Get();
    std::scoped_lock lk{c.mutex};
    const u32 id = c.Intern(ident);
    t_writer = id + 1;
    ++c.use_counts[static_cast<size_t>(kind)];
    c.CloseRange(daddr, size, id, written);
}

void Sync(u64 daddr, u64 size) {
    Census& c = Get();
    std::scoped_lock lk{c.mutex};
    if (c.pending.empty()) {
        return;
    }
    if (c.sync_id == ~0U) {
        c.sync_id = c.Intern(Ident{Kind::Sync, 0, 0, false, 0, 0, 0});
    }
    ++c.use_counts[static_cast<size_t>(Kind::Sync)];
    c.CloseRange(daddr, size, c.sync_id, false);
}

void Mark(u64 daddr, u64 size) {
    Census& c = Get();
    std::scoped_lock lk{c.mutex};
    const u64 tick = c.current_tick ? c.current_tick() : 0;
    const u32 writer = t_writer;
    c.marks.Assign(daddr, daddr + size, Seg{0, writer, ++c.seq, tick});
    Stat& s = c.WriterStat(writer);
    ++s.marks;
    s.mark_bytes += size;
}

void Unmark(Kind kind, u64 daddr, u64 size) {
    Census& c = Get();
    std::scoped_lock lk{c.mutex};
    c.unmarks.Assign(daddr, daddr + size, Seg{0, static_cast<u32>(kind), ++c.seq, 0});
    auto& count = c.unmark_counts[static_cast<size_t>(kind)];
    ++count.first;
    count.second += size;
}

void CpuStore(u64 daddr, u64 size) {
    auto& store = detail::t_store;
    if (!store.active || size == 0) {
        return;
    }
    Census& c = Get();
    const u64 page = daddr >> PageBits;
    const bool count = page != store.counted_page;
    if (count) {
        store.counted_page = page;
    }
    bool want_probe = false;
    bool compare = false;
    u64 serial = 0;
    std::function<void(u64, Probe&)> probe;
    {
        std::scoped_lock lk{c.mutex};
        PageStat& ps = c.pages[page];
        if (!ps.open) {
            ps.open = std::make_unique<Epoch>();
            Epoch& e = *ps.open;
            e.serial = ++ps.serial;
            const u64 page_begin = page << PageBits;
            const Seg* mark = c.marks.Find(daddr);
            e.writer = mark != nullptr ? mark->id : 0;
            e.complete = mark != nullptr && c.tick_done && c.tick_done(mark->tick);
            c.marks.ForEach(page_begin, page_begin + PageSize, [&](u64 b, u64 en, const Seg&) {
                const u32 lo = static_cast<u32>(b - page_begin);
                const u32 hi = static_cast<u32>(en - page_begin);
                e.mark_lo = std::min(e.mark_lo, lo);
                e.mark_hi = std::max(e.mark_hi, hi);
                for (u32 i = lo; i < hi; ++i) {
                    e.marked.set(i);
                }
            });
            c.pending.insert(page);
            want_probe = true;
            compare = true;
        }
        Epoch& e = *ps.open;
        serial = e.serial;
        if (count) {
            ++c.faults;
            ++ps.faults;
            ++e.faults;
            if (ps.va == 0) {
                ps.va = store.far & ~(PageSize - 1);
            }
            ps.pcs.Add(store.pc);
            auto& pc = c.pcs[store.pc];
            ++pc.first;
            const Seg* mark = c.marks.Find(daddr);
            const Seg* unmark = c.unmarks.Find(daddr);
            ps.writers.Add(mark != nullptr ? mark->id : 0);
            if (mark == nullptr) {
                ++ps.f_nomark;
            } else if (unmark != nullptr && unmark->seq > mark->seq) {
                ++ps.f_unmarked;
            } else {
                ++ps.f_live;
            }
            // A store continuing the previous one of this thread, from the same loop.
            const u64 pc_distance = store.pc > t_run.pc ? store.pc - t_run.pc : t_run.pc - store.pc;
            const bool continues = daddr == t_run.next && pc_distance < 0x100;
            if (!continues) {
                ++c.runs;
                ++ps.runs;
            }
            if (!continues || page != t_run.page) {
                ++c.page_runs;
            }
            t_run.pc = store.pc;
            t_run.page = page;
            if (!want_probe && (e.faults & 63) == 0) {
                want_probe = true;
            }
        }
        c.pcs[store.pc].second += size;
        ps.bytes += size;
        const u64 off = daddr & (PageSize - 1);
        const u64 end = std::min<u64>(off + size, PageSize);
        for (u64 i = off; i < end; ++i) {
            e.cov.set(i);
        }
        t_run.next = daddr + size;
        if (want_probe) {
            probe = c.probe;
        }
    }
    if (!probe) {
        return;
    }
    // The probe takes the buffer cache's lock: never under the census lock.
    auto result = std::make_unique<Probe>();
    probe(page << PageBits, *result);
    std::scoped_lock lk{c.mutex};
    const auto it = c.pages.find(page);
    if (it == c.pages.end()) {
        return;
    }
    PageStat& ps = it->second;
    ++ps.probes;
    ps.probes_no_gpu += result->gpu_range_bytes == 0 ? 1 : 0;
    ps.probes_tracker_clear += result->tracker_gpu ? 0 : 1;
    if (!compare || !ps.open || ps.open->serial != serial) {
        return;
    }
    Epoch& e = *ps.open;
    e.probed = true;
    if (result->found && result->gpu_range_bytes == 0) {
        e.content = Content::Stale;
    } else if (!result->found || !result->mapped) {
        e.content = Content::Unknown;
    } else if (result->diff_bytes != 0) {
        e.content = Content::Diff;
        e.diff = result->diff;
    } else {
        e.content = e.complete ? Content::Equal : Content::Unknown;
    }
}

void SetHooks(std::function<void(u64 page, Probe&)> probe, std::function<u64()> current_tick,
              std::function<bool(u64)> tick_done) {
    Census& c = Get();
    std::scoped_lock lk{c.mutex};
    c.probe = std::move(probe);
    c.current_tick = std::move(current_tick);
    c.tick_done = std::move(tick_done);
}

void Reset() {
    if (!On()) {
        return;
    }
    Census& c = Get();
    std::scoped_lock lk{c.mutex};
    c.ResetLocked();
}

void Dump(const std::string& path) {
    if (!On()) {
        return;
    }
    std::FILE* f = std::fopen(path.c_str(), "w");
    if (f == nullptr) {
        return;
    }
    Census& c = Get();
    {
        std::scoped_lock lk{c.mutex};
        c.DumpLocked(f);
    }
    std::fclose(f);
    LOG_INFO(HW_GPU, "Page census: dumped to {}", path);
}

void DumpAtExit() {
    const char* out = std::getenv("EDEN_NX2_PAGE_CENSUS_OUT");
    Dump(out != nullptr && out[0] != '\0' ? out : "page_census.txt");
}

} // namespace VideoCommon::PageCensus
