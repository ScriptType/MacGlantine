// SPDX-License-Identifier: GPL-3.0-or-later
// NX2_COH_MEASURE only. Included in CohDir's private namespace. The observer never
// calls production, takes a production lock, or supplies a decision to a real writer.
namespace Signal {
enum class Type : u8 { Image, Buffer, Ticket, Claim, Hold };
enum class Family : u8 {
    Image,
    Buffer,
    Direct,
    Guest,
    Batch,
    Inline,
    Admission,
    Revoke,
    Join,
    Constant,
    Maintenance,
    Count
};
constexpr std::array names{"image",     "buffer", "direct", "guest",    "batch",      "inline",
                           "admission", "revoke", "join",   "constant", "maintenance"};
static_assert(names.size() == static_cast<size_t>(Family::Count));
struct Counts {
    u64 writes{}, zero{}, fanout{}, images{}, buffers{}, tickets{}, claims{}, exceptional{};
    u64 invalidations{}, cuts{}, revokes{}, matched{}, less{}, late{}, missing{}, metadata{};
    u64 holds{}, hold_old{}, hold_write{}, hold_maintenance{}, hold_own{}, hold_matched{},
        hold_less{}, hold_unstable{}, partial{}, less_missing{}, less_partial{}, overflow{},
        versions{}, uncompared_barrier{}, uncompared_landing{}, uncompared_upload{},
        uncompared_split{}, uncompared_void{}, uncompared_buffer{}, uncompared_abandon{},
        uncompared_unmap{}, uncompared_version{}, no_flags{}, flag_image{}, flag_query{},
        flag_report{}, flag_shader{}, flag_trap{}, flag_tracker{}, flag_direct{}, flag_gpu{},
        uncompared_gpu_cut{}, hold_unregistered{};
    u64 write_hold_checked{}, write_hold_less{}, obligation_sent{}, hold_sibling{}, hold_late{},
        hold_uninitialized{}, frozen_less{};
    u64 proof{}, demanded{}, link{}, copy{}, cut{}, retired_unread{}, claims_only{};
};
using Families = std::array<Counts, names.size()>;
struct Frame {
    Families all{}, back{};
    u64 cells{};
    bool complete{};
};
struct Account {
    Counts* all{};
    Counts* back{};
    void Add(u64 Counts::* field, u64 n = 1) const {
        if (all) all->*field += n;
        if (back) back->*field += n;
    }
};
struct Key {
    Type type;
    u64 id;
    auto operator<=>(const Key&) const = default;
};
struct Source {
    Kind kind;
    u64 birth, begin, end;
    auto operator<=>(const Source&) const = default;
};
struct Cell;
struct Subscriber {
    Key key;
    u64 begin, end, handle, lifetime;
    std::vector<Cell*> sources;
    u64 creator{}, installation{}, acquired{}, creator_op{}, obligation{};
    bool initialized{};
    u64 changed_begin{}, changed_end{};
};
struct Edge {
    Subscriber* target;
    u64 begin, end, snapshot, last;
};
struct Cell {
    Source source{};
    std::atomic<u64> word{}; // stamp << 2 | exceptional << 1 | external
    std::vector<Edge> edges;
    bool partial{};
};
// A delivery pins values, not view/cache pointers. Keep it through the old path's
// held-write queue, so detach/reuse cannot retroactively change who was notified.
struct Receipt {
    Key key;
    u64 lifetime, handle, begin, end;
};
struct Delivery {
    Account account{};
    u64 ordinal{}, version{}, begin{}, end{}, source{}, watermark{}, frame{};
    bool may{}, missing{}, partial{}, zero{};
    Family family{};
    std::vector<Receipt> sent;
    // StampOp assigns one sequence to all siblings. No read of the recorder's
    // non-atomic g_op from a CPU publisher; copied/derived stamps are not op IDs.
    u64 Op() const { return family <= Family::Direct ? version : 0; }
};
thread_local Delivery* active{};
thread_local u64 own_ticket{}, installing_id{};
struct OwnTicket {
    u64 prior;
    explicit OwnTicket(u64 id) : prior{std::exchange(own_ticket, id)} {}
    ~OwnTicket() { own_ticket = prior; }
};
struct Installing {
    inline static std::atomic<u64> next{};
    u64 prior{std::exchange(installing_id, ++next)};
    ~Installing() { installing_id = prior; }
};
struct Scope {
    Delivery* prior{active};
    explicit Scope(Delivery& current) { active = &current; }
    ~Scope() { active = prior; }
};

// A sparse address index for discovery. An interval is visited in its first
// shared bucket only. No fixed fanout or range truncation.
template <typename T> struct Index {
    std::unordered_map<u64, std::vector<T*>> buckets;
    static constexpr unsigned Shift = 18;
    static u64 Begin(const T& item) {
        if constexpr (std::is_same_v<T, Cell>)
            return item.source.begin;
        else
            return item.begin;
    }
    static u64 End(const T& item) {
        if constexpr (std::is_same_v<T, Cell>)
            return item.source.end;
        else
            return item.end;
    }
    void Change(T& item, bool add) {
        for (u64 k = Begin(item) >> Shift; k <= (End(item) - 1) >> Shift; ++k) {
            auto& list = buckets[k];
            if (add)
                list.push_back(&item);
            else {
                std::erase(list, &item);
                if (list.empty()) buckets.erase(k);
            }
        }
    }
    template <class Fn> void Visit(u64 begin, u64 end, Fn fn) {
        if (begin >= end) return;
        for (u64 k = begin >> Shift; k <= (end - 1) >> Shift; ++k) {
            auto it = buckets.find(k);
            if (it == buckets.end()) continue;
            for (T* p : it->second) {
                if (End(*p) > begin && Begin(*p) < end &&
                    ((std::max)(begin, Begin(*p)) >> Shift) == k)
                    fn(*p);
            }
        }
    }
};
struct Miss {
    u64 frame, ordinal, seq, begin, end, id, life;
    bool missing, partial;
    Family family;
    Type type;
    u64 event_begin{}, event_end{}, watermark{}, creator{}, creator_op{}, obligation{};
    bool initial{}, frozen{};
};
struct Graph {
    std::mutex mutex;
    std::map<Key, Subscriber> listeners;
    std::map<Source, Cell> cells;
    Index<Subscriber> observers;
    Index<Cell> producers;
    // Independent of the physical slot layout and the producer's frozen edges.
    std::map<u64, Subscriber*> holds;
    u64 obligation_id{};
    std::map<u64, Frame> frames;
    u64 current{}, ordinal{}, serial{}, failures{}, unscoped{}, restored{}, ticket_id{};
    std::vector<Miss> misses;
    static constexpr size_t ReachCap = 262144;
    size_t reaches{}, reach_limit{ReachCap};
    u64 overflow{}, hold_id{};
    Account Bucket(Family family) {
        if (!current) return {};
        auto& row = frames[current];
        const auto i = static_cast<size_t>(family);
        return {&row.all[i], CohMeasure::local.row.first ? &row.back[i] : nullptr};
    }
    static bool Self(const Source& cell, Key subscriber) {
        return (cell.kind == Kind::Image && subscriber == Key{Type::Image, cell.birth}) ||
               (cell.kind == Kind::BufCopy && subscriber.type == Type::Buffer);
    }
    static void Attach(Cell& cell, Subscriber& sub) {
        if (Self(cell.source, sub.key)) return;
        // Pending claims subscribe to CPU cuts, not to the producer's GPU
        // write. They inhibit a simple path without making themselves holders.
        const u64 mask = sub.key.type == Type::Claim ? 2 : 1;
        cell.word.fetch_or(mask, std::memory_order_seq_cst);
        const auto snapshot = cell.word.load(std::memory_order_seq_cst) >> 2;
        cell.edges.push_back({&sub, (std::max)(cell.source.begin, sub.begin),
                              (std::min)(cell.source.end, sub.end), snapshot, 0});
        sub.sources.push_back(&cell);
    }
    Cell& Get(Source id, u64 initial = 0) {
        auto [it, fresh] = cells.try_emplace(id);
        auto& cell = it->second;
        if (fresh) {
            if (id.kind != Kind::Image) ++reaches;
            cell.source = id;
            cell.word.store(initial << 2);
            observers.Visit(id.begin, id.end, [&](Subscriber& s) { Attach(cell, s); });
            producers.Change(cell, true);
        }
        return cell;
    }
    void Retire(Cell& cell) {
        for (auto& edge : cell.edges)
            std::erase(edge.target->sources, &cell);
        producers.Change(cell, false);
        const auto key = cell.source;
        if (key.kind != Kind::Image) --reaches;
        cells.erase(key);
    }
    void Disconnect(u64 begin, u64 end, bool all) {
        std::vector<Cell*> retire;
        producers.Visit(begin, end, [&](Cell& c) {
            if (c.source.kind == Kind::Image) {
                if (all) {
                    c.partial = true;
                    c.word.fetch_or(2);
                }
            } else if (all || c.source.kind == Kind::BufCopy)
                retire.push_back(&c);
        });
        for (Cell* cell : retire)
            Retire(*cell);
    }
    void Subscribe(Key key, u64 begin, u64 end, u64 handle, u64 stamp) {
        if (end <= begin) return;
        auto [it, fresh] =
            listeners.try_emplace(key, Subscriber{key, begin, end, handle, ++serial, {}});
        if (!fresh) {
            ++failures;
            return;
        }
        auto& sub = it->second;
        producers.Visit(begin, end, [&](Cell& c) { Attach(c, sub); });
        observers.Change(sub, true);
        if (key.type == Type::Hold) holds[begin] = &sub;
        if (key.type == Type::Image) Get({Kind::Image, key.id, begin, end}, stamp);
    }
    void Detach(Key key) {
        auto it = listeners.find(key);
        if (it == listeners.end()) {
            ++failures;
            return;
        }
        auto& sub = it->second;
        if (key.type == Type::Image) {
            auto cell = cells.find({Kind::Image, key.id, sub.begin, sub.end});
            if (cell != cells.end())
                Retire(cell->second);
            else
                ++failures;
        }
        for (Cell* cell : sub.sources) {
            if (std::erase_if(cell->edges, [&](const Edge& e) { return e.target == &sub; }) != 1)
                ++failures;
            u64 flags = cell->partial ? 2 : 0;
            for (auto& e : cell->edges)
                flags |= e.target->key.type == Type::Claim ? 2 : 1;
            const u64 old = cell->word.load();
            cell->word.store((old & ~u64{3}) | flags);
            restored += (old & 1) && !(flags & 1);
        }
        observers.Change(sub, false);
        if (key.type == Type::Hold && holds.at(sub.begin) == &sub) holds.erase(sub.begin);
        listeners.erase(it);
    }
    // Hold identities outlive slot merges. A split clips the retained parts without
    // changing their acquisition identity, so a held delivery still covers them.
    void HoldRange(u64 begin, u64 end, bool add, bool initialized = true) {
        if (add) {
            const Key key{Type::Hold, ++hold_id};
            Subscribe(key, begin, end, key.id, 0);
            auto& target = listeners.at(key);
            target.creator = active ? active->ordinal : 0;
            target.installation = installing_id;
            target.acquired = target.lifetime;
            target.creator_op = active ? active->Op() : 0;
            target.initialized = initialized;
            if (!initialized) ++failures;
            return;
        }
        std::vector<Key> removed;
        observers.Visit(begin, end, [&](Subscriber& s) {
            if (s.key.type == Type::Hold) removed.push_back(s.key);
        });
        u64 bytes = 0;
        for (auto k : removed) {
            auto& old = listeners.at(k);
            bytes += (std::min)(end, old.end) - (std::max)(begin, old.begin);
            const auto preserve = [&](u64 a, u64 b) {
                if (b <= a) return;
                const Key key{Type::Hold, ++hold_id};
                Subscribe(key, a, b, old.handle, 0);
                auto& part = listeners.at(key);
                part.creator = old.creator;
                part.installation = old.installation;
                part.creator_op = old.creator_op;
                part.acquired = old.acquired;
                part.initialized = old.initialized;
                part.obligation = old.obligation;
            };
            preserve(old.begin, begin);
            preserve(end, old.end);
            Detach(k);
        }
        if (bytes != end - begin) ++failures;
    }
    template <class Fn> void LiveHolds(u64 begin, u64 end, Fn fn) {
        auto it = holds.lower_bound(begin);
        if (it != holds.begin() && std::prev(it)->second->end > begin) --it;
        for (; it != holds.end() && it->first < end; ++it) {
            auto& s = *it->second;
            fn(s, (std::max)(begin, s.begin), (std::min)(end, s.end));
        }
    }
    void Evidence(const Delivery& d, const Subscriber& s, u64 a, u64 b, u64 change, bool frozen) {
        const auto frame = change ? current : d.frame;
        if (!frame) return;
        if (misses.size() >= 32768) {
            ++failures;
            return;
        }
        misses.push_back({frame, d.ordinal, d.version, a, b, s.handle, s.acquired, d.missing,
                          d.partial, d.family, Type::Hold, d.begin, d.end, d.watermark, s.creator,
                          s.creator_op, change, s.initialized, frozen});
    }
    // Audit WriteAccepted before releasing the leaf, even if an observer will
    // detach before the old path drains. Never replay a set on late attach.
    void AuditWrite(const Delivery& d) {
        if (d.family > Family::Inline || !d.frame) return;
        LiveHolds(d.begin, d.end, [&](Subscriber& s, u64 a, u64 b) {
            if (installing_id && s.installation == installing_id) return;
            d.account.Add(&Counts::write_hold_checked);
            if (std::ranges::count_if(d.sent, [&](const Receipt& hit) {
                    return hit.key == s.key && hit.lifetime == s.lifetime && hit.begin == a &&
                           hit.end == b;
                }) != 1) {
                d.account.Add(&Counts::write_hold_less);
                Evidence(d, s, a, b, 0, false);
            }
        });
    }
    void Send(Delivery& d, Family family, u64 begin, u64 end, u64 seq, u64 birth, bool may) {
        if (end <= begin) return;
        Deliver(d, family, begin, end, seq, birth, may);
        AuditWrite(d);
    }
    void Deliver(Delivery& d, Family family, u64 begin, u64 end, u64 seq, u64 birth, bool may) {
        d.account = Bucket(family);
        d.ordinal = ++ordinal;
        d.frame = current;
        d.family = family;
        d.version = seq;
        d.source = birth;
        d.may = may;
        d.begin = begin;
        d.end = end;
        d.watermark = serial;
        d.account.Add(&Counts::writes);
        bool external = false;
        auto notify = [&](Subscriber& s, u64 lo, u64 hi) {
            if (family == Family::Revoke && s.key.type != Type::Ticket) return;
            if (s.key.type == Type::Ticket && s.key.id == own_ticket && family == Family::Inline)
                return;
            if (s.key.type == Type::Hold && installing_id && s.installation == installing_id)
                return;
            if (family == Family::Constant && s.key.type == Type::Image && s.handle == birth)
                return;
            d.sent.push_back({s.key, s.lifetime, s.handle, lo, hi});
            if (s.key.type != Type::Claim) {
                external = true;
                d.account.Add(&Counts::fanout);
            }
            constexpr std::array fields{&Counts::images, &Counts::buffers, &Counts::tickets,
                                        &Counts::claims, &Counts::holds};
            d.account.Add(fields[static_cast<size_t>(s.key.type)]);
        };
        if (family == Family::Image || family == Family::Buffer || family == Family::Direct) {
            const Kind kind = family == Family::Image    ? Kind::Image
                              : family == Family::Buffer ? Kind::BufCopy
                                                         : Kind::Direct;
            if (kind != Kind::Image && reaches >= reach_limit &&
                !cells.contains({kind, birth, begin, end})) {
                ++overflow;
                d.missing = true;
                d.account.Add(&Counts::overflow);
                d.account.Add(&Counts::missing);
                return;
            }
            if (kind == Kind::Image) {
                auto sub = listeners.find({Type::Image, birth});
                if (sub == listeners.end()) {
                    // No stable scalar for an unregistered/scattered write. Do not
                    // mislabel a lack of mapping evidence as zero subscribers.
                    d.missing = true;
                    d.account.Add(&Counts::missing);
                    return;
                }
                begin = (std::max)(begin, sub->second.begin);
                end = (std::min)(end, sub->second.end);
                if (begin >= end) {
                    d.missing = true;
                    d.account.Add(&Counts::missing);
                    return;
                }
                if (begin != d.begin || end != d.end || begin != sub->second.begin ||
                    end != sub->second.end) {
                    // The intersection is known; nothing is inferred about the rest.
                    d.partial = true;
                    d.account.Add(&Counts::partial);
                    auto& cell = cells.at({kind, birth, sub->second.begin, sub->second.end});
                    cell.partial = true;
                    cell.word.fetch_or(2);
                    d.account.Add(&Counts::exceptional);
                    for (auto& edge : cell.edges) {
                        const u64 a = (std::max)(edge.begin, begin), b = (std::min)(edge.end, end);
                        if (a >= b || edge.target->key.type == Type::Claim) continue;
                        if (edge.last >= d.ordinal) ++failures;
                        edge.last = d.ordinal;
                        notify(*edge.target, a, b);
                    }
                    return;
                }
            }
            auto& cell = Get({kind, birth, begin, end});
            auto word = cell.word.load();
            const u64 value = ((seq << 1) | u64{may}) << 2;
            // Every accepted event is sent even for equal stamps. A delayed
            // older event never downgrades the retained current value.
            if (seq >= (word >> 3) && !may && cell.partial) {
                cell.partial = false;
                if (std::ranges::none_of(cell.edges, [](const Edge& e) {
                        return e.target->key.type == Type::Claim;
                    }))
                    word = cell.word.fetch_and(~u64{2}) & ~u64{2};
            }
            const u64 next = (std::max)(word & ~u64{3}, value) | (word & 3);
            if (word & 2) d.account.Add(&Counts::exceptional);
            if (!(word & 3)) {
                if (!cell.word.compare_exchange_strong(word, next)) ++failures;
            } else {
                cell.word.store(next);
                for (auto& e : cell.edges) {
                    if (e.target->key.type == Type::Claim) continue;
                    if (Self(cell.source, e.target->key) || e.last >= d.ordinal) ++failures;
                    e.last = d.ordinal;
                    notify(*e.target, e.begin, e.end);
                }
            }
            if (bool(word & 1) != !d.sent.empty()) ++failures;
        } else {
            // A RAM store or a lifecycle veto has no persistent producer. Its
            // edges come from independent current registrations, not CohBit.
            observers.Visit(begin, end, [&](Subscriber& s) {
                notify(s, (std::max)(begin, s.begin), (std::min)(end, s.end));
            });
        }
        if (!external) {
            d.account.Add(&Counts::zero);
            if (!d.sent.empty()) d.account.Add(&Counts::claims_only);
            d.zero = true;
        }
        if (family == Family::Guest || family == Family::Batch || family == Family::Inline) {
            producers.Visit(begin, end, [&](Cell& c) {
                if (seq <= (c.word.load() >> 3)) return;
                c.partial = true;
                c.word.fetch_or(2);
            });
        }
    }
    // ObligationChanged: an independent versionless publication to current
    // hold lifetimes, even on maintenance, regardless of earlier dirty state.
    void Dirty(u64 begin, u64 end, const std::atomic<u64>& generation, u64 before,
               std::span<const std::pair<u64, u64>> marked) {
        Delivery maintenance;
        maintenance.family = Family::Maintenance;
        maintenance.frame = current;
        maintenance.begin = begin;
        maintenance.end = end;
        maintenance.watermark = serial;
        const bool applying = active && active->ordinal;
        const Delivery& d = applying ? *active : maintenance;
        const Account account = Bucket(d.family);
        account.Add(&Counts::hold_old, marked.size());
        if ((before & 1) || generation.load() != before) {
            account.Add(&Counts::hold_unstable);
            ++failures;
            return;
        }
        const auto change = ++obligation_id;
        u64 delivered = 0, observed = 0;
        LiveHolds(begin, end, [&](Subscriber& s, u64 a, u64 b) {
            if (s.obligation >= change) ++failures;
            s.obligation = change;
            s.changed_begin = a;
            s.changed_end = b;
            account.Add(&Counts::obligation_sent);
            delivered += b - a;
        });
        for (auto [lo, hi] : marked) {
            observed += hi - lo;
            u64 checked = 0;
            observers.Visit(lo, hi, [&](Subscriber& s) {
                if (s.key.type != Type::Hold) return;
                const u64 a = (std::max)(lo, s.begin), b = (std::min)(hi, s.end);
                checked += b - a;
                const bool own = (s.installation && s.installation == installing_id) ||
                                 (applying && s.creator == d.ordinal);
                const bool late = applying && !own && s.acquired > d.watermark;
                const bool sibling =
                    late && d.Op() && s.creator_op == d.Op() && s.creator != d.ordinal;
                account.Add(own         ? &Counts::hold_own
                            : !applying ? &Counts::hold_maintenance
                            : sibling   ? &Counts::hold_sibling
                            : late      ? &Counts::hold_late
                                        : &Counts::hold_write);
                if (!s.initialized) account.Add(&Counts::hold_uninitialized);
                // Preserve the old comparator as a counterfactual, never as the
                // source of obligation delivery. Self/maintenance had no such test.
                if (applying && !own) {
                    u64 at = a;
                    while (at < b) {
                        u64 through = at;
                        for (const auto& hit : d.sent) {
                            if (hit.key.type == Type::Hold && hit.handle == s.handle &&
                                hit.begin <= at)
                                through = (std::max)(through, hit.end);
                        }
                        if (through == at) break;
                        at = through;
                    }
                    if (at < b) {
                        account.Add(&Counts::frozen_less);
                        Evidence(d, s, at, b, change, true);
                    }
                    if ((at < b) != late) ++failures;
                }
                if (s.obligation == change && s.initialized && s.changed_begin <= a &&
                    b <= s.changed_end)
                    account.Add(&Counts::hold_matched);
                else {
                    account.Add(&Counts::hold_less);
                    Evidence(d, s, a, b, change, false);
                }
            });
            if (checked != hi - lo) account.Add(&Counts::hold_unregistered);
        }
        if (delivered != observed) ++failures;
    }
    // One inherited copy, not a new mint. Count a listener once, but retain
    // each clipped interval so gaps in its coverage cannot match an old decision.
    void Inherit(Delivery& d, u64 birth, u64 stamp, const CopyNote& note) {
        auto it = listeners.find({Type::Image, birth});
        if (it == listeners.end()) {
            ++failures;
            return;
        }
        auto& dst = it->second;
        auto& cell = cells.at({Kind::Image, birth, dst.begin, dst.end});
        cell.partial = true;
        cell.word.store((stamp << 2) | (cell.word.load() & 1) | 2);
        d.account = Bucket(Family::Join);
        d.family = Family::Join;
        d.source = birth;
        d.begin = dst.begin;
        d.end = dst.end;
        d.frame = current;
        d.version = stamp >> 1;
        d.watermark = serial;
        d.ordinal = ++ordinal;
        d.account.Add(&Counts::writes);
        d.account.Add(&Counts::exceptional);
        for (auto& edge : cell.edges) {
            auto& target = *edge.target;
            if (target.key.type == Type::Claim) continue;
            bool delivered = false;
            for (auto [a, b] : note.spans) {
                const u64 lo = (std::max)(a, edge.begin), hi = (std::min)(b, edge.end);
                if (lo >= hi) continue;
                d.sent.push_back({target.key, target.lifetime, target.handle, lo, hi});
                delivered = true;
            }
            if (delivered) {
                if (edge.last >= d.ordinal) ++failures;
                edge.last = d.ordinal;
                d.account.Add(&Counts::fanout);
                d.account.Add(target.key.type == Type::Image    ? &Counts::images
                              : target.key.type == Type::Buffer ? &Counts::buffers
                              : target.key.type == Type::Hold   ? &Counts::holds
                                                                : &Counts::tickets);
            }
        }
        if (d.sent.empty()) d.account.Add(&Counts::zero);
    }
};

// All exceptions are diagnostic failures. Once an allocation fails the graph
// may be incomplete, so stop using it. Never propagate into a production catch.
Graph& State() {
    static Graph* g = new Graph;
    return *g;
}
std::atomic<bool> failed{};
template <class Fn> void With(Fn fn) noexcept {
    static const bool enabled = [] {
        const char* c = std::getenv("EDEN_NX2_THREAD_CENSUS");
        return c && *c == '1' && std::getenv("EDEN_NX2_THREAD_CENSUS_OUT");
    }();
    if (!enabled || selftest_running || failed.load(std::memory_order_relaxed)) return;
    try {
        auto& g = State();
        std::scoped_lock lock{g.mutex};
        if (failed.load(std::memory_order_relaxed)) return;
        try {
            fn(g);
        } catch (...) {
            failed.store(true);
        }
    } catch (...) {
        failed.store(true);
    }
}
void Start(Delivery& d, Family family, u64 begin, u64 end, u64 seq, u64 birth = 0,
           bool may = false) {
    With([&](Graph& g) { g.Send(d, family, begin, end, seq, birth, may); });
    // These physical routes are not CohDir edges. Probe outside the graph lock;
    // bins overlap and no observation authorizes skipping a store or an adapter.
    if (!d.frame || !d.zero || family > Family::Inline) return;
    const u64 size = end - begin;
    const u8 flags = InvalSkip::FlagsIn(begin, size) & ~InvalSkip::CohBit;
    const bool direct = Nx2Direct::Pages::AnyIn(begin, size);
    const bool modified = Tegra::Nx2IsRangeGpuModified(begin, size);
    With([&](Graph&) {
        d.account.Add(&Counts::no_flags, !flags && !direct && !modified);
        d.account.Add(&Counts::flag_image, !!(flags & InvalSkip::ImageBit));
        d.account.Add(&Counts::flag_query, !!(flags & InvalSkip::QueryBit));
        d.account.Add(&Counts::flag_report, !!(flags & InvalSkip::ReportBit));
        d.account.Add(&Counts::flag_shader,
                      !!(flags & (InvalSkip::ShaderBit | InvalSkip::RejectedBit)));
        d.account.Add(&Counts::flag_trap, !!(flags & InvalSkip::TrapBit));
        d.account.Add(&Counts::flag_tracker, !!(flags & InvalSkip::TrackerBit));
        d.account.Add(&Counts::flag_direct, direct);
        d.account.Add(&Counts::flag_gpu, modified);
    });
}
void Attach(Key key, u64 begin, u64 end, u64 handle = 0, u64 stamp = 0) {
    With([&](Graph& g) { g.Subscribe(key, begin, end, handle, stamp); });
}
void Detach(Key key) {
    With([&](Graph& g) { g.Detach(key); });
}

// Independent, concrete old decisions. An entry can split a single notification
// into many decisions. Compare coverage and lifetime, not the two raw totals.
u64 Covered(const Graph& g, const Delivery& d, Type type, u64 id, u64 lo, u64 hi, bool by_handle) {
    u64 at = lo;
    while (at < hi) {
        u64 through = at;
        for (const auto& hit : d.sent) {
            if (hit.key.type != type || hit.begin > at || hit.end <= at) continue;
            if (type != Type::Buffer && (by_handle ? hit.handle : hit.key.id) != id) continue;
            if ((by_handle && type != Type::Hold) || type == Type::Buffer) {
                auto current = g.listeners.find(hit.key);
                if (current == g.listeners.end() || current->second.lifetime != hit.lifetime)
                    continue;
            }
            through = (std::max)(through, hit.end);
        }
        if (through == at) break;
        at = through;
    }
    return at;
}
void Require(Type type, u64 id, u64 lo, u64 hi, u64 Counts::* field, bool by_handle = false) {
    With([&](Graph& g) {
        if (!active || !active->ordinal) {
            if (g.current) ++g.unscoped;
            return;
        }
        auto& d = *active;
        d.account.Add(field);
        const u64 at = Covered(g, d, type, id, lo, hi, by_handle);
        if (at >= hi) {
            d.account.Add(&Counts::matched);
            return;
        }
        d.account.Add(&Counts::less);
        d.account.Add(&Counts::less_missing, d.missing);
        d.account.Add(&Counts::less_partial, d.partial);
        u64 lifetime{};
        g.observers.Visit(at, hi, [&](Subscriber& s) {
            if (s.key.type == type &&
                (type == Type::Buffer || (by_handle ? s.handle : s.key.id) == id))
                lifetime = (std::max)(lifetime, s.lifetime);
        });
        if (lifetime > d.watermark) d.account.Add(&Counts::late);
        if (d.frame && g.misses.size() < 32768)
            g.misses.push_back({d.frame, d.ordinal, d.version, at, hi, id, lifetime, d.missing,
                                d.partial, d.family, type, d.begin, d.end, d.watermark});
        else if (d.frame)
            ++g.failures;
    });
}
void Uncompared(u64 Counts::* field, u64 amount = 1) noexcept {
    With([&](Graph& g) {
        (active ? active->account : g.Bucket(Family::Maintenance)).Add(field, amount);
    });
}
void CheckVersions(const Entry& entry, u64 seq);
void Invalidate(const Entry& entry, View writer, u64 seq) {
    if (selftest_running) return;
    if (!active || (active->version != seq && active->family != Family::Join)) {
        With([](Graph& g) {
            if (g.current) ++g.unscoped;
        });
        return;
    }
    if (writer.kind != Kind::Ram) CheckVersions(entry, seq);
    for (u8 i = 0; i < entry.replica_count; ++i) {
        const auto prior = entry.replicas[i];
        if (prior == writer || (active->family == Family::Constant && prior.kind == Kind::Image &&
                                active->source == prior.Handle()))
            continue;
        if (prior.kind == Kind::Image)
            Require(Type::Image, prior.Handle(), entry.begin, entry.end, &Counts::invalidations,
                    true);
        else if (prior.kind == Kind::BufCopy)
            Require(Type::Buffer, 0, entry.begin, entry.end, &Counts::invalidations);
        else
            With([&](Graph&) { active->account.Add(&Counts::metadata); });
    }
}

// A proof token belongs to the frame that made the copy. Track exact winning
// intervals in parallel with the eager overlay, including backward passes. A
// destination rebuild is not demand. Reading a frozen source, a cut or a live
// link is. Multiple reads of one copy count once per reason and once overall.
struct ProofToken {
    Account account;
    unsigned seen{};
    ~ProofToken() {
        if (!seen && account.all) With([&](Graph&) { account.Add(&Counts::retired_unread); });
    }
};
using ProofId = std::shared_ptr<ProofToken>;
struct ProofRun {
    u64 begin, end;
    ProofId token;
};
struct Proofs {
    std::vector<ProofRun> runs;
    void Read(u64 begin, u64 end, unsigned reason) const noexcept {
        auto it = std::lower_bound(runs.begin(), runs.end(), begin,
                                   [](const ProofRun& r, u64 a) { return r.end <= a; });
        for (; it != runs.end() && it->begin < end; ++it) {
            auto& token = *it->token;
            if (token.seen & reason) continue; // all recipe access is under view_mutex
            With([&](Graph&) {
                if (!token.seen) token.account.Add(&Counts::demanded);
                token.account.Add(reason == 1   ? &Counts::link
                                  : reason == 2 ? &Counts::copy
                                                : &Counts::cut);
                token.seen |= reason;
            });
        }
    }
};
struct Recipe {
    ProofId token;
    Proofs next;
    size_t cursor{};
    void Step(const Proofs& old, u64 lo, u64 hi, bool replace, u64 value) noexcept {
        if (selftest_running || failed.load(std::memory_order_relaxed)) return;
        try {
            auto emit = [&](u64 a, u64 b, const ProofId& id) {
                if (b <= a || !id) return;
                if (!next.runs.empty() && next.runs.back().token == id && next.runs.back().end == a)
                    next.runs.back().end = b;
                else
                    next.runs.push_back({a, b, id});
            };
            if (replace) {
                if (value && !token) {
                    With([&](Graph& g) {
                        if (!g.current) return;
                        token = std::make_shared<ProofToken>();
                        token->account = g.Bucket(Family::Join);
                        token->account.Add(&Counts::proof);
                    });
                }
                if (value) emit(lo, hi, token);
                return; // replaced holes have no positive proof
            }
            while (cursor < old.runs.size() && old.runs[cursor].end <= lo)
                ++cursor;
            for (size_t i = cursor; i < old.runs.size() && old.runs[i].begin < hi; ++i) {
                const auto& r = old.runs[i];
                emit((std::max)(lo, r.begin), (std::min)(hi, r.end), r.token);
            }
        } catch (...) {
            failed.store(true);
        }
    }
    void Commit(Proofs& dst) noexcept {
        dst.runs.swap(next.runs);
        next.runs.clear();
        cursor = 0;
    }
};

// Exercise the real shadow graph, including a removed notification and a
// recycled image handle which must not satisfy the old delivery by identity.
bool Control() noexcept try {
    Graph g;
    g.current = 1;
    const Key owner{Type::Image, 1}, peer{Type::Image, 2}, claim{Type::Claim, 1},
        ticket{Type::Ticket, 1};
    g.Subscribe(owner, 100, 200, 11, 0);
    g.Subscribe(claim, 140, 170, 0, 0);
    auto& cell = g.cells.at({Kind::Image, 1, 100, 200});
    Delivery first;
    g.Send(first, Family::Image, 100, 200, 3, 1, false);
    if (!first.sent.empty() || cell.word.load() != 26) return false;
    g.Subscribe(peer, 120, 160, 22, 0);
    g.Subscribe(ticket, 150, 180, 0, 0);
    if (cell.edges.size() != 3 || cell.edges[1].snapshot != 6 || cell.word.load() != 27)
        return false;
    Delivery a, b;
    g.Send(a, Family::Image, 100, 200, 4, 1, true);
    g.Send(b, Family::Image, 100, 200, 4, 1, true);
    if (a.sent.size() != 2 || b.sent.size() != 2 || a.ordinal + 1 != b.ordinal ||
        Covered(g, a, Type::Image, 22, 120, 160, true) != 160 ||
        Covered(g, a, Type::Ticket, 1, 150, 181, false) != 180)
        return false;
    b.sent.pop_back();
    if (Covered(g, b, Type::Ticket, 1, 150, 180, false) != 150) return false;
    Delivery store;
    g.Send(store, Family::Guest, 145, 165, 5, 0, false);
    if (store.sent.size() != 4 || Covered(g, store, Type::Claim, 1, 145, 165, false) != 165)
        return false;
    g.Detach(peer);
    g.Subscribe({Type::Image, 3}, 120, 160, 22, 0);
    if (Covered(g, a, Type::Image, 22, 120, 160, true) != 120) return false;
    g.Detach({Type::Image, 3});
    g.Detach(ticket);
    g.Detach(claim);
    if (cell.word.load() & 1) return false;
    Delivery whole;
    g.Send(whole, Family::Image, 100, 200, 6, 1, false);
    if (cell.word.load() != 48 || !whole.sent.empty()) return false;
    g.Detach(owner);
    g.Subscribe({Type::Buffer, 7}, 100, 200, 33, 0);
    Delivery buffer, direct;
    g.Send(buffer, Family::Buffer, 110, 130, 7, 0, true);
    g.Send(direct, Family::Direct, 110, 130, 8, 0, true);
    if (!buffer.sent.empty() || direct.sent.size() != 1) return false;
    g.reach_limit = g.reaches;
    Delivery capped;
    g.Send(capped, Family::Direct, 115, 130, 9, 0, true);
    if (!capped.missing || g.overflow != 1 || g.cells.size() != 2) return false;
    g.Disconnect(100, 200, true);
    g.Detach({Type::Buffer, 7});
    g.Subscribe(owner, 100, 200, 11, 0);
    Delivery partial;
    g.Send(partial, Family::Image, 90, 200, 9, 1, false);
    if (!partial.partial || partial.zero || partial.begin != 90 || partial.end != 200) return false;
    g.HoldRange(100, 170, true);
    Delivery sibling;
    g.Send(sibling, Family::Buffer, 200, 220, 10, 0, true);
    Delivery write;
    g.Send(write, Family::Image, 100, 200, 10, 1, false);
    if (write.sent.size() != 1 || write.sent.front().key.type != Type::Hold) return false;
    std::atomic<u64> generation{2};
    const std::pair<u64, u64> actual[]{{100, 200}};
    auto lost = write;
    lost.sent.clear(); // a deleted preexisting receipt stays red even before application
    g.AuditWrite(lost);
    {
        Scope installer{sibling};
        g.HoldRange(170, 220, true);
    }
    {
        Scope publish{write};
        g.Dirty(100, 200, generation, 2, actual);
        g.holds.at(170)->obligation = 0; // the dirty credit is consumed before maintenance
    }
    g.Dirty(100, 200, generation, 2, actual);
    const auto& w = *write.account.all;
    const auto& m = *g.Bucket(Family::Maintenance).all;
    if (w.hold_write != 1 || w.hold_sibling != 1 || w.frozen_less != 1 || w.hold_matched != 2 ||
        w.hold_less || w.write_hold_less != 1 || m.hold_maintenance != 2 || m.hold_matched != 2)
        return false;
    g.HoldRange(120, 180, false);
    g.HoldRange(100, 120, false);
    if (g.holds.at(180)->acquired >= g.holds.at(180)->lifetime || !g.holds.at(180)->initialized)
        return false;
    g.HoldRange(180, 220, false);
    g.Detach(owner);
    g.Disconnect(200, 220, true);
    Graph dropped;
    dropped.current = 1;
    dropped.HoldRange(100, 200, true);
    dropped.holds.clear(); // missing live obligation despite an initially dirty slot
    dropped.Dirty(100, 200, generation, 2, actual);
    if (dropped.Bucket(Family::Maintenance).all->hold_less != 1 || !dropped.failures) return false;
    return g.listeners.empty() && g.cells.empty() && !g.failures && g.restored;
} catch (...) {
    return false;
}

void Dump() noexcept try {
    const char* target = std::getenv("EDEN_NX2_THREAD_CENSUS_OUT");
    if (!target || !*target) return;
    std::map<u64, Frame> frames;
    std::vector<Miss> misses;
    u64 failures{}, unscoped{}, restored{}, cells{}, listeners{}, overflow{}, incomplete{};
    With([&](Graph& g) {
        for (auto& [id, frame] : g.frames) {
            if (frame.complete)
                frames.emplace(id, frame);
            else
                ++incomplete;
        }
        overflow = g.overflow;
        misses = g.misses;
        failures = g.failures;
        unscoped = g.unscoped;
        restored = g.restored;
        cells = g.cells.size();
        listeners = g.listeners.size();
    });
    if (frames.empty() && !failed.load()) return;
    std::unique_ptr<std::FILE, decltype(&std::fclose)> file{
        std::fopen((std::string{target} + ".signals").c_str(), "wx"), std::fclose};
    if (!file) {
        LOG_ERROR(HW_GPU, "coh signal: open failed");
        return;
    }
    for (const auto& [frame, row] : frames) {
        fmt::print(file.get(), "cells frame={} total={}\n", frame, row.cells);
        for (size_t i = 0; i < names.size(); ++i) {
            for (bool back : {false, true}) {
                const auto& c = (back ? row.back : row.all)[i];
                fmt::print(
                    file.get(),
                    "signal frame={} scope={} family={} writes={} zero={} fanout={} "
                    "images={} buffers={} tickets={} claims={} exceptional={} "
                    "invalidations={} cuts={} "
                    "revokes={} matched={} less={} late={} missing={} metadata={} proof={} "
                    "demanded={} "
                    "link={} copy={} cut={} retired_unread={} claims_only={} holds={} hold_old={} "
                    "hold_write={} hold_maintenance={} hold_own={} hold_matched={} hold_less={} "
                    "hold_unstable={} partial={} less_missing={} less_partial={} overflow={} "
                    "versions={} uncompared_barrier={} uncompared_landing={} uncompared_upload={} "
                    "uncompared_split={} uncompared_void={} uncompared_buffer={} "
                    "uncompared_abandon={} uncompared_unmap={} uncompared_version={} no_flags={} "
                    "flag_image={} flag_query={} flag_report={} flag_shader={} flag_trap={} "
                    "flag_tracker={} flag_direct={} flag_gpu={} uncompared_gpu_cut={} "
                    "hold_unregistered={} write_hold_checked={} write_hold_less={} "
                    "obligation_sent={} "
                    "hold_sibling={} hold_late={} hold_uninitialized={} frozen_less={}\n",
                    frame, back ? "back" : "all", names[i], c.writes, c.zero, c.fanout, c.images,
                    c.buffers, c.tickets, c.claims, c.exceptional, c.invalidations, c.cuts,
                    c.revokes, c.matched, c.less, c.late, c.missing, c.metadata, c.proof,
                    c.demanded, c.link, c.copy, c.cut, c.retired_unread, c.claims_only, c.holds,
                    c.hold_old, c.hold_write, c.hold_maintenance, c.hold_own, c.hold_matched,
                    c.hold_less, c.hold_unstable, c.partial, c.less_missing, c.less_partial,
                    c.overflow, c.versions, c.uncompared_barrier, c.uncompared_landing,
                    c.uncompared_upload, c.uncompared_split, c.uncompared_void, c.uncompared_buffer,
                    c.uncompared_abandon, c.uncompared_unmap, c.uncompared_version, c.no_flags,
                    c.flag_image, c.flag_query, c.flag_report, c.flag_shader, c.flag_trap,
                    c.flag_tracker, c.flag_direct, c.flag_gpu, c.uncompared_gpu_cut,
                    c.hold_unregistered, c.write_hold_checked, c.write_hold_less, c.obligation_sent,
                    c.hold_sibling, c.hold_late, c.hold_uninitialized, c.frozen_less);
            }
        }
    }
    for (const auto& m : misses) {
        if (!frames.contains(m.frame)) continue;
        fmt::print(file.get(),
                   "less frame={} ordinal={} seq={} begin={} end={} target={} birth={} family={} "
                   "type={} missing={} partial={} event_begin={} event_end={} watermark={} "
                   "creator={} creator_op={} obligation={} initial={} frozen={}\n",
                   m.frame, m.ordinal, m.seq, m.begin, m.end, m.id, m.life,
                   names[static_cast<size_t>(m.family)], static_cast<unsigned>(m.type),
                   m.missing ? 1 : 0, m.partial ? 1 : 0, m.event_begin, m.event_end, m.watermark,
                   m.creator, m.creator_op, m.obligation, m.initial ? 1 : 0, m.frozen ? 1 : 0);
    }
    fmt::print(file.get(),
               "end intervals={} failures={} unscoped={} restored={} cells={} listeners={} "
               "overflow={} incomplete={}\n",
               frames.size(), failures + failed.load(), unscoped, restored, cells, listeners,
               overflow, incomplete);
    if (std::fflush(file.get()) || std::ferror(file.get()))
        LOG_ERROR(HW_GPU, "coh signal: write failed");
} catch (...) {
    LOG_ERROR(HW_GPU, "coh signal: dump failed");
}
} // namespace Signal
