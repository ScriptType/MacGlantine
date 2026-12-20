// SPDX-License-Identifier: GPL-3.0-or-later
// Included from nx2_coh_landing.inc. Only diagnostic builds consume witness data.
// Diagnostic only. Values come from a recorded constant or the actual discarded staging
// bytes, never from the RAM being checked. Keep unknown coverage explicit until resolved.
struct Discarded {
    u64 begin, end, seq;
    View source;
    std::shared_ptr<DiscardSample> sample;
    bool armed = false;
};
std::vector<Discarded> discarded;
u64 discard_bytes{}, witnessed{}, different{}, unavailable{}, awaiting{}, captured_bytes{};
u64 arm_attempts{}, arm_requested{}, arm_new{}, retired_bytes{}, replaced_bytes{};
u64 native_reads{}, copied_reads{}, overlapping_reads{}, active_reads{}, lost_trace{};
void CompareDiscard(const DiscardSample& sample, u64 offset, u8 actual) {
    if (offset >= sample.bytes.size() ||
        (!sample.mask.empty() && (offset >= sample.mask.size() || !sample.mask[offset]))) {
        ++unavailable; // a read without a corresponding texel is not a proven match
    } else {
        ++witnessed;
        different += actual != sample.bytes[offset];
    }
}
// Under dir_mutex. Remove the exact intersection on its first event, even if the
// comparison waits for staging. No later read, overwrite or unmap can count it again.
template <typename Fn>
void ConsumeDiscard(u64 begin, u64 end, u64 seq, Fn&& consume) {
    for (size_t i = discarded.size(); i--;) {
        auto& d = discarded[i];
        if (d.seq >= seq || d.end <= begin || end <= d.begin) {
            continue;
        }
        consume(d, (std::max)(begin, d.begin), (std::min)(end, d.end));
        const auto old_begin = d.begin, old_end = d.end;
        if (d.begin < begin)
            Interest(d.begin, begin, +1);
        if (end < d.end) {
            Interest(end, d.end, +1);
            Discarded tail = d;
            tail.begin = end;
            discarded.push_back(std::move(tail));
        }
        Interest(old_begin, old_end, -1);
        if (begin <= discarded[i].begin) {
            discarded.erase(discarded.begin() + i);
        } else {
            discarded[i].end = begin;
        }
    }
}
void OverwriteWitness(u64 begin, u64 end, u64 seq, bool unmap) {
    if (!Diagnostics && !selftest_running)
        return;
    if (!CohCensus::on || discarded.empty()) {
        return;
    }
    ConsumeDiscard(begin, end, seq, [&](const Discarded& d, u64 lo, u64 hi) {
        if (unmap) {
            retired_bytes += hi - lo;
        } else if (d.armed) {
            replaced_bytes += hi - lo;
        } else {
            lost_trace += hi - lo;
        }
    });
}

struct Accounting {
    u64 untouched{}, unknown{}, unarmed{};
};
Accounting Remaining() {
    Accounting a{0, unavailable, lost_trace};
    for (const auto& d : discarded) {
        if (!d.armed) {
            a.unarmed += d.end - d.begin;
        } else if (d.source.kind != Kind::Const && (!d.sample || d.sample->bytes.empty())) {
            a.unknown += d.end - d.begin;
        } else {
            a.untouched += d.end - d.begin;
        }
    }
    return a;
}

bool testing_refresh{};
void Discard(const Entry& entry) {
    if (!CohCensus::on || (selftest_running && !testing_refresh)) {
        return;
    }
    OverwriteWitness(entry.begin, entry.end, ~u64{0});
    Discarded d{entry.begin, entry.end, entry.seq, entry.writer, {}};
    discard_bytes += d.end - d.begin;
    Interest(d.begin, d.end, +1);
    discarded.push_back(std::move(d));
}

void RecordAge(u64 begin, u64 end, u64 born, bool retired) {
    auto& age = ticket_ages[{begin, end}];
    const u64 elapsed = present_count - born;
    age.peak = (std::max)(age.peak, elapsed);
    age.over_four += elapsed > 4;
    age.retired += retired;
}

void DumpLandings() {
    std::scoped_lock lock{dir_mutex};
    for (size_t p = 0; p < landing_counts.size(); ++p) {
        const auto& sums = landing_counts[p];
        std::string text;
        u64 total = 0;
        for (size_t i = 0; i < sums.bytes.size(); ++i) {
            total += sums.bytes[i];
            text += fmt::format(" {}={}", decision_names[i], sums.bytes[i]);
        }
        LOG_INFO(HW_GPU,
                 "EDEN_NX2_COH_DIR landing_plan {} tickets={} adopted={} revoked={} "
                 "bytes={} skip={} upload={}{}",
                 path_names[p], sums.tickets, sums.adopted, sums.revoked, total,
                 total - sums.bytes[0] - sums.bytes[1], sums.upload, text);
    }
    const auto left = Remaining();
    const u64 classified = replaced_bytes + witnessed + retired_bytes + left.untouched;
    LOG_INFO(HW_GPU,
             "EDEN_NX2_COH_DIR abandon_witness discarded={} compared={} differing_reads={} "
             "unavailable={} pending_unknown={} awaiting={} captured={}",
             discard_bytes, witnessed, different, unavailable, left.unknown - unavailable, awaiting,
             captured_bytes);
    LOG_INFO(
        HW_GPU,
        "EDEN_NX2_COH_DIR abandon_account discarded={} overwritten={} read_equal={} "
        "read_differing={} retired={} untouched={} unarmed={} unknown={} awaiting={} classified={}",
        discard_bytes, replaced_bytes, witnessed - different, different, retired_bytes,
        left.untouched, left.unarmed, left.unknown, awaiting, classified);
    LOG_INFO(HW_GPU,
             "EDEN_NX2_COH_DIR abandon_reads observed_reads={} native={} copied={} "
             "while_live={} overlaps={} arm_attempts={} requested_pages={} armed_new={} "
             "retired_bytes={} replaced_bytes={}",
             native_reads + copied_reads, native_reads, copied_reads, active_reads,
             overlapping_reads, arm_attempts, arm_requested, arm_new, retired_bytes,
             replaced_bytes);
    LOG_INFO(HW_GPU, "EDEN_NX2_COH_DIR span_check bytes={} different_runs={} busy={}",
             span_bytes.load(), span_differ.load(), landing_busy.load());
    for (auto [t, through] : outstanding) {
        if (t->path == Path::ImagePop) {
            RecordAge(t->begin, t->end, t->recorded, false);
        }
    }
    for (const auto& [range, age] : ticket_ages) {
        LOG_INFO(
            HW_GPU,
            "EDEN_NX2_COH_DIR ticket_age [{:#x},{:#x}) max={} over_four={} retired={} queue_max={}",
            range.first, range.second, age.peak, age.over_four, age.retired, age.queue_peak);
    }
}
} // Anonymous namespace

std::shared_ptr<DiscardSample> SampleDiscard(u64 handle, u64 begin, u64 end, bool buffer) {
    std::scoped_lock lock{dir_mutex};
    std::shared_ptr<DiscardSample> sample;
    for (auto& d : discarded) {
        if (!d.sample && d.source == (buffer ? BufView : View::Of(Kind::Image, handle)) && begin <= d.begin &&
            d.end <= end) {
            if (!sample) {
                sample = std::make_shared<DiscardSample>();
                sample->base = begin;
            }
            d.sample = sample;
        }
    }
    return sample;
}

void ResolveDiscard(const std::shared_ptr<DiscardSample>& sample, std::vector<u8> bytes,
                    std::vector<u8> mask) {
    std::scoped_lock lock{dir_mutex};
    captured_bytes += bytes.size();
    sample->bytes = std::move(bytes);
    sample->mask = std::move(mask);
    for (const auto& [offset, value] : sample->early_reads) {
        CompareDiscard(*sample, offset, value);
        --awaiting;
    }
    sample->early_reads.clear();
}

void WitnessRead(u64 begin, u64 size, const u8* copied) noexcept {
    if (!settle || !CohCensus::on || !host_pointer || !size) {
        return;
    }
    std::scoped_lock lock{dir_mutex};
    if (Diagnostics && !selftest_running) {
        ++(copied ? copied_reads : native_reads);
        active_reads += !discarded.empty();
    }
    bool hit = false;
    try {
        ConsumeDiscard(begin, begin + size, ~u64{0}, [&](const Discarded& d, u64 lo, u64 hi) {
            if (Diagnostics && !selftest_running && !hit) {
                ++overlapping_reads;
                hit = true;
            }
            for (u64 at = lo; at < hi; ++at) {
                const u8* value = copied ? copied + (at - begin) : host_pointer(host_context, at);
                if (!value) {
                    ++unavailable;
                } else if (d.source.kind == Kind::Const) {
                    ++witnessed;
                    different += *value != static_cast<u8>(d.source.id >> (8 * (at & 3)));
                } else if (!d.sample) {
                    ++unavailable;
                } else if (d.sample->bytes.empty()) {
                    d.sample->early_reads.emplace_back(at - d.sample->base, *value);
                    ++awaiting;
                } else {
                    CompareDiscard(*d.sample, at - d.sample->base, *value);
                }
            }
        });
    } catch (...) {
        ++unavailable;
    }
}

void TraceConfirmed(u64 begin, u64 end) noexcept {
    std::scoped_lock lock{dir_mutex};
    for (auto& d : discarded) {
        if (begin <= d.begin && d.end <= end) {
            d.armed = true;
        }
    }
}

void TraceConsumed(u64 page) noexcept {
    // The trap only covers the first native access to this page. Never classify the
    // remainder as untouched after that access has reopened native access.
    std::scoped_lock lock{dir_mutex};
    try {
        ConsumeDiscard(page, page + 4096, ~u64{0},
                       [](const Discarded&, u64 lo, u64 hi) { lost_trace += hi - lo; });
    } catch (...) {
        ++unavailable;
    }
}

namespace {
