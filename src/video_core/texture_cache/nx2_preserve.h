// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <memory>
#include <mutex>
#include <span>
#include <utility>
#include <vector>

#include "common/common_types.h"

namespace VideoCommon::Preserve {

struct Range {
    u64 address, size;
    bool Overlaps(Range other) const {
        return size && other.size && address < other.address + other.size && other.address < address + size;
    }
    bool operator==(const Range&) const = default;
};

// A run stops at both a device discontinuity and a backing discontinuity. The
// admission below prevents unmap/remap ABA even if the pointer would be reused.
struct Run {
    u64 offset;
    Range device;
    const u8* host;
    // Exceptional raw device changes never wait for the GPU. An old pop
    // must not follow such a change, even to a numerically identical page.
    mutable bool revoked{};
    mutable bool observed{}; // only under the full, page-aligned DMM counter_guard
    bool Revoked() const { return std::atomic_ref{revoked}.load(std::memory_order_acquire); }
    bool operator==(const Run& other) const {
        return offset == other.offset && device == other.device && host == other.host &&
               Revoked() == other.Revoked();
    }
};

struct Access {
    std::mutex& publication;
    const Run& run;
};

struct Change {
    enum class Kind { Pages, Unmap, Tiles, Device, Release } kind;
    size_t space;
    std::span<const Range> ranges;
    std::span<const std::pair<DAddr, size_t>> aliases{};
    bool destroy{};
};

struct Image {
    // A scattered image has no full directory registration. Its live Vulkan
    // object remains owned by the download, including across slot recycling.
    u64 birth, stamp, retained_handle;
    Range footprint;
    bool native;
    std::vector<Run> runs;
    bool operator==(const Image&) const = default;
};

enum class Admission { Ready, Contention, Drift, Mixed, Refused, Unavailable, Landing, OffRecorder, Abandoned, Dependency };

// A declined preserve is not a rejected guest operation, and grants no
// coherence credit. Report these compatibility exceptions in DIAG only.
inline bool LegacyFallback(Admission reason) {
#ifdef NX2_COH_DIAG
    struct Counts {
        std::atomic<u64> values[static_cast<size_t>(Admission::Dependency) + 1]{};
        ~Counts() {
            const auto get = [&](Admission key) { return values[static_cast<size_t>(key)].load(); };
            std::fprintf(stderr, "L4_PRESERVE refused_contention=%llu refused_drift=%llu "
                                 "preserve_refused_mixed=%llu refused_pin=%llu "
                                 "refused_unavailable=%llu refused_landing=%llu "
                                 "preserve_offrecorder=%llu preserve_abandoned_offrecorder=%llu "
                                 "refused_dependency=%llu\n",
                         get(Admission::Contention), get(Admission::Drift), get(Admission::Mixed),
                         get(Admission::Refused), get(Admission::Unavailable), get(Admission::Landing),
                         get(Admission::OffRecorder), get(Admission::Abandoned), get(Admission::Dependency));
        }
    };
    static Counts counts;
    counts.values[static_cast<size_t>(reason)].fetch_add(1, std::memory_order_relaxed);
#else
    (void)reason;
#endif
    return true;
}

struct Batch {
    // A CPU-only page publication cut, never held over a GPU or stripe wait.
    std::mutex publication;
    std::vector<Image> images;
    // Counts describe CPU disposition, never byte credit. Only an observed
    // fence followed by pop can release an admitted hold, including a skip.
    size_t recorded{}, landed{}, skipped{};
    // No implicit close: external cancellation can leave work in flight.
    std::function<void()> close;

    bool Overlaps(Range range) const {
        for (const auto& image : images) {
            for (const auto& run : image.runs) {
                if (run.device.Overlaps(range)) return true;
            }
        }
        return false;
    }
};

// Per device. Not an ownership directory: the only entries are real texture
// downloads and the old allocations whose release they delay. No callback or
// GPU wait under guard. The recorder owns the retirement continuations; the
// fence thread only publishes the outcome after releasing the cache lock.
class Backings {
public:
    [[gnu::noinline]] Backings() noexcept {}
    [[gnu::noinline]] ~Backings() noexcept {}

    bool Admit(const std::shared_ptr<Batch>& batch) {
        std::scoped_lock lk{guard};
        if (stopped || std::ranges::any_of(retire, [&](const Release& r) {
                return batch->Overlaps(r.device);
            })) return false;
        active.push_back(batch);
        pending.store(true, std::memory_order_release);
        return true;
    }

    [[nodiscard]] bool Pending() const { return pending.load(std::memory_order_acquire); }
    [[nodiscard]] bool Held(Range range) const {
        if (!Pending()) return false;
        std::scoped_lock lk{guard};
        return HeldLocked(range);
    }

    bool Conflicts(Range range, bool replacing = false) const {
        if (!Pending() && !queued.load(std::memory_order_acquire)) return false;
        std::scoped_lock lk{guard};
        if (HeldLocked(range)) return true;
        return std::ranges::any_of(retire, [&](const Release& r) {
            // Only the scheduler executing this old unmap can enter it. A new
            // mapping is always barred, even from a reentrant callback.
            return (replacing || &r != executing) && range.Overlaps(r.device);
        });
    }

    // Only the exceptional callers that bypass the recorder (e.g. S1
    // UnmapHandle) reach here with a live hold. Keep base mutation ordering;
    // do not wait, queue a raw operation or release the old pin early.
    template <class Remove>
    void OffRecorder(Range range, bool replacing, Remove&& remove) {
        if (!Pending() && !queued.load(std::memory_order_acquire)) return;
        std::vector<std::shared_ptr<Batch>> affected;
        {
            std::scoped_lock lk{guard};
            for (const auto& batch : active) {
                if (batch->Overlaps(range)) affected.push_back(batch);
            }
            if (affected.empty() && std::ranges::none_of(retire, [&](const Release& r) {
                    return (replacing || &r != executing) && range.Overlaps(r.device);
                })) return;
        }
        LegacyFallback(Admission::OffRecorder);
        for (const auto& batch : affected) {
            for (const auto& image : batch->images) {
                for (const auto& run : image.runs) {
                    if (!range.Overlaps(run.device)) continue;
                    {
                        std::scoped_lock cut{batch->publication};
                        if (!std::atomic_ref{run.revoked}.exchange(true, std::memory_order_acq_rel)) {
                            LegacyFallback(Admission::Abandoned);
                        }
                    }
                    // A concurrent abandoner may have marked but not yet
                    // removed the observer. Every entrant completes this cut.
                    remove(run);
                }
            }
        }
    }

    // A replacement may need the tail of a wider release to finish. Join
    // just those holders; only the recorder itself can drain the release.
    bool JoinDevice(Range range) {
        if (!Pending()) return true;
        std::unique_lock lk{guard};
        cv.wait(lk, [&] {
            return stopped || (!HeldLocked(range) && std::ranges::none_of(retire, [&](const Release& r) {
                return range.Overlaps(r.device) && HeldLocked(r.device);
            }));
        });
        return !stopped;
    }

    // No cache, mapping, directory or guest stripe lock while waiting.
    bool Join(Range range) {
        if (!Pending()) return true;
        std::unique_lock lk{guard};
        cv.wait(lk, [&] { return stopped || !HeldLocked(range); });
        return !stopped;
    }

    bool Publish(const std::shared_ptr<Batch>& batch) {
        if (batch->recorded != batch->images.size() ||
            batch->landed + batch->skipped != batch->images.size()) {
            // No disposition proof: do not free the backing as if a pop happened.
            LegacyFallback(Admission::Dependency);
            return false;
        }
        if (batch->close) std::exchange(batch->close, {})();
        std::scoped_lock lk{guard};
        std::erase(active, batch);
        pending.store(!active.empty(), std::memory_order_release);
        cv.notify_all();
        return !stopped && !retire.empty();
    }

    bool Stopped() const {
        std::scoped_lock lk{guard};
        return stopped;
    }

    void Cancel() {
        std::scoped_lock lk{guard};
        stopped = true;
        cv.notify_all();
    }

    void Retire(Range device, Range cpu, std::function<void()> release, Range gpu = {}) {
        {
            std::scoped_lock lk{guard};
            if (stopped || HeldLocked(device)) {
                retire.push_back({device, cpu, gpu, std::move(release)});
                queued.store(true, std::memory_order_release);
                return;
            }
        }
        release();
    }

    // The service's queue marker follows the listeners, not necessarily their
    // deferred unmaps. Count *all* outstanding releases of this CPU allocation.
    void Acknowledge(Range cpu, std::shared_ptr<std::atomic<bool>> done, Range gpu = {}) {
        std::scoped_lock lk{guard};
        if (stopped || Releasing(cpu, gpu)) {
            acknowledgements.push_back({cpu, gpu, std::move(done)});
        } else {
            done->store(true, std::memory_order_release);
        }
    }

    void Drain() {
        if (!queued.load(std::memory_order_acquire)) return;
        std::unique_lock lk{guard};
        while (!stopped) {
            auto it = std::ranges::find_if(retire, [&](const Release& r) {
                return !HeldLocked(r.device);
            });
            if (it == retire.end()) break;
            auto release = std::move(it->action);
            executing = &*it;
            // Single scheduler owner. Keep the admission bar installed until
            // the actual unmap (including ordinary ticket revocation) returns.
            lk.unlock();
            release();
            executing = nullptr;
            lk.lock();
            retire.erase(it);
        }
        queued.store(!retire.empty(), std::memory_order_release);
        if (!stopped) {
            std::erase_if(acknowledgements, [&](const auto& ack) {
                if (Releasing(ack.cpu, ack.gpu)) return false;
                ack.done->store(true, std::memory_order_release);
                return true;
            });
        }
    }

private:
    struct Release {
        Range device, cpu, gpu;
        std::function<void()> action;
    };
    static inline thread_local const Release* executing{};
    bool HeldLocked(Range range) const {
        return std::ranges::any_of(active, [&](const auto& b) { return b->Overlaps(range); });
    }
    bool Releasing(Range cpu, Range gpu) const {
        return std::ranges::any_of(retire, [&](const Release& r) {
            return r.cpu.Overlaps(cpu) || r.gpu.Overlaps(gpu);
        });
    }
    std::atomic<bool> pending{}, queued{};
    mutable std::mutex guard;
    std::condition_variable cv;
    bool stopped{};
    std::vector<std::shared_ptr<Batch>> active;
    std::vector<Release> retire;
    struct Acknowledgement {
        Range cpu, gpu;
        std::shared_ptr<std::atomic<bool>> done;
    };
    std::vector<Acknowledgement> acknowledgements;
};

} // namespace VideoCommon::Preserve
