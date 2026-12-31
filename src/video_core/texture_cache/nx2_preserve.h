// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <atomic>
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
    bool operator==(const Range&) const = default;
};

struct Change {
    enum class Kind { Pages, Unmap, Tiles, Device, Release } kind;
    size_t space;
    std::span<const Range> ranges;
    std::span<const std::pair<DAddr, size_t>> aliases{};
    bool destroy{};
};

// Cancel is permanent. Keep later releases and acknowledgements alive until
// teardown without ever running them. Never invoke a release under guard.
class Backings {
public:
    [[gnu::noinline]] Backings() noexcept {}
    [[gnu::noinline]] ~Backings() noexcept {}

    bool Stopped() const {
        std::scoped_lock lk{guard};
        return stopped;
    }

    void Cancel() {
        std::scoped_lock lk{guard};
        stopped = true;
    }

    void Retire(Range device, Range cpu, std::function<void()> release, Range gpu = {}) {
        {
            std::scoped_lock lk{guard};
            if (stopped) {
                retire.push_back({device, cpu, gpu, std::move(release)});
                return;
            }
        }
        release();
    }

    void Acknowledge(Range cpu, std::shared_ptr<std::atomic<bool>> done, Range gpu = {}) {
        std::scoped_lock lk{guard};
        if (stopped) {
            acknowledgements.push_back({cpu, gpu, std::move(done)});
        } else {
            done->store(true, std::memory_order_release);
        }
    }

private:
    struct Release {
        Range device, cpu, gpu;
        std::function<void()> action;
    };
    mutable std::mutex guard;
    bool stopped{};
    std::vector<Release> retire;
    struct Acknowledgement {
        Range cpu, gpu;
        std::shared_ptr<std::atomic<bool>> done;
    };
    std::vector<Acknowledgement> acknowledgements;
};

} // namespace VideoCommon::Preserve
