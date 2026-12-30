// SPDX-FileCopyrightText: Copyright 2026 MacGlantine Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <cstdlib>
#include <functional>
#include <memory>
#include <new>
#include <utility>
#include <vector>

#include "common/common_types.h"
#include "video_core/nx2_gate_diag.h"
#include "video_core/nx2_inval_skip.h"

namespace VideoCommon {

/// The guest pages where a queued download of the texture cache can still land. While one can, the page keeps
/// InvalSkip::ImageBit, also without an image there (its image is gone or lies elsewhere now, or the bytes are a buffer's):
/// a store of the command stream over the page is told at once and cuts the download, instead of waiting in the batch
/// while the older bytes land on it.
/// Counted by page, so the end of a download asks about its own pages only, however many others are under way.
/// Under the texture cache's lock.
class DownloadPages {
public:
    using Ranges = std::vector<std::pair<DAddr, DAddr>>; ///< [begin, end)

    /// The pages of one download, from its queueing until it is gone, whichever way it goes.
    class Hold {
    public:
        Hold() = default;
        Hold(DownloadPages& owner_, Ranges ranges_) : owner{&owner_}, ranges{std::move(ranges_)} {
            for (const auto& [begin, end] : ranges) {
                owner->Open(begin, end - begin);
            }
        }
        Hold(Hold&& other) noexcept
            : owner{std::exchange(other.owner, nullptr)}, ranges{std::move(other.ranges)} {}
        Hold& operator=(Hold other) noexcept { // (the new pages are open before the old ones close)
            std::swap(owner, other.owner);
            std::swap(ranges, other.ranges);
            return *this;
        }
        ~Hold() {
            if (owner != nullptr) {
                for (const auto& [begin, end] : ranges) {
                    owner->Close(begin, end - begin);
                }
            }
        }

    private:
        DownloadPages* owner = nullptr;
        Ranges ranges;
    };

    /// `has_image_`: whether an image is registered on the page at a device address
    DownloadPages(InvalSkip::PageFlags& flags_, std::function<bool(DAddr)> has_image_)
        : flags{flags_}, has_image{std::move(has_image_)},
          open{static_cast<u32*>(std::calloc(InvalSkip::NUM_PAGES, sizeof(u32)))} {
        if (!open) {
            throw std::bad_alloc{};
        }
    }

    /// The last image leaves the page: whether a download keeps the bit there, and takes it away at its end.
    [[nodiscard]] bool Keep(DAddr page_addr) noexcept {
        u32& count = open[page_addr >> InvalSkip::PAGE_BITS];
        if (count == 0) [[likely]] {
            return false;
        }
        GateDiag::Add(GateDiag::Key::DownloadKeptPages, (count & Left) == 0 ? 1 : 0);
        count |= Left;
        return true;
    }

private:
    static constexpr u32 Left = u32{1} << 31; ///< Beside the count: no image had the page at some time meanwhile

    void Open(DAddr addr, u64 size) noexcept {
        InvalSkip::PageFlags::ForEachPage(addr, size, [this](u64 page) {
            const DAddr page_addr = page << InvalSkip::PAGE_BITS;
            if (++open[page] == 1 && !flags.AnyIn(page_addr, 1)) {
                flags.Mark(page_addr, 1);
                (void)Keep(page_addr);
            }
        });
    }
    void Close(DAddr addr, u64 size) noexcept {
        InvalSkip::PageFlags::ForEachPage(addr, size, [this](u64 page) {
            if (--open[page] == Left) [[unlikely]] {
                open[page] = 0;
                flags.Unmark(page << InvalSkip::PAGE_BITS, 1, has_image);
            }
        });
    }

    struct Free {
        void operator()(u32* pages) const noexcept {
            std::free(pages);
        }
    };

    InvalSkip::PageFlags& flags;
    std::function<bool(DAddr)> has_image;
    std::unique_ptr<u32[], Free> open; ///< By page: how many downloads. calloc'd: memory only where one was
};

} // namespace VideoCommon
