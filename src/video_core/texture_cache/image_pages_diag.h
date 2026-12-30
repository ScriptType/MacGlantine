// SPDX-FileCopyrightText: Copyright 2026 MacGlantine Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <cstdlib>
#include <string_view>

#include "video_core/nx2_gate_diag.h"
#include "video_core/texture_cache/image_base.h"

/// DIAG builds only: counts of the images with ImagePages, and the exercise of their code on ordinary images.
/// EDEN_NX2_PLANT_PAGES=1: each image in one device range gets a list of up to eight runs, cut at page borders. What
/// it counts and finds is compared with first address plus size, which is right for these images.
/// =moved is the control: the second run is one page further on, and pages_differ must rise.
namespace VideoCommon::ImagePagesDiag {

#ifdef NX2_COH_DIAG
using GateDiag::Key;

inline const std::string_view plant = [] {
    const char* const value = std::getenv("EDEN_NX2_PLANT_PAGES");
    return std::string_view{value != nullptr ? value : ""};
}();

inline u64 Runs(const ImageBase& image) {
    u64 runs = 0;
    image.pages->ForRuns(0, ~u64{0}, [&runs](u64, DAddr, u64) { ++runs; });
    return runs;
}

inline void Verdict(const ImageBase& image, bool same, const char* what) {
    GateDiag::Add(Key::PagesCompared);
    if (same) [[likely]] {
        return;
    }
    GateDiag::Add(Key::PagesDiffer);
    static u32 lines = 0;
    if (lines++ < 64) {
        LOG_ERROR(HW_GPU, "gate pages_differ {} image {:#x} device {:#x}+{:#x} runs={}", what, image.gpu_addr,
                  image.cpu_addr, image.guest_size_bytes, Runs(image));
    }
}

inline void Plant(ImageBase& image) {
    constexpr u64 PageSize = u64{1} << ImagePages::PageBits;
    if (image.pages) {
        GateDiag::Add(Key::PagesImages);
        GateDiag::Max(Key::PagesRunsMax, Runs(image));
        bool twice = false;
        image.pages->ForAllSpans([&twice](const ImagePages::Span& span) { twice |= span.several; });
        GateDiag::Add(Key::PagesTwice, twice ? 1 : 0);
        return;
    }
    if ((plant != "1" && plant != "moved") || image.cpu_addr >= ~(u64{1} << 40)) {
        return;
    }
    const u64 pages = ((image.cpu_addr + image.guest_size_bytes - 1) >> ImagePages::PageBits) -
                      (image.cpu_addr >> ImagePages::PageBits) + 1;
    if (pages < 2) {
        return;
    }
    const u64 step = (std::max<u64>)(1, (pages + 7) / 8) * PageSize;
    std::vector<ImagePages::Run> runs;
    for (u64 at = image.cpu_addr; at < image.cpu_addr + image.guest_size_bytes;) {
        const u64 next = (std::min)((at & ~(PageSize - 1)) + step, image.cpu_addr + image.guest_size_bytes);
        runs.push_back({at - image.cpu_addr, at, next - at});
        at = next;
    }
    if (plant == "moved") {
        runs[1].device += PageSize;
    }
    auto list = std::const_pointer_cast<ImagePages>(ImagePages::Make(std::move(runs)));
    list->planted = true;
    image.pages = std::move(list);
    GateDiag::Add(Key::PagesPlanted);
}

/// The copy of a download is made after a new mapping. `now`: the image's marks; `known`: those the copy leaves out.
inline void NoteCopiedAnew(std::span<const std::pair<u64, u64>> now, std::span<const std::pair<u64, u64>> known) {
    GateDiag::Add(Key::PagesCopiedAnew);
    const auto unknown = [&](const auto& mark) { // a byte of it is in none of `known`
        for (u64 at = mark.first; at < mark.second;) {
            const auto range = std::ranges::find_if(known, [at](const auto& x) { return x.first <= at && at < x.second; });
            if (range == known.end()) {
                return true;
            }
            at = range->second;
        }
        return false;
    };
    GateDiag::Add(Key::PagesCopiedMarked, std::ranges::any_of(now, unknown) ? 1 : 0);
}

/// The pages one call counts, or gives back, against those of first address plus size.
class Compare {
public:
    explicit Compare(const ImageBase& image_)
        : Compare{image_, 0,
                  ((image_.cpu_addr + image_.guest_size_bytes - 1) >> ImagePages::PageBits) -
                      (image_.cpu_addr >> ImagePages::PageBits) + 1} {}
    /// The image's own pages [first, end)
    Compare(const ImageBase& image_, u64 first_, u64 end_)
        : image{image_}, on{image_.pages && image_.pages->planted},
          first{(image_.cpu_addr >> ImagePages::PageBits) + first_},
          end{(image_.cpu_addr >> ImagePages::PageBits) + end_} {}
    Compare(const Compare&) = delete;
    Compare& operator=(const Compare&) = delete;
    ~Compare() {
        if (!on) {
            return;
        }
        std::ranges::sort(counted);
        u64 at = first;
        bool same = true;
        for (const auto& [low, high] : counted) { // each page once, none left out
            same &= low == at;
            at = high;
        }
        Verdict(image, same && at == end, "count");
    }
    void Add(DAddr cpu_addr, u64 size) {
        if (on) {
            counted.emplace_back(cpu_addr >> ImagePages::PageBits,
                                 ((cpu_addr + size - 1) >> ImagePages::PageBits) + 1);
        }
    }

private:
    const ImageBase& image;
    bool on;
    u64 first, end;
    std::vector<std::pair<u64, u64>> counted;
};

/// The image offsets a store or unmap of a region reaches.
class CompareFind {
public:
    /// The device bytes [low, high)
    CompareFind(const ImageBase& image_, DAddr low, DAddr high)
        : image{image_}, first{(std::max)(low, image_.cpu_addr) - image_.cpu_addr},
          end{(std::min<u64>)(high, image_.cpu_addr + image_.guest_size_bytes) - image_.cpu_addr} {}
    CompareFind(const CompareFind&) = delete;
    CompareFind& operator=(const CompareFind&) = delete;
    ~CompareFind() {
        if (image.pages->planted) {
            Verdict(image, same && at == end, "find");
        }
    }
    void Add(u64 low, u64 high) { // (planted: by address is by offset)
        const ImagePages::Run& run = image.pages->Front();
        GateDiag::Add(Key::PagesFoundBehind, !image.pages->planted && low >= run.offset + run.size ? 1 : 0);
        same &= low == at;
        at = high;
    }

private:
    const ImageBase& image;
    u64 first, end;
    u64 at = first;
    bool same = true;
};

inline void NoteWritten(const ImageBase& image) {
    GateDiag::Add(Key::PagesWritten, image.pages && !image.pages->planted ? 1 : 0);
}
inline void NoteReplaced() {
    GateDiag::Add(Key::PagesReplaced);
}
/// The older images a new one meets by its real memory, against those of its first address plus its size.
void NoteJoins(const auto& images, const std::vector<ImageId>& now, const std::vector<ImageId>& before, DAddr cpu_addr,
               u64 size, size_t pieces) {
    GateDiag::Add(Key::JoinsScattered);
    const auto differ = [&](const std::vector<ImageId>& ids, const std::vector<ImageId>& others, Key key, const char* why) {
        for (const ImageId id : ids) {
            if (std::ranges::find(others, id) != others.end()) {
                continue;
            }
            GateDiag::Add(key);
            static u32 lines = 0;
            if (const ImageBase& image = images[id]; lines++ < 64) {
                LOG_INFO(HW_GPU, "gate join {} new {:#x}+{:#x} pieces {} older {:#x} device {:#x}+{:#x} flags {:#x}", why,
                         cpu_addr, size, pieces, image.gpu_addr, image.cpu_addr, image.guest_size_bytes,
                         static_cast<u32>(image.flags));
            }
        }
    };
    differ(now, before, Key::JoinsBehind, "behind");
    differ(before, now, Key::JoinsForeign, "foreign");
}
#else
inline void Plant(ImageBase&) {}
struct Compare {
    explicit Compare(const ImageBase&) {}
    Compare(const ImageBase&, u64, u64) {}
    void Add(DAddr, u64) {}
};
struct CompareFind {
    CompareFind(const ImageBase&, DAddr, u64) {}
    void Add(u64, u64) {}
};
inline void NoteWritten(const ImageBase&) {}
inline void NoteReplaced() {}
void NoteJoins(auto&&...) {}
inline void NoteCopiedAnew(std::span<const std::pair<u64, u64>>, std::span<const std::pair<u64, u64>>) {}
#endif

} // namespace VideoCommon::ImagePagesDiag
