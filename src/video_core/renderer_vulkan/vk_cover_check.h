// SPDX-FileCopyrightText: Copyright 2026 MacGlantine Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once


#include <functional>
#include <map>
#include <span>
#include <string_view>
#include <vector>

#include "video_core/nx2_coh_book_feed.h"
#include "video_core/nx2_cover_check.h"
#include "video_core/renderer_vulkan/vk_staging_buffer_pool.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"

namespace Vulkan {

class Image;
class TextureCacheRuntime;

/// EDEN_NX2_BOOK=paper+cover=N (diagnosis form): asks the chip whether an operation that is proved to cover its target does.
/// Right before it the target is kept and filled with a marker, right after it nothing of the marker may be left. A sample
/// waits for the chip. Where it finds a hole, the old bytes come back; a hole too small to tell from chance (narrow formats,
/// VideoCommon::CoverCheck::Look) counts as clean and its marker stays in the image. No guest memory is touched and nothing is emitted.
class CoverCheck {
public:
    using Coverage = VideoCommon::CohBook::Feed::Coverage;
    struct Output {
        Image* image;
        u32 slot, format;
    };

    explicit CoverCheck(TextureCacheRuntime& runtime_) : runtime{runtime_} {}
    ~CoverCheck();

    [[nodiscard]] bool On();
    /// Whether the program's next operation is wanted: only then its proof has to be there before it.
    [[nodiscard]] bool Due(u64 program);
    /// Before the operation, under both cache locks. True: at least one target will be sampled.
    bool Choose(u64 program, const Coverage& coverage, std::span<const Output> outputs);
    /// Keeps and marks the chosen targets. Ends the pass.
    void Plant();
    /// Of a planted control: the draw's scissor one short or one channel masked, or the dispatch's grid one short.
    /// `pipeline_without`: the draw's pipeline with these channels (a mask by slot) not written, or none; then the scissor is short.
    using LeaveOut = std::function<vk::Pipeline(const std::array<u8, 8>&)>;
    void Shorten(const LeaveOut& pipeline_without);
    [[nodiscard]] std::array<u32, 3> Grid(std::array<u32, 3> grid);
    /// The operation is accepted: its proof as the book gets it.
    void Committed(u64 program, const Coverage& coverage, std::span<const Output> outputs);
    /// The operation is recorded, and all that belongs to it. Ends the pass and waits.
    void After();

private:
    struct Sample {
        Image* image;
        u32 slot;
        bool proved; ///< Also at the commit
        VideoCommon::CoverCheck::Kind kind;
        VideoCommon::CoverCheck::Marker marker;
        std::array<u32, 3> size;
        StagingBufferRef before{}, arrived{}, after{};
        std::vector<u8> bytes{}; ///< The marker's
    };
    void Copy(const Sample& sample, const StagingBufferRef& buffer, u64 offset, bool to_buffer);
    void Upload(const Sample& sample, std::span<const u8> bytes);
    bool Judge(const Sample& sample);
    void Report() const;

    TextureCacheRuntime& runtime;
    VideoCommon::CoverCheck::Option option;
    bool asked{};
    VideoCommon::CoverCheck::Programs programs;
    std::array<VideoCommon::CoverCheck::Tally, static_cast<size_t>(VideoCommon::CoverCheck::Kind::Count)> tally{};
    std::map<std::string_view, u64> skipped;
    std::vector<Sample> samples; ///< Of the operation under way
    Coverage state{};
    u64 program_now{};
    VideoCommon::CoverCheck::Programs::Turn turn{};
    bool shortened{};
    vk::Pipeline variant; ///< Of the control under way
    u64 picture{}, reported{};
    u32 in_picture{}, lines{};
};

} // namespace Vulkan

