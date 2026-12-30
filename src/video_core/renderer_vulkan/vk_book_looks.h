// SPDX-FileCopyrightText: Copyright 2026 MacGlantine Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once


#include <array>
#include <deque>
#include <future>
#include <optional>
#include <span>
#include <vector>

#include "video_core/nx2_coh_book_feed.h"
#include "video_core/renderer_vulkan/vk_move.h"
#include "video_core/renderer_vulkan/vk_staging_buffer_pool.h"
#include "video_core/texture_cache/image_info.h"
#include "video_core/texture_cache/nx2_move_check.h"

namespace Vulkan {

class Buffer;
class Scheduler;

/// Brings pieces of images and buffer copies into a buffer of its own, by the mover (vk_move.h), and gives them to the book's
/// comparison once the chip has passed them. Nothing the game sees is written, nothing waits and nothing is submitted.
class BookLooks {
public:
    using Look = VideoCommon::CohBook::Feed::Look;

    explicit BookLooks(Scheduler& scheduler, StagingBufferPool& staging_pool, Mover& mover);
    ~BookLooks();

    /// Once a picture: reads what the chip has passed. Whether there is room for more.
    [[nodiscard]] bool Frame();
    /// `images`: of each side that is one; null: it is gone.
    void Take(std::span<const Look> looks, std::span<const std::array<Image*, 2>> images);

private:
    static constexpr size_t MostWaiting = 32;
    struct Item {
        Look look;
        std::array<u64, 2> at; ///< In the buffer
        bool gaps;
        bool other_order; ///< Their GOBs have different orders
        bool packed;      ///< One of them is B10G11R11
        std::array<u64, 2> moved; ///< Bytes that really came from each view
    };
    struct Batch {
        u64 tick;
        StagingBufferRef buffer;
        std::vector<Item> items;
    };
    Scheduler& scheduler;
    StagingBufferPool& staging_pool;
    Mover& mover;
    std::deque<Batch> waiting;
};

/// The looks of the check that the chip has not passed yet. They are judged by the processor's own layout code
/// (texture_cache/nx2_move_check.h) from plain copies of whole views: nothing of MOVE's planner or shader is asked.
class BookOpLooks {
public:
    explicit BookOpLooks(Scheduler& scheduler, StagingBufferPool& staging_pool, const Settings::ResolutionScalingInfo& resolution);
    ~BookOpLooks();

    struct View {
        VideoCommon::Move::Dumped dumped{}; ///< `info` is set when it is judged: it points into this
        std::optional<VideoCommon::ImageInfo> info;
        StagingBufferRef ref{};
        u64 size{};
        VkBuffer buffer{}; ///< Of a buffer copy, from `begin` on
        u64 begin{};
        VkImage image{};
        u64 part{}; ///< Of an image: the bytes of the layers it was asked for, 0 all
    };
    struct Look {
        u64 tick{};
        u32 planted{};
        std::vector<View> views; ///< The target before the operation is the first
        StagingBufferRef after{}, third{}; ///< `third`: of a view nothing was moved into, one more picture
        std::vector<VideoCommon::Move::Run> runs;
        std::vector<u64> places; ///< ... where each lies in the backing
        u64 target{}; ///< Its handle
    };
    /// Copies a view into a buffer of its own. False: it is too large, or there is no room without a wait.
    /// Of an image `begin` and `size` name whole layers, in its guest bytes; size 0: all of it. The picture is one of an image with these layers.
    /// `again`: 0 a view, 1 the target after the operation, 2 its third picture.
    [[nodiscard]] bool Copy(Look& look, Image* image, Buffer* buffer, u64 begin, u64 size, int again);
    /// Whether a look at a move would still find room behind one that nobody needs.
    [[nodiscard]] bool Idle() const noexcept {
        return waiting.size() < 2;
    }
    void Send(Look&& look);
    void Free(Look& look);
    /// Once a picture and before each look: gives what the chip has passed to a thread of its own, one after the other, and takes its answer.
    void Frame();

    std::optional<Look> now; ///< Of the operation under way

private:
    static constexpr size_t MostWaiting = 32;
    static constexpr u64 MostBytes = 32ULL << 20; ///< Of one view
    Scheduler& scheduler;
    StagingBufferPool& staging_pool;
    const Settings::ResolutionScalingInfo& resolution;
    std::deque<Look> waiting;
    std::optional<Look> judged;
    std::future<std::pair<VideoCommon::Move::Verdict, u64>> answer; ///< ... and bytes in which the third picture differs from the second
};

} // namespace Vulkan

