// SPDX-FileCopyrightText: Copyright 2026 MacGlantine Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once


#include <span>
#include <vector>

#include "video_core/nx2_coh_book_feed.h"
#include "video_core/renderer_vulkan/vk_compute_pass.h"
#include "video_core/renderer_vulkan/vk_move.h"
#include "video_core/renderer_vulkan/vk_staging_buffer_pool.h"

namespace Vulkan {

class Scheduler;

/// W4: the pictures from before of every output that lies over another one, and what is made of them behind the work. The bytes come out
/// of the views and go into the last one by MOVE, as guest bytes. Local to one operation.
class BookMerge {
public:
    using Piece = VideoCommon::CohBook::Feed::OpMerge;

    explicit BookMerge(const Device& device, Scheduler& scheduler, DescriptorPool& descriptor_pool, StagingBufferPool& staging_pool, Mover& mover);
    ~BookMerge();

    /// `views`: of every output of every piece, in that order. False: MOVE cannot bring all of them as bytes, or there is no room.
    [[nodiscard]] bool Keep(std::span<const Piece> pieces, std::span<const MoveView> views, std::span<const u32> elements);
    /// Behind the work. Only the outputs with `counts`; the last of them gets the bytes. False: they could not be put back.
    [[nodiscard]] bool Merge(std::span<const Piece> pieces, std::span<const MoveView> views);
    /// The operation was dropped, or is over.
    void Forget();

private:
    struct Push {
        u32 before, after, result, size, element;
    };
    class Pass final : public ComputePass {
    public:
        explicit Pass(const Device& device, Scheduler& scheduler, DescriptorPool& descriptor_pool);
        void Dispatch(vk::CommandBuffer cmdbuf, VkBuffer buffer, const Push& push);
    };
    struct Place {
        u64 before, after; ///< In the buffer, by output
        u32 element;
    };
    static constexpr u64 MostBytes = 128ULL << 20;
    [[nodiscard]] bool Bring(std::span<const Piece> pieces, std::span<const MoveView> views, bool after);

    Scheduler& scheduler;
    StagingBufferPool& staging_pool;
    Mover& mover;
    Pass pass;
    StagingBufferRef ref{};
    u64 size{};
    std::vector<Place> places;
    std::vector<u64> results; ///< By piece
};

} // namespace Vulkan

