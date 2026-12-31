// SPDX-FileCopyrightText: Copyright 2026 MacGlantine Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once


#include <deque>
#include <future>
#include <optional>
#include <vector>

#include "video_core/nx2_coh_book_feed.h"
#include "video_core/renderer_vulkan/vk_move.h"
#include "video_core/renderer_vulkan/vk_staging_buffer_pool.h"
#include "video_core/texture_cache/image_info.h"

namespace Vulkan {

class Scheduler;

/// The bytes of views that left (nx2_coh_book_saves.inc says whose and what for): rows of an image, all levels, or a stretch of a
/// buffer copy. Recorded in one command, landed by a thread of its own once the chip has passed it. The recorder waits for neither, but for a read that needs them (Finish).
class BookSaves final : public VideoCommon::CohBook::Feed::OpSaver {
public:
    explicit BookSaves(Scheduler& scheduler, StagingBufferPool& staging_pool, const Mover& mover);
    ~BookSaves() override;

    bool MaySave(void* image, const char*& never, bool& for_good) override;
    std::string KindOf(void* image) override;
    bool SaveImage(void* image, u64 serial) override;
    bool SaveBuffer(u64 handle, u64 begin, u64 end, u64 serial) override;
    /// As the source of a move. `image`: null if it is gone, or if MOVE cannot read it (depth with stencil).
    [[nodiscard]] std::optional<MoveView> View(u64 serial) const;
    /// Once a picture, on the recorder.
    void Frame();
    /// The newest was recorded into the open command list: it cannot land before somebody hands that list over. Recorder.
    [[nodiscard]] bool LieOpen() const;
#ifdef NX2_COH_DIAG
    [[nodiscard]] std::string Waiting() const; ///< For a line: how many, and serial and tick of the oldest and the newest
#endif
    /// All that is recorded lands now, and the recorder waits: a read needs the bytes of a view that has left. Its thread needs no cache lock.
    void Finish();

private:
    struct Save {
        u64 serial{}, tick{}, size{}, guest_size{};
        std::optional<VideoCommon::ImageInfo> info; ///< None: of a buffer copy
        bool planes{};
        std::vector<u32> layers; ///< Only these were copied, one behind the other: the others have no memory. None: all
        StagingBufferRef ref{};
    };
    /// No limit of one save's own: an image of any size has to be written back. The pool's budget holds, and one that is larger goes alone.
    [[nodiscard]] bool Room(u64 size);
    /// The staging buffer of a save. False: the Mac has no memory for it, and there is no room for any save until Frame (each try waits for the chip).
    [[nodiscard]] bool TakeStaging(Save& save);
    /// What a save of the image is made of: rows of `one`, `picture` bytes for each of save.layers (none: one time, all). Null, or why never.
    const char* Prepare(Image& image, Save& save, VideoCommon::ImageInfo& one, u64& guest_size, u64& picture) const;
    static void Land(const Save& save);

    Scheduler& scheduler;
    StagingBufferPool& staging_pool;
    const Mover& mover;
    bool no_memory{}; ///< TakeStaging, in this picture
    u64 refusals{};
    std::deque<Save> waiting; ///< By tick. The first `ready` land now
    size_t ready{};
    std::future<void> landing;
};

} // namespace Vulkan

