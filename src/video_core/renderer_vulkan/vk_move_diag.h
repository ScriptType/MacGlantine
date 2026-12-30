// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once


#include <array>
#include <deque>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "video_core/renderer_vulkan/vk_move.h"
#include "video_core/renderer_vulkan/vk_staging_buffer_pool.h"
#include "video_core/texture_cache/nx2_move_check.h"

namespace Vulkan {

class Scheduler;
class TextureCacheRuntime;

/// EDEN_NX2_MOVE=test[:PICTURES] (diagnosis build): checks the mover (vk_move.h).
///   - at the start: small images of every format that takes part, buffers, saves, and planted faults;
///   - in the game, every PICTURES pictures (default 60): a real pair, carried into a copy of the
///     target of its own. Nothing the game sees is written, and nothing waits: the bytes are
///     compared once the GPU has passed them;
///   - for every pair of images that share memory: how far apart they start.
class MoveDiag {
public:
    /// Pictures between two checks; 0: off.
    static u32 Period() noexcept;

    explicit MoveDiag(TextureCacheRuntime& runtime);
    ~MoveDiag();

    void SelfTest(bool native);

    /// Every picture. True when a pair is due.
    bool Frame();
    /// How often a pair of this kind was checked: the caller takes the rarest it meets.
    [[nodiscard]] u32 Seen(const Image& from, const Image& to) const;
    void Check(Image& from, Image& to, std::span<const VideoCommon::Move::Run> runs);
    /// Two images share these bytes since one of them was made.
    void Pair(const Image& from, const Image& to, std::span<const VideoCommon::Move::Run> runs);
    void Report() const;

    /// Tight copies of all levels and layers, as nx2_move_check.h reads them.
    [[nodiscard]] static std::vector<VkBufferImageCopy> DumpCopies(
        const VideoCommon::Move::Dumped& view, VkImageAspectFlags aspect, u64 offset,
        const Settings::ResolutionScalingInfo& resolution);
    /// Between an image and a buffer, with its barriers. Ends the pass.
    static void Copies(Scheduler& scheduler, std::span<const VkBufferImageCopy> copies, VkImage image, VkBuffer buffer, bool to_buffer);

private:
    static constexpr std::array Faults{"none",          "one copy left out",    "a row too high",
                                       "four too left", "other order in a GOB", "16 bytes short"};
    /// Plants one in the commands, if they have a place for it. None leaves an image or a buffer.
    [[nodiscard]] static bool Spoil(MoveCommands& commands, u32 fault);

    /// What a check carries between: an image, or guest bytes or a save in a staging buffer.
    struct Part {
        MoveView view;
        VideoCommon::ImageInfo info;
        u64 guest_size;
    };
    struct Batch {
        u64 tick{};
        std::string name;
        std::vector<std::unique_ptr<Image>> own; ///< images made for the check
        std::vector<Part> parts;
        std::vector<VideoCommon::Move::Dumped> views;
        std::vector<VideoCommon::Move::Run> runs;
        std::vector<VideoCommon::Move::Result> results;
        std::vector<StagingBufferRef> before;
        std::vector<StagingBufferRef> after; ///< of the images that may be written
        u32 direct{}, buffered{}, dispatches{}; ///< the receipt's
        u32 fault{};
        bool game{};
    };
    static constexpr std::array Paths{"direct", "buffer", "compute"};
    /// Of batches that were judged and had no planted fault.
    struct Tally {
        u64 batches{};
        std::array<u64, Paths.size()> paths{}; ///< targets that came out right and had to change
        u64 wrong{};
        u64 accounts{};
        u64 carried{};
        u64 differed{};
        u64 direct{};
        u64 buffered{};
        u64 dispatches{};
        u64 coarse{};
        u64 scaled{};
        u64 most_pieces{};
        std::array<u64, Faults.size()> planted{};
        std::array<u64, Faults.size()> found{};
        std::array<u64, static_cast<size_t>(VideoCommon::Move::Refusal::Count)> refused{};
        std::map<std::string, u32> kinds;
    };
    /// Dumps all parts, moves, dumps the written ones again. Records only.
    Batch Record(std::vector<Part> parts, std::span<const VideoCommon::Move::Run> runs, u32 fault);
    /// What this tally cannot speak for; RIGHT needs that to be nothing.
    [[nodiscard]] std::string Missing(const Tally& sum) const;
    void Judge(Batch& batch);
    void Fill(Image& image, u64 seed);

    struct Distance {
        u64 pairs{};
        u64 bytes{};
        u64 pieces{};
        u64 compute{};
        u64 refused{};
        std::string example;
    };

    TextureCacheRuntime& runtime;
    Mover& mover;
    std::deque<Batch> waiting;
    std::array<Tally, 2> tally{}; ///< the start's, the game's
    std::map<std::string, Distance> distances;
    u64 pictures{};
    u64 checks{};
    u32 lines{};
};

} // namespace Vulkan

