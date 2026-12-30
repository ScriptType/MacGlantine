// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <span>

#include <boost/container/small_vector.hpp>

#include "common/container/unordered_map.h"
#include "video_core/texture_cache/render_targets.h"
#include "video_core/texture_cache/types.h"

namespace VideoCommon {

/// The framebuffers each image view is in, and each framebuffer's key. Deleting an image removes
/// its framebuffers: with this index it takes the ones that use its views instead of scanning
/// every framebuffer the cache holds (one more for every render target that appears at a new
/// address). Index of the cache's framebuffer map (RenderTargets to FramebufferId); the cache
/// keeps the two in step.
class FramebufferIndex {
public:
    using Ids = boost::container::small_vector<FramebufferId, 16>;

    /// Indexes a framebuffer created for key. Adding an id again replaces its earlier key.
    void Add(FramebufferId id, const RenderTargets& key) {
        Remove(id);
        keys.emplace(id, key);
        for (const ImageViewId view : key.color_buffer_ids) {
            IndexView(view, id);
        }
        IndexView(key.depth_buffer_id, id);
    }

    /// Drops a framebuffer from the index. Nothing happens for an id that is not in it.
    void Remove(FramebufferId id) {
        const auto key_it = keys.find(id);
        if (key_it == keys.end()) {
            return;
        }
        const RenderTargets& key = key_it->second;
        for (const ImageViewId view : key.color_buffer_ids) {
            UnindexView(view, id);
        }
        UnindexView(key.depth_buffer_id, id);
        keys.erase(key_it);
    }

    /// True when the index cannot answer Using(views): a null id in views matches every unused
    /// slot of a key (RenderTargets::Contains), which only the cache's full scan finds.
    [[nodiscard]] static bool NeedsScan(std::span<const ImageViewId> views) {
        return std::ranges::any_of(views, [](ImageViewId view) { return !view; });
    }

    /// The framebuffers that use any of the views, each once, in no particular order. Meaningful
    /// when NeedsScan(views) is false.
    [[nodiscard]] Ids Using(std::span<const ImageViewId> views) const {
        Ids result;
        for (const ImageViewId view : views) {
            const auto it = by_view.find(view);
            if (it == by_view.end()) {
                continue;
            }
            for (const FramebufferId id : it->second) {
                if (std::ranges::find(result, id) == result.end()) {
                    result.push_back(id);
                }
            }
        }
        return result;
    }

    /// The key a framebuffer was added with, or null when it is not in the index.
    [[nodiscard]] const RenderTargets* Key(FramebufferId id) const {
        const auto it = keys.find(id);
        return it != keys.end() ? &it->second : nullptr;
    }

    [[nodiscard]] size_t Size() const noexcept {
        return keys.size();
    }

private:
    void IndexView(ImageViewId view, FramebufferId id) {
        if (!view) {
            return;
        }
        auto& ids = by_view[view];
        if (std::ranges::find(ids, id) == ids.end()) {
            ids.push_back(id);
        }
    }

    void UnindexView(ImageViewId view, FramebufferId id) {
        if (!view) {
            return;
        }
        const auto it = by_view.find(view);
        if (it == by_view.end()) {
            return;
        }
        auto& ids = it->second;
        ids.erase(std::remove(ids.begin(), ids.end(), id), ids.end());
        if (ids.empty()) {
            by_view.erase(it);
        }
    }

    ::Common::unordered_map<ImageViewId, boost::container::small_vector<FramebufferId, 4>>
        by_view;
    ::Common::unordered_map<FramebufferId, RenderTargets> keys;
};

} // namespace VideoCommon
