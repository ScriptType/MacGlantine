// SPDX-FileCopyrightText: Copyright 2026 MacGlantine Project
// SPDX-License-Identifier: GPL-3.0-or-later

// Included by texture_cache.h, diagnosis builds only: tells the book where an image has texels, finds the images of the book's looks (nx2_coh_book_feed.h) and hands them to
// renderer_vulkan/vk_book_looks.h. It reads the cache and changes nothing in it.

template <class P>
template <class L>
void TextureCache<P>::TakeLooks(std::span<const L> looks) {
    if constexpr (requires { runtime.book_looks; }) {
        std::vector<std::array<Image*, 2>> images;
        for (const L& look : looks) {
            std::array<Image*, 2> found{};
            for (size_t side = 0; side < found.size(); ++side) {
                const auto& wanted = look.sides[side];
                if (wanted.handle == 0 || wanted.buffer) continue;
                ForEachImageInRegion(wanted.device, look.size, [&](ImageId, Image& image) {
                    if (reinterpret_cast<u64>(image.Handle()) == wanted.handle || reinterpret_cast<u64>(image.OtherHandle()) == wanted.handle) found[side] = &image;
                });
            }
            images.push_back(found);
        }
        runtime.book_looks->Take(looks, images);
    }
}

template <class P>
void TextureCache<P>::LookForBook() {
#ifndef NX2_COH_DIAG
    CohBook::Feed::Frame(); // (the diagnosis form tells it at the head of TickFrame)
#endif
    if constexpr (requires { runtime.book_looks; }) {
        if (runtime.book_op_looks) runtime.book_op_looks->Frame();
        if (runtime.book_saves) runtime.book_saves->Frame();
        CohBook::Feed::GateSweep([this](u64 device, u64 size, s32 delta) { BookCount(device, size, delta); });
        if (!runtime.book_looks || !runtime.book_looks->Frame()) {
            return;
        }
        const auto looks = CohBook::Feed::WantLooks(4);
        if (!looks.empty()) TakeLooks(std::span{looks});
    }
}

template <class P>
void TextureCache<P>::LookAtCopy(const Image& to, const Image& from) {
    if constexpr (requires { runtime.book_looks; }) {
        if (!runtime.book_looks) {
            return;
        }
        const auto looks = CohBook::Feed::WantPair(reinterpret_cast<u64>(from.Handle()), reinterpret_cast<u64>(to.Handle()));
        if (!looks.empty()) TakeLooks(std::span{looks});
    }
}

template <class P>
void TextureCache<P>::CohImageShows(const Image& image) noexcept try {
    const u64 handle = reinterpret_cast<u64>(image.Handle());
    if (!CohBook::Feed::WantsShows(handle)) {
        return;
    }
    const ImageInfo& info = image.info;
    if (info.type == ImageType::Buffer) return;
    if (static_cast<s64>(info.resources.levels) * info.resources.layers > 8192) {
        return CohBook::Feed::ImageShows(handle, {}, false); // cap: invalid, never silently accepted
    }
    // (levels the host does not keep are none it can show)
    const s32 first = True(image.flags & ImageFlagBits::TrimmedLevels) && False(image.flags & ImageFlagBits::AcceleratedUpload) ? static_cast<s32>(image.host_level_offset) : 0;
    bool slice = false;
    std::vector<CohBook::Feed::Bare> bare;
    std::vector<CohBook::Feed::Texels> gobs = ShownGobs(info, image.guest_size_bytes, first, slice, &bare);
    CohBook::Feed::ImageShows(handle, std::move(gobs), slice, std::move(bare), info.type == ImageType::Linear ? -1 : static_cast<s32>(info.block.height));
} catch (...) {
    CohBook::Feed::ImageShows(reinterpret_cast<u64>(image.Handle()), {}, false);
}

/// Rule C, before storage buffers are bound. The descriptors are resolved; an
/// unresolved draw target or a second mapping was already refused by the caller.
template <class P>
bool TextureCache<P>::WindowImageOutput(std::span<const ImageViewInOut> views, bool draw, DAddr device, u64 size) {
    bool found = false;
    ForEachImageInRegion(device, size, [&](ImageId image, Image&) {
        const auto names = [&](ImageViewId id) {
            return id && id != NULL_IMAGE_VIEW_ID && !slot_image_views[id].IsBuffer() && slot_image_views[id].image_id == image;
        };
        // The same outputs as GatherForBook, including a pending write whose descriptor has gone.
        return found = (draw && (names(render_targets.depth_buffer_id) ||
                                std::ranges::any_of(render_targets.color_buffer_ids, names))) ||
                       std::ranges::any_of(storage_writes_pending, [&](const auto& w) { return w.id == image; }) ||
                       std::ranges::any_of(views, [&](const auto& v) { return v.written && !v.rejected && names(v.id); });
    });
    return found;
}

/// The images an operation uses: what its descriptors name, and its targets.
template <class P>
void TextureCache<P>::GatherForBook(std::span<const ImageViewInOut> views, bool draw, CohBook::Feed::OpGather& out, bool masked) {
    u32 order = 0; // (of the stores by binding, then of the attachments)
    // Rules 3.8d. What the chip can sample of it: the view's layers, and the levels between the sampler's limits. A gather reads the view's first level.
    const auto sampled = [&](const ImageViewInOut& in) {
        if constexpr (requires { slot_samplers[in.only_sampled].Levels(in.tic_min_lod_clamp, s32{}); }) {
            if (!in.only_sampled || in.only_sampled == NULL_SAMPLER_ID || !in.id || in.id == NULL_IMAGE_VIEW_ID) return false;
            const ImageViewBase& view = slot_image_views[in.id];
            if (view.IsBuffer() || !view.image_id || view.image_id == NULL_IMAGE_ID) return false;
            const Image& image = slot_images[view.image_id];
            // (a clean image has all of it, and a trimmed one counts its levels from another)
            if (image.book_view.Clean() || image.host_level_offset != 0 || view.range.extent.levels < 1) return false;
            const auto [first, last] = slot_samplers[in.only_sampled].Levels(in.tic_min_lod_clamp, view.range.extent.levels);
            CohBook::Feed::Reaches part = BookView(view);
            const s32 base = part.level;
            ++order;
            part.level = base + first;
            part.levels = last - first + 1;
            out.Add({.handle = reinterpret_cast<u64>(image.Handle()), .order = order, .part = part}, &image.book_view);
            if (first != 0) {
                part.level = base;
                part.levels = 1;
                out.Add({.handle = reinterpret_cast<u64>(image.Handle()), .order = order, .part = part}, &image.book_view);
            }
            return true;
        } else {
            return false;
        }
    };
    const auto add = [&](ImageViewId id, bool writes, bool guessed = false) {
        ++order;
        if (!id || id == NULL_IMAGE_VIEW_ID) return;
        const ImageViewBase& view = slot_image_views[id];
        if (view.IsBuffer() || !view.image_id || view.image_id == NULL_IMAGE_ID) return;
        const Image& image = slot_images[view.image_id];
        out.Add({.handle = reinterpret_cast<u64>(image.Handle()), .writes = writes, .order = order, .guessed = guessed, .part = writes ? BookView(view) : CohBook::Feed::Reaches{}}, &image.book_view);
    };
    for (const ImageViewInOut& view : views) {
        if (!view.rejected && !sampled(view)) add(view.id, view.written, view.table && !view.written); // (a table's element is merely bound: nobody knows that it is read)
    }
    // Check the actual emitters as well: a storage target can outlive its descriptor in the pending list.
    if (!out.list) {
        for (const auto& write : storage_writes_pending) {
            if (!write.id || write.id == NULL_IMAGE_ID) continue;
            const Image& image = slot_images[write.id];
            out.Add({.handle = reinterpret_cast<u64>(image.Handle()), .writes = true, .part = write.view}, &image.book_view);
        }
    }
    if (!draw) return;
    order = 1U << 20;
    for (u32 slot = 0; slot < NUM_RT; ++slot) {
        const ImageViewId id = render_targets.color_buffer_ids[slot];
        if (!masked || BookDrawsTarget(slot)) add(id, true);
        else if (id && id != NULL_IMAGE_VIEW_ID) CohBook::Feed::CountMasked(out.list != nullptr);
    }
    add(render_targets.depth_buffer_id, true);
}

template <class P>
typename P::Image* TextureCache<P>::BookImage(u64 handle, DAddr device, u64 size) {
    Image* found = nullptr;
    ForEachImageInRegion(device, size, [&](ImageId, Image& image) {
        if (reinterpret_cast<u64>(image.Handle()) == handle || reinterpret_cast<u64>(image.OtherHandle()) == handle) found = &image;
    });
    return found;
}

template <class P>
void TextureCache<P>::BookCount(DAddr device, u64 size, s32 delta) {
    device_memory.UpdatePagesCachedCount(device, size, delta); // (the census is not told: it would take the count for an image that asks the directory. GateWatch looks at these pages)
}

template <class P>
bool TextureCache<P>::BookAllClosed(std::span<const u64> pages) {
    constexpr size_t Hold = 256; ///< Pages in one hold of the gate's lock
    for (size_t first = 0; first < pages.size(); first += Hold) {
        std::scoped_lock lock{device_memory.HoldAliasGuard()};
        for (const u64 page : pages.subspan(first, (std::min)(Hold, pages.size() - first))) {
            if (!device_memory.GateClosedLocked(page << Core::DEVICE_PAGEBITS)) return false;
        }
    }
    return true;
}

template <class P>
void TextureCache<P>::BookGiveUp(DAddr page) {
    if (const u8* const host = device_memory.template GetPointer<u8>(page)) CohBook::Feed::SavesGiveUp(static_cast<u64>(host - Common::PageGate::g_backing) >> Core::DEVICE_PAGEBITS);
    CohBook::Feed::GateGiveUp(page >> Core::DEVICE_PAGEBITS, [this](u64 device, u64 size, s32 delta) { BookCount(device, size, delta); });
}

/// Before anything of the image goes: its bytes nobody else has are saved (G).
template <class P>
void TextureCache<P>::BookLeaves(Image& image, bool readable) {
    CohBook::Feed::Leaving(reinterpret_cast<u64>(image.Handle()), &image, readable, [this](u64 device, u64 size, s32 delta) { BookCount(device, size, delta); },
                           [this](u64 device, u64 size, Common::PageGate::Debt& debt) { device_memory.TakeDebt(device, size, debt); });
}

template <class P>
bool TextureCache<P>::BookNamesClears(s32 color, bool depth) const {
    const auto named = [this](ImageViewId id) {
        return !id || id == NULL_IMAGE_VIEW_ID || BookNamesClear(slot_images[slot_image_views[id].image_id]);
    };
    return (color < 0 || named(render_targets.color_buffer_ids[static_cast<size_t>(color)])) && (!depth || named(render_targets.depth_buffer_id));
}

template <class P>
bool TextureCache<P>::ClearReachesAll(u32 cleared, u32 width, u32 height) const {
    for (; cleared != 0; cleared &= cleared - 1) {
        const u32 slot = static_cast<u32>(std::countr_zero(cleared));
        const ImageViewId id = slot < NUM_RT ? render_targets.color_buffer_ids[slot] : render_targets.depth_buffer_id;
        if (!id || id == NULL_IMAGE_VIEW_ID) continue;
        const ImageViewBase& view = slot_image_views[id];
        const auto [samples_x, samples_y] = SamplesLog2(slot_images[view.image_id].info.num_samples); // (the area is in pixels)
        u32 w = view.size.width >> samples_x, h = view.size.height >> samples_y;
        if (render_targets.is_rescaled) w = Settings::values.resolution_info.ScaleUp(w), h = Settings::values.resolution_info.ScaleUp(h);
        if (width >= w && height >= h) continue;
        CohBook::Feed::ShortClear(view.gpu_addr, w, h, width, height);
        return false;
    }
    return true;
}

/// The bound targets a clear writes (bit NUM_RT: depth), and no other view of the operation's list: it reads nothing.
template <class P>
void TextureCache<P>::GatherClearForBook(u32 targets, CohBook::Feed::OpGather& out) {
    for (; targets != 0; targets &= targets - 1) {
        const u32 slot = static_cast<u32>(std::countr_zero(targets));
        const ImageViewId id = slot < NUM_RT ? render_targets.color_buffer_ids[slot] : render_targets.depth_buffer_id;
        if (!id || id == NULL_IMAGE_VIEW_ID) continue;
        const ImageViewBase& view = slot_image_views[id];
        if (view.IsBuffer() || !view.image_id || view.image_id == NULL_IMAGE_ID) continue;
        const Image& image = slot_images[view.image_id];
        out.Add({.handle = reinterpret_cast<u64>(image.Handle()), .writes = true, .part = BookView(view)}, &image.book_view);
    }
}

/// Which bytes the clear writes: told before the clear itself is.
template <class P>
void TextureCache<P>::BookClears(Image& image, const CohBook::Feed::Reaches& view) {
    const ImageInfo& info = image.info;
    std::vector<std::pair<u64, u64>> spans;
    const bool known = book_clear && view.levels == 1 && view.layers > 0 && BookNamesClear(image);
    if (known) {
        const auto [x, y, width, height] = *book_clear;
        const s32 w = static_cast<s32>((std::max)(info.size.width >> view.level, 1U)), h = static_cast<s32>((std::max)(info.size.height >> view.level, 1U));
        const ImageCopy piece{.src_subresource = {view.level, view.layer, view.layers}, .src_offset = {x, y, 0},
                              .extent = {static_cast<u32>((std::max)((std::min)(width, w - x), 0)), static_cast<u32>((std::max)((std::min)(height, h - y), 0)), 1}};
        if (piece.extent.width != 0 && piece.extent.height != 0) {
            for (const auto& [lo, hi] : CohCopySpans(info, 0, 0, image.guest_size_bytes, {&piece, 1}, false)) spans.emplace_back(lo, hi);
        }
    }
    CohBook::Feed::ClearSpans(reinterpret_cast<u64>(image.Handle()), known, spans);
}
