// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// Included by texture_cache.h, diagnosis builds only: finds real pairs for EDEN_NX2_MOVE=test
// (renderer_vulkan/vk_move_diag.h). It reads the cache and changes nothing in it.

template <class P>
std::vector<Move::Run> TextureCache<P>::MoveDiagRuns(const Image& from, const Image& to) const {
    // The memory both use, as offsets in each: by device address, so scattered images too
    using Memory = std::vector<ImagePages::Run>;
    const auto memory = [](const Image& image) {
        Memory runs;
        if (image.pages) {
            image.pages->ForRuns(0, image.guest_size_bytes, [&runs](u64 offset, DAddr device, u64 size) {
                runs.push_back({offset, device, size});
            });
            std::ranges::sort(runs, {}, &ImagePages::Run::device);
        } else {
            runs.push_back({0, image.cpu_addr, image.guest_size_bytes});
        }
        return runs;
    };
    const Memory a = memory(from);
    const Memory b = memory(to);
    std::vector<Move::Run> runs;
    for (size_t i = 0, k = 0; i < a.size() && k < b.size();) {
        const u64 begin = (std::max)(a[i].device, b[k].device);
        const u64 end = (std::min)(a[i].device + a[i].size, b[k].device + b[k].size);
        if (begin < end) {
            const Move::Run run{0, 1, a[i].offset + (begin - a[i].device),
                                b[k].offset + (begin - b[k].device), end - begin};
            if (!runs.empty() && runs.back().from + runs.back().size == run.from &&
                runs.back().to + runs.back().size == run.to) {
                runs.back().size += run.size;
            } else {
                runs.push_back(run);
            }
        }
        a[i].device + a[i].size < b[k].device + b[k].size ? ++i : ++k;
    }
    return runs;
}

template <class P>
void TextureCache<P>::MoveDiagBorn(ImageId image_id) {
    if constexpr (requires { runtime.move_diag; }) {
        if (!runtime.move_diag) {
            return;
        }
        const Image& image = slot_images[image_id];
        ForEachMemory(image, image.pages.get(), [&](DAddr device, u64 size) {
            ForEachImageInRegion(device, size, [&](ImageId other_id, Image& other) {
                if (other_id != image_id) {
                    runtime.move_diag->Pair(other, image, MoveDiagRuns(other, image));
                }
            });
        });
    }
}

template <class P>
void TextureCache<P>::MoveDiagFrame() {
    if constexpr (requires { runtime.move_diag; }) {
        if (!runtime.move_diag || !runtime.move_diag->Frame()) {
            return;
        }
        // Of the images the chip wrote, 64 further on each time: the pair whose kind was checked least
        constexpr u32 LookAt = 64;
        ImageId from{};
        ImageId to{};
        u32 least = (std::numeric_limits<u32>::max)();
        u32 index = 0;
        for (auto it = slot_images.begin(); it != slot_images.end(); ++it, ++index) {
            const auto [id, image] = *it;
            if (index < move_diag_next || index >= move_diag_next + LookAt ||
                False(image->flags & ImageFlagBits::GpuModified) ||
                False(image->flags & ImageFlagBits::Registered)) {
                continue;
            }
            ForEachImageInRegion(image->cpu_addr, image->guest_size_bytes, [&](ImageId other_id, Image& other) {
                if (other_id == id) {
                    return;
                }
                if (const u32 seen = runtime.move_diag->Seen(*image, other); seen < least) {
                    least = seen;
                    from = id;
                    to = other_id;
                }
            });
        }
        move_diag_next = move_diag_next + LookAt < index ? move_diag_next + LookAt : 0;
        if (from) {
            Image& source = slot_images[from];
            Image& target = slot_images[to];
            if (const auto runs = MoveDiagRuns(source, target); !runs.empty()) {
                runtime.move_diag->Check(source, target, runs);
            }
        }
    }
}
