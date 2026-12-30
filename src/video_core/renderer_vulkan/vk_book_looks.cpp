// SPDX-FileCopyrightText: Copyright 2026 MacGlantine Project
// SPDX-License-Identifier: GPL-3.0-or-later


#include "video_core/renderer_vulkan/vk_book_looks.h"

#include <algorithm>
#include <chrono>
#include <string>
#include <utility>

#include "video_core/renderer_vulkan/vk_buffer_cache.h"
#include "video_core/renderer_vulkan/vk_move_diag.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"
#include "video_core/renderer_vulkan/vk_texture_cache.h"

namespace Vulkan {
namespace Feed = VideoCommon::CohBook::Feed;
namespace Move = VideoCommon::Move;

BookLooks::BookLooks(Scheduler& scheduler_, StagingBufferPool& staging_pool_, Mover& mover_)
    : scheduler{scheduler_}, staging_pool{staging_pool_}, mover{mover_} {}

BookLooks::~BookLooks() {
    for (Batch& batch : waiting) staging_pool.FreeDeferred(batch.buffer);
}

bool BookLooks::Frame() {
    while (!waiting.empty() && scheduler.IsFree(waiting.front().tick)) {
        Batch& batch = waiting.front();
        const std::span<const u8> bytes = batch.buffer.mapped_span;
        for (const Item& item : batch.items) {
            Feed::EndLook(item.look, bytes.subspan(item.at[0], item.look.size), bytes.subspan(item.at[1], item.look.size), item.gaps, item.other_order, item.look.sides[1].handle ? (std::min)(item.moved[0], item.moved[1]) : item.moved[0], item.packed);
        }
        staging_pool.FreeDeferred(batch.buffer);
        waiting.pop_front();
    }
    return waiting.size() < MostWaiting;
}

void BookLooks::Take(std::span<const Look> looks, std::span<const std::array<Image*, 2>> images) {
    constexpr u64 Step = Feed::LookBytes;
    // (asked before the pool is: over its budget it would wait for the chip, and a cache's lock is held here)
    if (waiting.size() >= MostWaiting || looks.empty() || !staging_pool.HasRoom(looks.size() * 2 * Step)) {
        for (const Look& look : looks) Feed::RefusedLook(look, "room");
        return;
    }
    Batch batch{.tick = 0, .buffer = staging_pool.Request(looks.size() * 2 * Step, MemoryUsage::Download, true), .items = {}};
    std::vector<MoveView> views{{.buffer = batch.buffer.buffer, .offset = batch.buffer.offset, .size = looks.size() * 2 * Step}};
    std::vector<Move::Run> runs;
    std::vector<std::pair<size_t, u32>> of; ///< of each run: item and side
    // A view may come into a batch once, whatever is taken from it.
    const auto view = [&](const MoveView& wanted) {
        const auto it = std::ranges::find_if(views, [&](const MoveView& v) { return wanted.image ? v.image == wanted.image : !v.image && v.buffer == wanted.buffer; });
        if (it != views.end()) {
            it->size = (std::max)(it->size, wanted.size);
            return static_cast<u32>(it - views.begin());
        }
        views.push_back(wanted);
        return static_cast<u32>(views.size() - 1);
    };
    for (size_t i = 0; i < looks.size(); ++i) {
        const Look& look = looks[i];
        Item item{look, {2 * i * Step, (2 * i + 1) * Step}, false, false, false, {}};
        const std::span<u8> mapped = batch.buffer.mapped_span;
        const bool gone = images[i][0] == nullptr || (look.sides[1].handle != 0 && !look.sides[1].buffer && images[i][1] == nullptr);
        if (gone) {
            Feed::RefusedLook(look, "gone");
            continue;
        }
        // Where a view has no texel, the buffer keeps memory's bytes: they stand on both sides.
        if (!Feed::BeginLook(look, mapped.subspan(item.at[0], look.size))) continue;
        std::ranges::copy(mapped.subspan(item.at[0], look.size), mapped.begin() + item.at[1]);
        for (u32 side = 0; side < 2; ++side) {
            const Look::Side& s = look.sides[side];
            if (s.handle == 0) continue;
            const MoveView from = s.buffer ? MoveView{.buffer = reinterpret_cast<VkBuffer>(s.handle), .size = s.offset + look.size} : MoveView{.image = images[i][side]};
            runs.push_back({view(from), 0, s.offset, item.at[side], look.size});
            of.emplace_back(batch.items.size(), side);
        }
        if (images[i][0] && images[i][1]) item.other_order = mover.ShapeOf({.image = images[i][0]}).native != mover.ShapeOf({.image = images[i][1]}).native;
        for (const Image* const image : images[i]) item.packed |= image && image->info.format == VideoCore::Surface::PixelFormat::B10G11R11_FLOAT;
        batch.items.push_back(item);
    }
    if (runs.empty()) return staging_pool.FreeDeferred(batch.buffer);
    const Mover::Receipt receipt = mover.Go(views, runs, false); // (no pass ends for a look)
    std::vector<const char*> refused(batch.items.size(), nullptr);
    for (size_t r = 0; r < runs.size(); ++r) {
        const Move::Result& result = receipt.runs[r];
        Item& item = batch.items[of[r].first];
        // (a scaled image gives the guest's bytes back only as far as it was filled with them: not the book's fault if not)
        const char* const why = result.refused != 0 ? Move::Name(result.why) : result.coarse || mover.ShapeOf(views[runs[r].source]).scaled ? "scaled" : nullptr;
        if (why != nullptr && refused[of[r].first] == nullptr) refused[of[r].first] = why;
        item.gaps |= result.not_held != 0;
        item.moved[of[r].second] += result.moved;
    }
    std::vector<Item> kept;
    for (size_t i = 0; i < batch.items.size(); ++i) {
        if (refused[i] != nullptr) Feed::RefusedLook(batch.items[i].look, refused[i]);
        else kept.push_back(batch.items[i]);
    }
    batch.items = std::move(kept);
    batch.tick = receipt.tick;
    if (batch.items.empty() || batch.tick == 0) {
        for (const Item& item : batch.items) Feed::RefusedLook(item.look, "nothing recorded");
        return staging_pool.FreeDeferred(batch.buffer);
    }
    waiting.push_back(std::move(batch));
}

BookOpLooks::BookOpLooks(Scheduler& scheduler_, StagingBufferPool& staging_pool_, const Settings::ResolutionScalingInfo& resolution_)
    : scheduler{scheduler_}, staging_pool{staging_pool_}, resolution{resolution_} {}

BookOpLooks::~BookOpLooks() {
    if (now) Free(*now);
    if (judged) {
        answer.wait();
        Free(*judged);
    }
    for (Look& look : waiting) Free(look);
}

void BookOpLooks::Free(Look& look) {
    for (View& view : look.views) {
        if (view.ref.buffer) staging_pool.FreeDeferred(view.ref);
    }
    if (look.after.buffer) staging_pool.FreeDeferred(look.after);
    if (look.third.buffer) staging_pool.FreeDeferred(look.third);
    look.views.clear();
    look.after = {};
    look.third = {};
}

bool BookOpLooks::Copy(Look& look, Image* image, Buffer* buffer, u64 begin, u64 size, int again) {
    View view{};
    if (image) {
        view.info = image->info;
        view.image = image->Handle();
        view.begin = begin;
        view.part = size;
        if (size > image->guest_size_bytes) return false;
        if (size != 0) view.info->resources.layers = static_cast<s32>(Common::DivCeil(size, u64{image->info.layer_stride})); // (from layer begin / stride on)
        view.dumped = {&*view.info, size != 0 ? size : image->guest_size_bytes, image->IsRescaled()};
        size = Move::DumpBytes(view.dumped, resolution);
        // (multisampled, converted or trimmed: MOVE refuses them anyway, and a plain copy would not hold their texels)
        if (!image->IsInitialized() || image->info.num_samples != 1 ||
            True(image->flags & (VideoCommon::ImageFlagBits::TrimmedLevels | VideoCommon::ImageFlagBits::Converted)) || (size == 0 && True(image->flags & VideoCommon::ImageFlagBits::SparseLayers))) return false;
    } else {
        view.buffer = buffer->Handle();
        view.begin = begin;
        view.dumped = {nullptr, size, false};
    }
    view.size = size;
    if (size == 0 || size > MostBytes || waiting.size() >= MostWaiting || !staging_pool.HasRoom(size)) return false;
    const VideoCommon::EntryCheck::NoSave own{VideoCommon::EntryCheck::Reader::Diagnosis}; // (no save of the old rules)
    view.ref = staging_pool.Request(size, MemoryUsage::Download, true);
    const VkMemoryBarrier barrier{
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .pNext = nullptr,
        .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
    };
    scheduler.RequestOutsideRenderPassOperationContext(VideoCommon::Nx2Perf::BreakReason::Texture);
    if (image) {
        scheduler.Record([barrier, from = view.image, to = view.ref.buffer,
                          copies = [&] {
                              auto all = MoveDiag::DumpCopies(view.dumped, image->AspectMask(), view.ref.offset, resolution);
                              for (VkBufferImageCopy& copy : all) copy.imageSubresource.baseArrayLayer += view.part != 0 ? static_cast<u32>(view.begin / image->info.layer_stride) : 0;
                              return all;
                          }()](vk::CommandBuffer cmdbuf) {
            cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, barrier);
            cmdbuf.CopyImageToBuffer(from, VK_IMAGE_LAYOUT_GENERAL, to, copies);
            cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, barrier);
        });
    } else {
        buffer->MarkUsage(begin, size, false);
        scheduler.Record([barrier, from = view.buffer, to = view.ref.buffer, copy = VkBufferCopy{begin, view.ref.offset, size}](vk::CommandBuffer cmdbuf) {
            cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, barrier);
            cmdbuf.CopyBuffer(from, to, copy);
            cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, barrier);
        });
    }
    if (again) (again == 1 ? look.after : look.third) = view.ref;
    else look.views.push_back(std::move(view));
    return true;
}

void BookOpLooks::Send(Look&& look) {
    look.tick = scheduler.CurrentTick();
    waiting.push_back(std::move(look));
}

/// On a thread of its own: it reads the copies and the layouts, nothing else.
static Move::Verdict JudgeLook(const BookOpLooks::Look& look, const Settings::ResolutionScalingInfo& resolution) {
    std::vector<Move::Dumped> views;
    std::vector<std::span<const u8>> bytes;
    for (const BookOpLooks::View& view : look.views) {
        views.push_back({view.info ? &*view.info : nullptr, view.dumped.guest_size, view.dumped.scaled});
        bytes.push_back(view.ref.mapped_span.first(view.size));
    }
    // (what became of a run is MOVE's account; here only the bytes count)
    const std::vector<Move::Result> results(look.runs.size());
    Move::Verdict verdict = Move::Judge(views, look.runs, results, bytes, 0, look.after.mapped_span.first(look.views.front().size), resolution);
    Move::ByValue(verdict, views);
    return verdict;
}

void BookOpLooks::Frame() {
    if (judged) {
        if (answer.wait_for(std::chrono::seconds{0}) != std::future_status::ready) return;
        const auto [verdict, later] = answer.get();
        const Look& look = *judged;
        std::string what;
        u64 first_place = ~u64{0};
        if (verdict.wrong != 0) {
            const auto name = [&](u32 view) {
                const View& v = look.views[view];
                return v.info ? fmt::format("image type {} format {} pitch {} {}x{}x{} levels {} layers {}{}", static_cast<u32>(v.info->type), static_cast<u32>(v.info->format), v.info->type == VideoCommon::ImageType::Linear ? v.info->pitch : 0, v.info->size.width, v.info->size.height, v.info->size.depth, v.info->resources.levels, v.info->resources.layers, v.dumped.scaled ? " scaled" : "")
                              : fmt::format("{} bytes of {}", v.size, v.buffer ? "a buffer" : "memory");
            };
            what = fmt::format("{} (first at {:#x} of its copy, {} beside what was brought) from", name(0), verdict.first, verdict.neighbours);
            for (u32 i = 1; i < look.views.size(); ++i) what += (i == 1 ? " " : ", ") + name(i);
            if (verdict.first_at != ~u64{0}) {
                const Move::Run& run = look.runs[verdict.first_run];
                what += fmt::format("; the first one asked for at {:#x}: wanted {:08x} from view {} at {:#x}, got {:08x}", verdict.first_at,
                                    verdict.wanted, run.source, run.from + (verdict.first_at - run.to), verdict.got);
                if (verdict.first_run < look.places.size()) first_place = look.places[verdict.first_run] + (verdict.first_at - run.to);
            }
        }
        Feed::OpChecked(look.planted, verdict.wrong, verdict.neighbours, later, verdict.differed, verdict.carried, look.target, what, first_place, verdict.other_form);
        Free(*judged);
        judged.reset();
    }
    if (waiting.empty() || !scheduler.IsFree(waiting.front().tick)) return;
    judged = std::move(waiting.front());
    waiting.pop_front();
    answer = std::async(std::launch::async, [this] {
        const Look& look = *judged;
        u64 later = 0;
        if (look.third.buffer) { // (the same judge: nothing was asked for, so every byte that is another one is wrong)
            const View& view = look.views.front();
            const Move::Dumped dumped{view.info ? &*view.info : nullptr, view.dumped.guest_size, view.dumped.scaled};
            const std::span<const u8> second = look.after.mapped_span.first(view.size), third = look.third.mapped_span.first(view.size);
            later = Move::Judge({&dumped, 1}, {}, {}, {&second, 1}, 0, third, resolution).wrong;
        }
        return std::pair{JudgeLook(look, resolution), later};
    });
}

} // namespace Vulkan

