// SPDX-FileCopyrightText: Copyright 2026 MacGlantine Project
// SPDX-License-Identifier: GPL-3.0-or-later


#include "video_core/renderer_vulkan/vk_book_saves.h"

#include <chrono>
#include <cmath>
#include <cstring>

#include "video_core/renderer_vulkan/vk_move_diag.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"
#include "video_core/renderer_vulkan/vk_texture_cache.h"
#include "video_core/surface.h"
#include "video_core/texture_cache/util.h"

namespace Vulkan {
namespace Feed = VideoCommon::CohBook::Feed;
using VideoCore::Surface::PixelFormat;

namespace {
constexpr VkMemoryBarrier Everything{
    .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
    .pNext = nullptr,
    .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
    .dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
};
/// All floats, then all stencils, as the guest has the texels.
std::vector<u8> Texels(PixelFormat format, std::span<const u8> planes) {
    const u64 count = planes.size() / 5;
    const u32 bytes = VideoCore::Surface::BytesPerBlock(format);
    std::vector<u8> out(count * bytes);
    for (u64 i = 0; i < count; ++i) {
        const u8 stencil = planes[count * 4 + i];
        u8* const texel = out.data() + i * bytes;
        if (format == PixelFormat::D32_FLOAT_S8_UINT) {
            std::memcpy(texel, planes.data() + i * 4, 4);
            texel[4] = stencil;
            continue;
        }
        float depth;
        std::memcpy(&depth, planes.data() + i * 4, sizeof(depth));
        const u32 bits = VideoCommon::Depth24FromFloat(depth);
        const u32 value = format == PixelFormat::D24_UNORM_S8_UINT ? bits | u32{stencil} << 24 : bits << 8 | stencil;
        std::memcpy(texel, &value, sizeof(value));
    }
    return out;
}
} // Anonymous namespace

BookSaves::BookSaves(Scheduler& scheduler_, StagingBufferPool& staging_pool_, const Mover& mover_)
    : scheduler{scheduler_}, staging_pool{staging_pool_}, mover{mover_} {
    Feed::SetSaver(this);
}

BookSaves::~BookSaves() {
    Feed::SetSaver(nullptr);
    if (landing.valid()) landing.wait();
    for (Save& save : waiting) {
        Feed::EndSave(save.serial);
        staging_pool.FreeDeferred(save.ref);
    }
}

bool BookSaves::Room(u64 size) {
    return size != 0 && staging_pool.HasRoom(size);
}

const char* BookSaves::Prepare(Image& image, Save& save, VideoCommon::ImageInfo& one, u64& guest_size, u64& picture) const {
    using Refusal = VideoCommon::Move::Refusal;
    using LayerMemory = VideoCommon::Move::Shape::LayerMemory;
    // Only what MOVE could read as the guest's bytes: a host image can hold others (24-bit depth without stencil is floats there), and these
    // would land in the game's memory.
    if (image.IsRescaled()) return "rescaled";
    if (!image.IsInitialized()) return "not initialized";
    const auto shape = mover.ShapeOf(image);
    // (24-bit depth without stencil is refused too: while its save is under way nobody could give its bytes back to a new image, for MOVE does not
    // convert. It stays, and what the game reads of it goes the way of WriteBackImage.)
    if (shape.refusal != Refusal::None) return VideoCommon::Move::Name(shape.refusal);
    save.guest_size = guest_size = image.guest_size_bytes;
    save.info = one = image.info;
    save.planes = VideoCore::Surface::GetFormatType(image.info.format) == VideoCore::Surface::SurfaceType::DepthStencil;
    // Of an image of which only some layers have memory: these, one behind the other.
    if (!shape.memory.empty()) {
        // (one with a part of its tiles: what the others would give is no byte of the game)
        if (std::ranges::find(shape.memory, LayerMemory::Some) != shape.memory.end()) return "a layer with a part of its memory";
        for (u32 layer = 0; layer < shape.memory.size(); ++layer) if (shape.memory[layer] == LayerMemory::Whole) save.layers.push_back(layer);
        if (save.layers.empty()) return "no layer has memory";
        one.resources.layers = 1;
        guest_size = (std::min)(shape.layer_stride, guest_size); // (the only layer of a chain of levels can end before its stride)
    }
    picture = VideoCommon::Move::DumpBytes({&one, guest_size, false}, Settings::values.resolution_info);
    save.size = picture * (std::max<size_t>)(save.layers.size(), 1);
    return save.size != 0 ? nullptr : "no bytes";
}

bool BookSaves::MaySave(void* view, const char*& never, bool& for_good) {
    Save save;
    VideoCommon::ImageInfo one;
    u64 guest_size{}, picture{};
    Image& image = *static_cast<Image*>(view);
    never = Prepare(image, save, one, guest_size, picture);
    for_good = never && !image.IsRescaled() && image.IsInitialized() && VideoCommon::Move::LastsForGood(mover.ShapeOf(image).refusal);
    return !never && Room(save.size);
}

std::string BookSaves::KindOf(void* view) {
    const VideoCommon::ImageInfo& info = static_cast<Image*>(view)->info;
    return fmt::format("format {} {}x{}x{} samples {} levels {} layers {} type {} block height {} guest size {:#x}", info.format, info.size.width, info.size.height, info.size.depth, info.num_samples, info.resources.levels,
                       info.resources.layers, static_cast<u32>(info.type), info.block.height, static_cast<Image*>(view)->guest_size_bytes);
}

bool BookSaves::SaveImage(void* view, u64 serial) {
    Image& image = *static_cast<Image*>(view);
    Save save{.serial = serial};
    VideoCommon::ImageInfo one;
    u64 guest_size{}, picture{};
    if (Prepare(image, save, one, guest_size, picture) || !Room(save.size)) return false;
    const VideoCommon::Move::Dumped dumped{&one, guest_size, false};
    const VideoCommon::EntryCheck::NoSave own{VideoCommon::EntryCheck::Reader::Diagnosis}; // (no save of the old rules)
    save.ref = staging_pool.Request(save.size, MemoryUsage::Download, true);
    scheduler.RequestOutsideRenderPassOperationContext(VideoCommon::Nx2Perf::BreakReason::Readback);
    scheduler.Record([from = image.Handle(), to = save.ref.buffer,
                      copies = [&] {
                          auto all = MoveDiag::DumpCopies(dumped, image.AspectMask(), save.ref.offset, Settings::values.resolution_info);
                          const size_t levels = all.size();
                          for (size_t i = 1; i < save.layers.size(); ++i) {
                              for (size_t n = 0; n < levels; ++n) {
                                  all.push_back(all[n]);
                                  all.back().bufferOffset += picture * i;
                              }
                          }
                          for (size_t n = 0; n < all.size() && !save.layers.empty(); ++n) all[n].imageSubresource.baseArrayLayer = save.layers[n / levels];
                          return all;
                      }()](vk::CommandBuffer cmdbuf) {
        cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, Everything);
        cmdbuf.CopyImageToBuffer(from, VK_IMAGE_LAYOUT_GENERAL, to, copies);
        cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, Everything);
    });
    save.tick = scheduler.CurrentTick();
    waiting.push_back(std::move(save));
    return true;
}

bool BookSaves::SaveBuffer(u64 handle, u64 begin, u64 end, u64 serial) {
    Save save{.serial = serial, .size = end - begin, .guest_size = end - begin};
    if (!Room(save.size)) return false;
    const VideoCommon::EntryCheck::NoSave own{VideoCommon::EntryCheck::Reader::Diagnosis}; // (no save of the old rules)
    save.ref = staging_pool.Request(save.size, MemoryUsage::Download, true);
    scheduler.RequestOutsideRenderPassOperationContext(VideoCommon::Nx2Perf::BreakReason::Readback);
    scheduler.Record([from = reinterpret_cast<VkBuffer>(handle), to = save.ref.buffer, copy = VkBufferCopy{begin, save.ref.offset, save.size}](vk::CommandBuffer cmdbuf) {
        cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, Everything);
        cmdbuf.CopyBuffer(from, to, copy);
        cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, Everything);
    });
    save.tick = scheduler.CurrentTick();
    waiting.push_back(std::move(save));
    return true;
}

std::optional<MoveView> BookSaves::View(u64 serial) const {
    for (const Save& save : waiting) {
        if (save.serial != serial || save.planes || !save.layers.empty()) continue; // (MOVE knows no rows of single layers)
        return MoveView{.buffer = save.ref.buffer, .offset = save.ref.offset, .size = save.guest_size, .save = save.info ? &*save.info : nullptr};
    }
    return std::nullopt;
}

/// On a thread of its own, without a lock of a cache.
void BookSaves::Land(const Save& save) {
    if (!Feed::SaveAwaited(save.serial)) return; // (stores took all of it meanwhile)
    const std::span<const u8> rows = save.ref.mapped_span.first(save.size);
    if (!save.info) return Feed::LandSave(save.serial, rows, {});
    VideoCommon::ImageInfo info = *save.info;
    if (!save.layers.empty()) info.resources.layers = 1;
    const bool native = info.native_tiling && !info.maxwell_order;
    const auto copies = VideoCommon::FullDownloadCopies(info);
    std::vector<u8> guest(save.guest_size), mask(save.guest_size);
    for (size_t i = 0; i < save.layers.size(); ++i) { // (the others stay without a texel: memory keeps its own there)
        const size_t picture = rows.size() / save.layers.size();
        const std::span<const u8> part = rows.subspan(i * picture, picture);
        const u64 at = save.layers[i] * u64{info.layer_stride}, size = (std::min)(u64{info.layer_stride}, save.guest_size - at);
        const std::span<u8> own = std::span{guest}.subspan(at, size), here = std::span{mask}.subspan(at, size);
        VideoCommon::SwizzleImageToSpan(info, copies, part, own, native);
        VideoCommon::SwizzleImageToSpan(info, copies, std::vector<u8>(picture, 1), here, native);
    }
    if (!save.layers.empty()) return Feed::LandSave(save.serial, guest, mask, !info.maxwell_order);
    const std::vector<u8> texels = save.planes ? Texels(info.format, rows) : std::vector<u8>(rows.begin(), rows.end());
    VideoCommon::SwizzleImageToSpan(info, copies, texels, guest, native);
    VideoCommon::SwizzleImageToSpan(info, copies, std::vector<u8>(texels.size(), 1), mask, native);
    Feed::LandSave(save.serial, guest, mask, !info.maxwell_order);
}

void BookSaves::Frame() {
    if (landing.valid()) {
        if (landing.wait_for(std::chrono::seconds{0}) != std::future_status::ready) return;
        landing.get();
        for (; ready != 0; --ready) {
            Feed::EndSave(waiting.front().serial);
            staging_pool.FreeDeferred(waiting.front().ref); // (with the tick of now: a move may have read it since)
            waiting.pop_front();
        }
    }
    std::vector<const Save*> now; // (a deque does not move them)
    for (const Save& save : waiting) {
        if (!scheduler.IsFree(save.tick)) break;
        now.push_back(&save);
    }
    if (now.empty()) return;
    ready = now.size();
    landing = std::async(std::launch::async, [now = std::move(now)] { for (const Save* const save : now) Land(*save); });
}

bool BookSaves::LieOpen() const {
    return !waiting.empty() && waiting.back().tick == scheduler.CurrentTick();
}

#ifdef NX2_COH_DIAG
std::string BookSaves::Waiting() const {
    if (waiting.empty()) return "none";
    const Save &first = waiting.front(), &last = waiting.back();
    return fmt::format("{} ({} landing), serial {} tick {} to serial {} tick {}", waiting.size(), ready, first.serial, first.tick, last.serial, last.tick);
}
#endif

void BookSaves::Finish() {
    // The newest first: then the chip is through with all of them, and none can become ready behind our back. (Wait hands an open tick over.)
    // False: the device is lost, and nothing lands any more but what already does.
    const bool through = waiting.empty() || scheduler.Wait(waiting.back().tick);
    while (!waiting.empty()) {
        if (landing.valid()) landing.wait();
        if (!through) return;
        Frame(); // (done with these; the rest begins to land)
        if (!landing.valid()) return; // (none could begin)
    }
}

} // namespace Vulkan
