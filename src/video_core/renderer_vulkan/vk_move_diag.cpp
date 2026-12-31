// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later


#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string_view>

#include "common/alignment.h"
#include "common/div_ceil.h"
#include "common/logging.h"
#include "common/scope_exit.h"
#include "video_core/nx2_entry_check.h"
#include "video_core/nx2_perf_counters.h"
#include "video_core/renderer_vulkan/maxwell_to_vk.h"
#include "video_core/renderer_vulkan/vk_move_diag.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"
#include "video_core/renderer_vulkan/vk_texture_cache.h"
#include "video_core/vulkan_common/vulkan_device.h"

namespace Vulkan {
namespace Move = VideoCommon::Move;
using VideoCommon::ImageInfo;
using VideoCommon::ImageType;
using VideoCore::Surface::PixelFormat;

#ifdef NX2_COH_DIAG
namespace {
constexpr u64 MaxDump = 64ULL << 20;    ///< of one image in a check
constexpr u64 LargeDump = 8ULL << 20;   ///< judging one of these takes long: twice a kind
constexpr size_t MaxWaiting = 4;        ///< batches the GPU has not passed
constexpr u32 PlantEvery = 8;           ///< every n-th check in the game has a planted fault
constexpr u32 ReportPictures = 1800;
constexpr u32 MaxLines = 40;
constexpr std::chrono::milliseconds StartTime{4000}; ///< no new case of the start's test after it

std::string NameOf(const ImageInfo& info, bool scaled) {
    return fmt::format("{}:{}x{}{}{}b{}{}", static_cast<u32>(info.format), info.size.width,
                       info.size.height,
                       info.resources.levels != 1 ? fmt::format("l{}", info.resources.levels) : "",
                       info.resources.layers != 1 ? fmt::format("a{}", info.resources.layers) : "",
                       static_cast<u32>(info.block.height), scaled ? "s" : "");
}

/// Vulkan takes depth and stencil at multiples of 4 of a buffer only; a dump has no gaps.
bool CanDump(const ImageInfo& info) {
    using VideoCore::Surface::SurfaceType;
    const SurfaceType type = VideoCore::Surface::GetFormatType(info.format);
    const u32 plane = type == SurfaceType::DepthStencil ? BytesPerBlock(info.format) : 1;
    return type == SurfaceType::ColorTexture ||
           std::ranges::all_of(VideoCommon::FullDownloadCopies(info), [plane](const auto& copy) {
               return copy.buffer_offset / plane % 4 == 0;
           });
}
} // Anonymous namespace

u32 MoveDiag::Period() noexcept {
    static const u32 period = [] {
        const char* const value = std::getenv("EDEN_NX2_MOVE");
        if (value == nullptr || !std::string_view{value}.starts_with("test")) {
            return 0U;
        }
        const char* const colon = std::strchr(value, ':');
        const long pictures = colon != nullptr ? std::strtol(colon + 1, nullptr, 10) : 0;
        return pictures > 0 ? static_cast<u32>(pictures) : 60U;
    }();
    return period;
}

MoveDiag::MoveDiag(TextureCacheRuntime& runtime_) : runtime{runtime_}, mover{runtime_.mover} {}

MoveDiag::~MoveDiag() {
    Report();
}
#endif

std::vector<VkBufferImageCopy> MoveDiag::DumpCopies(const Move::Dumped& view,
                                                    VkImageAspectFlags aspect, u64 offset,
                                                    const Settings::ResolutionScalingInfo& resolution) {
    std::vector<VkBufferImageCopy> copies;
    const ImageInfo& info = *view.info;
    const bool planes = aspect == (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT);
    const u64 texels = Move::DumpBytes(view, resolution) / 5;
    for (const bool stencil : {false, true}) {
        if (stencil && !planes) {
            break;
        }
        for (const VideoCommon::BufferImageCopy& copy : VideoCommon::FullDownloadCopies(info)) {
            VkExtent3D extent{copy.image_extent.width, copy.image_extent.height, copy.image_extent.depth};
            if (view.scaled) {
                extent = {resolution.ScaleUp(extent.width), resolution.ScaleUp(extent.height), 1};
            }
            const auto place = VideoCommon::PlaceInPlanes(info.format, texels, copy.buffer_offset);
            copies.push_back({
                .bufferOffset = offset + (!planes   ? copy.buffer_offset
                                          : stencil ? place.stencil
                                                    : place.depth),
                .bufferRowLength = info.type == VideoCommon::ImageType::Linear ? copy.buffer_row_length : Common::AlignUp(extent.width, DefaultBlockWidth(info.format)),
                .bufferImageHeight = Common::AlignUp(extent.height, DefaultBlockHeight(info.format)),
                .imageSubresource{!planes   ? aspect
                                  : stencil ? VK_IMAGE_ASPECT_STENCIL_BIT
                                            : VK_IMAGE_ASPECT_DEPTH_BIT,
                                  static_cast<u32>(copy.image_subresource.base_level), 0,
                                  static_cast<u32>(info.resources.layers)},
                .imageOffset{},
                .imageExtent = extent,
            });
        }
    }
    return copies;
}

void MoveDiag::Copies(Scheduler& scheduler, std::span<const VkBufferImageCopy> copies, VkImage image, VkBuffer buffer,
                      bool to_buffer) {
    scheduler.RequestOutsideRenderPassOperationContext(
        VideoCommon::Nx2Perf::BreakReason::Texture);
    scheduler.Record([copies = std::vector<VkBufferImageCopy>(copies.begin(), copies.end()), image, buffer,
                              to_buffer](vk::CommandBuffer cmdbuf) {
        static constexpr VkMemoryBarrier barrier{
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            .pNext = nullptr,
            .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
        };
        cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                               0, barrier);
        if (copies.empty()) {
            return;
        }
        if (to_buffer) {
            cmdbuf.CopyImageToBuffer(image, VK_IMAGE_LAYOUT_GENERAL, buffer, copies);
        } else {
            cmdbuf.CopyBufferToImage(buffer, image, VK_IMAGE_LAYOUT_GENERAL, copies);
        }
        cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                               VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_HOST_BIT, 0,
                               barrier);
    });
}

#ifdef NX2_COH_DIAG
void MoveDiag::Fill(Image& image, u64 seed) {
    VideoCommon::EntryCheck::Excluded(reinterpret_cast<u64>(image.Handle()),
                                      VideoCommon::EntryCheck::Why::Test, false);
    if (!image.ExchangeInitialization()) {
        runtime.scheduler.RequestOutsideRenderPassOperationContext(
            VideoCommon::Nx2Perf::BreakReason::Texture);
        runtime.scheduler.Record([handle = image.Handle(), aspect = image.AspectMask()](
                                     vk::CommandBuffer cmdbuf) {
            cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                   VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0,
                                   VkImageMemoryBarrier{
                                       .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                                       .pNext = nullptr,
                                       .srcAccessMask = 0,
                                       .dstAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
                                       .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
                                       .newLayout = VK_IMAGE_LAYOUT_GENERAL,
                                       .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                                       .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                                       .image = handle,
                                       .subresourceRange{aspect, 0, VK_REMAINING_MIP_LEVELS, 0,
                                                         VK_REMAINING_ARRAY_LAYERS},
                                   });
        });
    }
    const Move::Dumped view{&image.info, image.guest_size_bytes, image.IsRescaled()};
    const u64 size = Move::DumpBytes(view, runtime.resolution);
    const StagingBufferRef ref = runtime.staging_buffer_pool.Request(size + 16, MemoryUsage::Upload);
    const u64 start = Common::AlignUp(ref.offset, VkDeviceSize{16});
    const std::span<u8> bytes = ref.mapped_span.subspan(start - ref.offset, size);
    std::minstd_rand random{static_cast<u32>(seed)};
    for (u64 i = 0; i < size; ++i) {
        bytes[i] = static_cast<u8>(random() >> 8);
    }
    if (image.info.format == PixelFormat::D32_FLOAT) {
        for (u64 i = 0; i + 4 <= size; i += 4) { // (a depth has to be within 0 and 1)
            bytes[i + 3] = 0x3E;
        }
    } else if (image.AspectMask() == (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT)) {
        for (u64 i = 0; i < size / 5; ++i) {
            const float depth = static_cast<float>((random() >> 4) & 0xFFFFFF) / 16777215.0f;
            std::memcpy(bytes.data() + i * 4, &depth, sizeof(depth));
        }
    }
    Copies(runtime.scheduler, DumpCopies(view, image.AspectMask(), start, runtime.resolution), image.Handle(),
           ref.buffer, false);
}

bool MoveDiag::Spoil(MoveCommands& commands, u32 fault) {
    const auto shift = [](auto& copies, auto offset, auto extent, s32 x, s32 y) {
        for (auto& copy : copies) {
            VkOffset3D& at = copy.*offset;
            VkExtent3D& size = copy.*extent;
            if (at.x >= x && at.y >= y) {
                at.x -= x;
                at.y -= y;
                return true;
            }
            if (size.width > static_cast<u32>(2 * x) && size.height > static_cast<u32>(2 * y)) {
                at.x += x; // (it begins at the edge: the other way, and shorter)
                at.y += y;
                size.width -= 2 * static_cast<u32>(x);
                size.height -= 2 * static_cast<u32>(y);
                return true;
            }
        }
        return false;
    };
    const auto drop = [](auto& groups) {
        if (groups.empty()) {
            return false;
        }
        if (--groups.back().count == 0) {
            groups.pop_back();
        }
        return true;
    };
    // (four rows, for compressed blocks have to stay whole)
    const s32 x = fault == 3 ? 4 : 0;
    const s32 y = fault == 2 ? 4 : 0;
    switch (fault) {
    case 1:
        return drop(commands.direct_groups) || drop(commands.write_groups);
    case 2:
    case 3:
        return shift(commands.directs, &VkImageCopy::dstOffset, &VkImageCopy::extent, x, y) ||
               shift(commands.writes, &VkBufferImageCopy::imageOffset,
                     &VkBufferImageCopy::imageExtent, x, y);
    case 4:
        for (MoveCommands::Dispatch& dispatch : commands.dispatches) {
            dispatch.push.from.layout ^= 1U << 8;
        }
        return !commands.dispatches.empty();
    case 5:
        for (MoveCommands::Dispatch& dispatch : commands.dispatches) {
            if (dispatch.push.size > 16) {
                dispatch.push.size -= 16;
                return true;
            }
        }
        return false;
    default:
        return false;
    }
}

MoveDiag::Batch MoveDiag::Record(std::vector<Part> parts, std::span<const Move::Run> runs, u32 fault) {
    Batch batch;
    batch.runs.assign(runs.begin(), runs.end());
    batch.parts = std::move(parts);
    std::vector<MoveView> views;
    for (Part& part : batch.parts) {
        if (part.view.save != nullptr) {
            part.view.save = &part.info;
        }
        views.push_back(part.view);
        batch.views.push_back({part.view.image != nullptr || part.view.save != nullptr ? &part.info : nullptr,
                               part.guest_size, part.view.image != nullptr && part.view.image->IsRescaled()});
    }
    const VideoCommon::EntryCheck::NoSave dumps{VideoCommon::EntryCheck::Reader::Diagnosis};
    const auto dump = [&](size_t i) {
        const MoveView& view = views[i];
        const u64 size = Move::DumpBytes(batch.views[i], runtime.resolution);
        StagingBufferRef ref = runtime.staging_buffer_pool.Request(size, MemoryUsage::Download, true);
        if (view.image != nullptr) {
            Copies(runtime.scheduler, DumpCopies(batch.views[i], view.image->AspectMask(), ref.offset, runtime.resolution),
                   view.image->Handle(), ref.buffer, true);
            return ref;
        }
        Copies(runtime.scheduler, {}, VkImage{}, VkBuffer{}, true); // (its barriers)
        runtime.scheduler.Record([from = view.buffer, to = ref.buffer,
                                  copy = VkBufferCopy{view.offset, ref.offset, size}](
                                     vk::CommandBuffer cmdbuf) { cmdbuf.CopyBuffer(from, to, copy); });
        Copies(runtime.scheduler, {}, VkImage{}, VkBuffer{}, true);
        return ref;
    };
    for (size_t i = 0; i < views.size(); ++i) {
        batch.before.push_back(dump(i));
    }
    bool spoilt = false;
    if (fault != 0) {
        mover.spoil = [&spoilt, fault](MoveCommands& commands) { spoilt = Spoil(commands, fault); };
    }
    const Mover::Receipt receipt = mover.Go(views, runs, true);
    mover.spoil = {};
    batch.fault = spoilt ? fault : 0;
    batch.results.assign(receipt.runs.begin(), receipt.runs.end());
    for (size_t i = 0; i < views.size(); ++i) {
        const bool written = views[i].save == nullptr &&
                             std::ranges::any_of(runs, [i](const Move::Run& run) { return run.target == i; });
        batch.after.push_back(written ? dump(i) : StagingBufferRef{});
    }
    batch.tick = runtime.scheduler.CurrentTick();
    batch.direct = receipt.direct;
    batch.buffered = receipt.buffered;
    batch.dispatches = receipt.dispatches;
    return batch;
}

void MoveDiag::Judge(Batch& batch) {
    Tally& sum = tally[batch.game ? 1 : 0];
    std::vector<std::span<const u8>> before;
    for (size_t i = 0; i < batch.views.size(); ++i) {
        before.push_back(batch.before[i].mapped_span.first(
            Move::DumpBytes(batch.views[i], runtime.resolution)));
    }
    bool bad = false;
    for (u32 i = 0; i < batch.views.size(); ++i) {
        if (batch.after[i].buffer == VkBuffer{}) {
            continue;
        }
        const Move::Verdict verdict =
            Move::Judge(batch.views, batch.runs, batch.results, before, i,
                        batch.after[i].mapped_span.first(before[i].size()), runtime.resolution);
        bad |= verdict.wrong != 0 || verdict.accounts != 0;
        if (batch.fault == 0) {
            sum.wrong += verdict.wrong;
            sum.accounts += verdict.accounts;
            sum.carried += verdict.carried;
            sum.differed += verdict.differed;
            if (verdict.wrong == 0 && verdict.accounts == 0 && verdict.differed != 0) {
                bool compute = false; // (a target gets all of it so or nothing)
                for (size_t r = 0; r < batch.runs.size(); ++r) {
                    compute |= batch.runs[r].target == i && batch.results[r].compute;
                }
                ++sum.paths[compute ? 2 : batch.direct != 0 ? 0 : 1];
            }
            if ((verdict.wrong != 0 || verdict.accounts != 0) && lines++ < MaxLines) {
                LOG_ERROR(Render_Vulkan,
                          "move_wrong {} target {}: {} bytes wrong, first at {:#x} of the dump, {} "
                          "beside the runs, {} runs with wrong accounts",
                          batch.name, i, verdict.wrong, verdict.first, verdict.neighbours,
                          verdict.accounts);
            }
        }
        runtime.staging_buffer_pool.FreeDeferred(batch.after[i]);
    }
    for (StagingBufferRef& ref : batch.before) {
        runtime.staging_buffer_pool.FreeDeferred(ref);
    }
    if (batch.fault != 0) {
        ++sum.planted[batch.fault];
        sum.found[batch.fault] += bad;
        return;
    }
    ++sum.batches;
    sum.direct += batch.direct;
    sum.buffered += batch.buffered;
    sum.dispatches += batch.dispatches;
    sum.most_pieces = (std::max)(sum.most_pieces, u64{batch.direct} + batch.buffered);
    sum.scaled += std::ranges::any_of(batch.views, &Move::Dumped::scaled);
    for (const Move::Result& result : batch.results) {
        ++sum.refused[static_cast<size_t>(result.why)];
        sum.coarse += result.coarse;
    }
}

void MoveDiag::SelfTest(bool native) {
    std::vector<PixelFormat> formats;
    constexpr VkFormatFeatureFlags usage = VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT |
                                           VK_FORMAT_FEATURE_TRANSFER_SRC_BIT |
                                           VK_FORMAT_FEATURE_TRANSFER_DST_BIT;
    for (u32 i = 0; i < VideoCore::Surface::MaxPixelFormat; ++i) {
        const PixelFormat format = static_cast<PixelFormat>(i);
        if (!runtime.LacksFormat(format) &&
            runtime.device.IsFormatSupported(
                MaxwellToVK::SurfaceFormat(runtime.device, FormatType::Optimal, false, format).format,
                usage, FormatType::Optimal)) {
            formats.push_back(format);
        }
    }
    std::mt19937 random{20261226};
    const auto below = [&random](u32 limit) { return static_cast<u32>(random() % limit); };
    const auto info_of = [&](PixelFormat format, bool scaled) {
        ImageInfo info;
        info.format = format;
        info.type = ImageType::e2D;
        const u32 bytes = VideoCore::Surface::BytesPerBlock(format);
        info.size = {(1 + below(600 / bytes + 40)) * DefaultBlockWidth(format) - below(DefaultBlockWidth(format)),
                     (1 + below(200)) * DefaultBlockHeight(format) - below(DefaultBlockHeight(format)), 1};
        info.block = {0, below(5), 0};
        if (!scaled) {
            u32 levels = 1;
            while (levels < 5 && ((std::max)(info.size.width, info.size.height) >> levels) != 0) {
                ++levels;
            }
            info.resources.levels = static_cast<s32>(1 + below(levels));
        }
        info.resources.layers = static_cast<s32>(1 + below(3));
        while (!CanDump(info)) { // (one level begins at 0)
            --info.resources.levels;
        }
        info.native_tiling = native;
        info.layer_stride = VideoCommon::CalculateLayerStride(info);
        return info;
    };
    std::map<PixelFormat, u64> reached;
    std::string unreached;
    std::string out;
    const bool scale = runtime.resolution.active;
    // `a` and `b`: each as an image, scaled or not, or now and then as guest bytes or a save
    // `pitched`: a save into an image, of which the first (1), the second (2) or both (3) lie row by row
    const auto one = [&](PixelFormat a, PixelFormat b, bool both_ways, u32 fault, u32 pitched = 0) {
        std::vector<Part> parts;
        std::array<u32, 2> kinds{}; // 0: an image, 1: a save, 2: guest bytes
        std::array<bool, 2> scaled{};
        bool whole = false; // (of depth with stencil only whole texels go)
        std::string name = "start";
        for (const PixelFormat format : {a, b}) {
            const size_t i = parts.size();
            const bool stencil = VideoCore::Surface::GetFormatType(format) ==
                                 VideoCore::Surface::SurfaceType::DepthStencil;
            scaled[i] = scale && pitched == 0 && DefaultBlockWidth(format) == 1 && below(3) != 0;
            if (stencil && i == 1 && a == b) {
                scaled[1] = scaled[0]; // (it goes to its own scale only)
            }
            whole |= stencil;
            kinds[i] = fault != 0 || stencil || below(6) != 0 ? 0 : 1 + below(2);
            Part part{.info = info_of(format, scaled[i])};
            if (pitched != 0) { // (small: rows against blocks are many rectangles)
                kinds[i] = i == 0 ? 1 : 0;
                part.info.size.height = 1 + below(8);
                part.info.resources = {1, 1};
                part.info.layer_stride = VideoCommon::CalculateLayerStride(part.info);
            }
            if ((pitched >> i & 1) != 0) {
                const u32 row = part.info.size.width * VideoCore::Surface::BytesPerBlock(format);
                part.info.type = ImageType::Linear;
                part.info.block = {};
                part.info.layer_stride = 0;
                part.info.pitch = Common::AlignUp(row, 32U) + 32 * below(4);
            }
            part.guest_size = VideoCommon::CalculateGuestSizeInBytes(part.info);
            name += fmt::format(" {}{}", kinds[i] == 1 ? "save " : kinds[i] == 2 ? "bytes " : "",
                                NameOf(part.info, scaled[i]));
            parts.push_back(part);
        }
        // Both in one memory, one of them some GOBs later
        const u64 starts[]{0, u64{below(3) == 0 ? below(33) : 0} * 512};
        const u64 begin = starts[1];
        const u64 end = (std::min)(parts[0].guest_size, starts[1] + parts[1].guest_size);
        std::vector<Move::Run> runs;
        const u32 grain = below(4);
        const u64 step = pitched != 0 ? 16 : whole || grain > 1 ? 512 : grain == 0 ? 16 : 1;
        bool forth = true;
        for (u64 at = begin; at < end;) {
            const u64 size = (std::min)(end - at, below(3) == 0 ? end : (1 + below(80)) * (step == 1 ? 97 : step));
            const u32 source = both_ways && !forth ? 1 : 0;
            if (kinds[1 - source] != 1) {
                runs.push_back({source, 1 - source, at - starts[source], at - starts[1 - source], size});
            }
            forth = !forth;
            at += size + below(4) * step;
        }
        if (runs.empty()) {
            return;
        }
        // From here on commands name these images: on every way out they have run before the images go
        std::vector<std::unique_ptr<Image>> own;
        std::vector<StagingBufferRef> refs;
        bool finished = false;
        SCOPE_EXIT {
            try {
                for (StagingBufferRef& ref : refs) {
                    runtime.staging_buffer_pool.FreeDeferred(ref);
                }
                if (!finished) {
                    (void)runtime.scheduler.Finish();
                    runtime.scheduler.WaitWorker();
                }
            } catch (...) {
            }
        };
        for (size_t i = 0; i < parts.size(); ++i) {
            Part& part = parts[i];
            if (kinds[i] == 0) {
                own.push_back(std::make_unique<Image>(runtime, part.info, 0, 0));
                part.view.image = own.back().get();
                part.info = part.view.image->info;
                VideoCommon::EntryCheck::Excluded(reinterpret_cast<u64>(part.view.image->Handle()),
                                                  VideoCommon::EntryCheck::Why::Test, false);
                if (scaled[i]) {
                    part.view.image->ScaleUp();
                }
                Fill(*part.view.image, random());
                continue;
            }
            const Move::Dumped view{kinds[i] == 1 ? &part.info : nullptr, part.guest_size, false};
            const u64 size = Move::DumpBytes(view, runtime.resolution);
            refs.push_back(runtime.staging_buffer_pool.Request(size + 64, MemoryUsage::Upload, true));
            std::ranges::generate(refs.back().mapped_span, [&] { return static_cast<u8>(random()); });
            part.view.buffer = refs.back().buffer;
            part.view.offset = Common::AlignUp(refs.back().offset, VkDeviceSize{16});
            part.view.size = part.guest_size;
            part.view.save = kinds[i] == 1 ? &part.info : nullptr;
        }
        Batch batch = Record(std::move(parts), runs, fault);
        batch.name = std::move(name);
        finished = runtime.scheduler.Finish();
        if (!finished) { // (the renderer is closing)
            return;
        }
        const u64 before = tally[0].carried;
        Judge(batch);
        if (tally[0].carried != before) {
            ++reached[a];
            ++reached[b];
        }
    };
    const auto begun = std::chrono::steady_clock::now();
    const auto in_time = [begun] { return std::chrono::steady_clock::now() - begun < StartTime; };
    u32 done = 0;
    try {
        // Only what takes part: an image of another format holds other bytes than its guest's
        std::erase_if(formats, [&](PixelFormat format) {
            ImageInfo info = info_of(format, false);
            info.size = {16, 16, 1};
            info.resources = {1, 1};
            info.layer_stride = VideoCommon::CalculateLayerStride(info);
            const Image image{runtime, info, 0, 0};
            VideoCommon::EntryCheck::Excluded(reinterpret_cast<u64>(image.Handle()),
                                              VideoCommon::EntryCheck::Why::Test, false);
            const Move::Refusal why = mover.ShapeOf(image).refusal;
            if (why != Move::Refusal::None) {
                out += fmt::format(" {} {}", static_cast<u32>(format), Move::Name(why));
            }
            return why != Move::Refusal::None;
        });
        for (u32 fault = 1; fault < Faults.size(); ++fault) {
            for (u32 tries = 0; tries < 60 && tally[0].found[fault] < 2; ++tries) {
                one(PixelFormat::A8B8G8R8_UNORM, PixelFormat::R16G16B16A16_FLOAT, false, fault);
            }
        }
        // Rounds over all formats, each with itself, one of the same element size and any other
        for (u32 round = 0; round < 6 && in_time(); ++round) {
            for (size_t i = 0; i < formats.size() && in_time(); ++i) {
                PixelFormat partner = formats[round % 3 == 0 ? i : below(static_cast<u32>(formats.size()))];
                for (size_t k = 1; round % 3 == 1 && k < formats.size(); ++k) {
                    partner = formats[(i + k) % formats.size()];
                    if (BytesPerBlock(partner) == BytesPerBlock(formats[i])) {
                        break;
                    }
                }
                one(formats[i], partner, round % 2 != 0, 0);
                ++done;
            }
        }
        // A save of a pitch image, into a pitch image, or both: the rows of a save (Plan::One). Colours of whole texels only
        u32 pitched = 0;
        const u64 before = tally[0].paths[1], refused = tally[0].refused[static_cast<size_t>(Move::Refusal::Layout)], wrong = tally[0].wrong + tally[0].accounts;
        for (const PixelFormat format : formats) {
            const auto type = VideoCore::Surface::GetFormatType(format);
            if (type != VideoCore::Surface::SurfaceType::ColorTexture || DefaultBlockHeight(format) != 1) continue;
            one(format, format, false, 0, 1 + pitched++ % 3);
        }
        const u64 lacking = tally[0].refused[static_cast<size_t>(Move::Refusal::Layout)] - refused;
        LOG_INFO(Render_Vulkan, "move_start saves and pitch images: cases {} right {} refused {} verdict={}", pitched, tally[0].paths[1] - before, lacking,
                 tally[0].wrong + tally[0].accounts != wrong || lacking != 0 ? "WRONG" : tally[0].paths[1] - before >= 3 ? "RIGHT" : "NOT_EXERCISED");
    } catch (const std::exception& error) {
        ++tally[0].wrong;
        LOG_ERROR(Render_Vulkan, "move_wrong start: {}", error.what());
    }
    for (const PixelFormat format : formats) {
        if (!reached.contains(format)) {
            unreached += fmt::format(" {}", static_cast<u32>(format));
        }
    }
    LOG_INFO(Render_Vulkan, "move_start formats {} carried {} cases {} of {} in {} ms never:{} | no part:{}",
             formats.size(), reached.size(), done, formats.size() * 6,
             std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - begun).count(),
             unreached.empty() ? " none" : unreached, out.empty() ? " none" : out);
    Report();
}

bool MoveDiag::Frame() {
    while (!waiting.empty() && runtime.scheduler.IsFree(waiting.front().tick)) {
        Judge(waiting.front());
        waiting.pop_front();
    }
    if (++pictures % ReportPictures == 0) {
        Report();
    }
    return pictures % Period() == 0 && waiting.size() < MaxWaiting;
}

u32 MoveDiag::Seen(const Image& from, const Image& to) const {
    const auto it = tally[1].kinds.find(NameOf(to.info, to.IsRescaled()) + " <- " +
                                        NameOf(from.info, from.IsRescaled()));
    return it != tally[1].kinds.end() ? it->second : 0;
}

void MoveDiag::Check(Image& from, Image& to, std::span<const Move::Run> runs) {
    Tally& sum = tally[1];
    const std::string name = NameOf(to.info, to.IsRescaled()) + " <- " + NameOf(from.info, from.IsRescaled());
    const u32 seen = sum.kinds[name]++;
    const Move::Shape shapes[]{mover.ShapeOf(from), mover.ShapeOf(to)};
    for (const Move::Shape& shape : shapes) {
        if (shape.refusal != Move::Refusal::None) {
            ++sum.refused[static_cast<size_t>(shape.refusal)];
            return;
        }
    }
    u64 staging = 0;
    for (const Image* const image : {&from, &to}) {
        const u64 bytes = Move::DumpBytes(
            {&image->info, image->guest_size_bytes, image->IsRescaled()}, runtime.resolution);
        staging += bytes * (image == &to ? 3 : 1); // (filled, and dumped before and after)
        if (bytes > LargeDump && seen >= 2) {
            return;
        }
        if (bytes > MaxDump || !image->IsInitialized()) {
            ++sum.refused[static_cast<size_t>(image->IsInitialized() ? Move::Refusal::Room
                                                                     : Move::Refusal::Empty)];
            return;
        }
        if (!CanDump(image->info)) {
            ++sum.refused[static_cast<size_t>(Move::Refusal::Layout)];
            return;
        }
    }
    // (each request may take up to twice its size; without room it would wait in the pool)
    if (!runtime.staging_buffer_pool.HasRoom(staging * 2)) {
        ++sum.refused[static_cast<size_t>(Move::Refusal::Room)];
        return;
    }
    // The target's copy, with the same bytes in it: the game's own image is only read
    auto copy = std::make_unique<Image>(runtime, to.info, 0, 0);
    // The memory profile may give this one fewer levels than the game's, which it kept whole.
    // (Nothing is recorded yet that names the copy.)
    if (const Move::Refusal why = mover.ShapeOf(*copy).refusal; why != Move::Refusal::None) {
        ++sum.refused[static_cast<size_t>(why)];
        return;
    }
    VideoCommon::EntryCheck::Excluded(reinterpret_cast<u64>(copy->Handle()),
                                      VideoCommon::EntryCheck::Why::Test, false);
    if (to.IsRescaled()) {
        copy->ScaleUp();
    }
    Fill(*copy, 1);
    std::vector<VkImageCopy> levels;
    for (u32 level = 0; level < static_cast<u32>(to.info.resources.levels); ++level) {
        VkExtent3D extent{(std::max)(to.info.size.width >> level, 1U), (std::max)(to.info.size.height >> level, 1U),
                          (std::max)(to.info.size.depth >> level, 1U)};
        if (to.IsRescaled()) {
            extent = {runtime.resolution.ScaleUp(extent.width), runtime.resolution.ScaleUp(extent.height), 1};
        }
        const VkImageSubresourceLayers layers{to.AspectMask(), level, 0,
                                              static_cast<u32>(to.info.resources.layers)};
        levels.push_back({layers, {}, layers, {}, extent});
    }
    runtime.scheduler.Record([levels = std::move(levels), source = to.Handle(),
                              target = copy->Handle()](vk::CommandBuffer cmdbuf) {
        cmdbuf.CopyImage(source, VK_IMAGE_LAYOUT_GENERAL, target, VK_IMAGE_LAYOUT_GENERAL, levels);
    });
    const u32 fault =
        ++checks % PlantEvery == 0
            ? static_cast<u32>(1 + checks / PlantEvery % (Faults.size() - 1))
            : 0;
    std::vector<Part> parts;
    for (Image* const image : {&from, copy.get()}) {
        parts.push_back({.view{.image = image}, .info = image->info, .guest_size = image->guest_size_bytes});
    }
    Batch batch = Record(std::move(parts), runs, fault);
    batch.game = true;
    batch.name = name;
    batch.own.push_back(std::move(copy));
    waiting.push_back(std::move(batch));
}

void MoveDiag::Pair(const Image& from, const Image& to, std::span<const Move::Run> runs) {
    const Move::Shape shapes[]{mover.ShapeOf(from), mover.ShapeOf(to)};
    if (shapes[0].levels.empty() || shapes[1].levels.empty() || runs.empty()) {
        return;
    }
    // Where the target starts in the source, against the blocks of both first levels
    const u64 a = shapes[0].levels.front().block_bytes;
    const u64 b = shapes[1].levels.front().block_bytes;
    const u64 distance = runs.front().from >= runs.front().to ? runs.front().from - runs.front().to
                                                              : runs.front().to - runs.front().from;
    const char* const where = distance == 0                         ? "same start"
                              : distance % (std::max)(a, b) == 0    ? "whole blocks of both"
                              : distance % (std::min)(a, b) == 0    ? "whole blocks of one"
                              : distance % 4096 == 0                ? "4 KiB"
                              : distance % 512 == 0                 ? "a GOB"
                                                                    : "less than a GOB";
    Move::Plan plan;
    plan.Make(shapes, runs, true);
    Distance& entry = distances[fmt::format("{}, {}, {}", where, a == b ? "equal blocks" : "unlike blocks",
                                            shapes[0].levels.front().band_bytes == shapes[1].levels.front().band_bytes
                                                ? "equal rows"
                                                : "unlike rows")];
    ++entry.pairs;
    for (size_t i = 0; i < runs.size(); ++i) {
        entry.bytes += plan.results[i].moved;
        entry.compute += plan.results[i].compute;
        entry.refused += plan.results[i].why != Move::Refusal::None;
    }
    if (plan.pieces.size() > entry.pieces) {
        entry.pieces = plan.pieces.size();
        entry.example = fmt::format("{} <- {} apart {:#x}", NameOf(to.info, to.IsRescaled()),
                                    NameOf(from.info, from.IsRescaled()), distance);
    }
}

std::string MoveDiag::Missing(const Tally& sum) const {
    std::string missing;
    for (size_t i = 0; i < Paths.size(); ++i) {
        missing += sum.paths[i] == 0 ? fmt::format(" [{}]", Paths[i]) : "";
    }
    if (runtime.resolution.active && sum.scaled == 0) {
        missing += " [scaled]";
    }
    for (size_t i = 1; i < Faults.size(); ++i) { // (a check that never found one proves nothing)
        missing += tally[0].found[i] == 0 ? fmt::format(" [start did not find: {}]", Faults[i]) : "";
    }
    return missing;
}

void MoveDiag::Report() const {
    for (const bool game : {false, true}) {
        const Tally& sum = tally[game ? 1 : 0];
        std::string faults;
        for (size_t i = 1; i < Faults.size(); ++i) {
            faults += fmt::format(" [{}] {}/{}", Faults[i], sum.found[i], sum.planted[i]);
        }
        std::string refused;
        for (size_t i = 1; i < sum.refused.size(); ++i) {
            if (sum.refused[i] != 0) {
                refused += fmt::format(" {} {}", Move::Name(static_cast<Move::Refusal>(i)), sum.refused[i]);
            }
        }
        const std::string missing = Missing(sum);
        LOG_INFO(Render_Vulkan,
                 "move_check {} pictures={} batches={} wrong={} accounts={} carried={} differed={} "
                 "direct={} buffered={} dispatches={} scaled={}{} coarse={} most={} kinds={} verdict={} | right by path: direct {}, buffer {}, compute {} | not exercised:{} | found/planted{} | refused{}",
                 game ? "game" : "start", pictures, sum.batches, sum.wrong, sum.accounts, sum.carried,
                 sum.differed, sum.direct, sum.buffered, sum.dispatches, sum.scaled,
                 runtime.resolution.active ? "" : " (NOT_EXERCISED: no scale is set)", sum.coarse, sum.most_pieces, sum.kinds.size(),
                 sum.wrong + sum.accounts != 0 ? "WRONG" : missing.empty() ? "RIGHT" : "NOT_EXERCISED",
                 sum.paths[0], sum.paths[1], sum.paths[2], missing.empty() ? " none" : missing, faults, refused.empty() ? " none" : refused);
    }
    for (const auto& [name, entry] : distances) {
        LOG_INFO(Render_Vulkan, "move_distance [{}] pairs={} bytes={} compute_runs={} refused_runs={} most_rectangles={} {}",
                 name, entry.pairs, entry.bytes, entry.compute, entry.refused, entry.pieces, entry.example);
    }
}
#endif

} // namespace Vulkan

