// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <array>
#include <map>
#include <utility>

#include "common/alignment.h"
#include "common/div_ceil.h"
#include "video_core/nx2_perf_counters.h"
#include "video_core/host_shaders/nx2_move_comp_spv.h"
#include "video_core/renderer_vulkan/maxwell_to_vk.h"
#include "video_core/renderer_vulkan/vk_move.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"
#include "video_core/renderer_vulkan/vk_texture_cache.h"
#include "video_core/vulkan_common/vulkan_device.h"

namespace Vulkan {
namespace Move = VideoCommon::Move;
using VideoCommon::ImageFlagBits;

namespace {
/// Offsets of buffer copies: any element, and 4 for depth
constexpr u64 BUFFER_ALIGN = 16;
constexpr u32 GROUP = 256; ///< nx2_move.comp's local size, in 16 bytes
constexpr VkImageAspectFlags DEPTH_STENCIL = VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT;
constexpr std::array<VkImageAspectFlags, 2> PLANES{VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_ASPECT_STENCIL_BIT};

/// Where the guest's texel of depth with stencil has its two parts, as nx2_move.comp numbers it
u32 PlanePlaces(VideoCore::Surface::PixelFormat format) {
    using VideoCore::Surface::PixelFormat;
    return format == PixelFormat::D24_UNORM_S8_UINT ? 1U : format == PixelFormat::S8_UINT_D24_UNORM ? 2U : 0U;
}

struct Rect {
    VkOffset3D offset;
    VkExtent3D extent;
};

/// A piece in texels of the host image. Pieces begin and end on whole GOB columns, on a 16 byte
/// step inside one, or at the image's edge; at every scale two images of one element size place
/// them alike, because the column in the GOB is the same.
Rect HostRect(const Move::Shape& shape, u32 level, u32 x, u32 y, u32 width, u32 height,
              const Settings::ResolutionScalingInfo& resolution) {
    u32 left = x / shape.bytes * shape.tile.width;
    u32 top = y * shape.tile.height;
    u32 right = left + width / shape.bytes * shape.tile.width;
    u32 bottom = top + height * shape.tile.height;
    // (the last blocks of a compressed level reach over its edge)
    right = (std::min)(right, (std::max)(shape.size.width >> level, 1U));
    bottom = (std::min)(bottom, (std::max)(shape.size.height >> level, 1U));
    if (shape.scaled) {
        left = resolution.ScaleUp(left);
        top = resolution.ScaleUp(top);
        right = resolution.ScaleUp(right);
        bottom = resolution.ScaleUp(bottom);
    }
    return {
        .offset = {static_cast<s32>(left), static_cast<s32>(top), 0},
        .extent = {right - left, bottom - top, 1},
    };
}

/// The array layer and the depth a layer of a shape means: a volume's are its slices.
std::pair<u32, s32> LayerOrSlice(const Move::Shape& shape, u32 layer) {
    return shape.depth != 0 ? std::pair{0U, static_cast<s32>(layer)} : std::pair{layer, 0};
}

template <typename Copy>
void Add(std::vector<MoveCommands::Group>& groups, std::vector<Copy>& copies, VkImage from,
         VkImage to, const Copy& copy) {
    if (groups.empty() || groups.back().from != from || groups.back().to != to) {
        groups.push_back({from, to, static_cast<u32>(copies.size()), 0});
    }
    ++groups.back().count;
    copies.push_back(copy);
}
} // Anonymous namespace

void MoveCommands::Make(const Move::Plan& plan, std::span<const Move::Shape> shapes,
                        std::span<const Move::Run> runs, std::span<const View> views,
                        const Settings::ResolutionScalingInfo& resolution) {
    std::vector<u8> uses(views.size()); // 1: read, 2: written
    for (size_t i = 0; i < runs.size(); ++i) {
        if (plan.results[i].why == Move::Refusal::None && plan.results[i].moved != 0) {
            uses[runs[i].source] |= 1;
            uses[runs[i].target] |= 2;
        }
    }
    for (size_t i = 0; i < views.size(); ++i) {
        if ((uses[i] & 2) != 0 && views[i].fresh) {
            fresh.push_back({views[i].image, views[i].aspect});
        }
    }
    std::map<std::array<u32, 7>, u64> shared; ///< Of an image to itself: where a rectangle stands that was read already
    for (const Move::Piece& piece : plan.pieces) {
        const u32 source = runs[piece.run].source;
        const u32 target = runs[piece.run].target;
        const Move::Shape& from = shapes[source];
        const Move::Shape& to = shapes[target];
        if (from.kind != Move::Kind::Image) { // (a part of a row of guest bytes, or rows of a save: one of the two is a pitch image)
            u64 start = from.start + piece.from_x;
            u32 pitch = piece.width;
            if (from.kind == Move::Kind::Rows) {
                const Move::RowsOf& rows = from.rows[piece.from_level];
                pitch = rows.pitch;
                start += rows.offset + piece.from_layer * rows.layer + u64{piece.from_y} * pitch;
            }
            const auto [base, slice] = LayerOrSlice(to, piece.to_layer);
            // Rows that lie no whole number of the target's elements apart go one by one
            const u32 together = pitch % to.bytes == 0 ? piece.height : 1;
            for (u32 y = 0; y < piece.height; y += together) {
                Rect write = HostRect(to, piece.to_level, piece.to_x, piece.to_y + y, piece.width, together, resolution);
                write.offset.z = slice;
                const u64 bytes = u64{pitch} * (together - 1) + piece.width; // (with what lies between the rows)
                const u32 row = together == 1 ? piece.width : pitch;
                keeps.push_back({views[source].buffer, {start + u64{pitch} * y, buffer_bytes, bytes}});
                Add(write_groups, writes, VkImage{}, views[target].image,
                    VkBufferImageCopy{buffer_bytes, row / to.bytes * to.tile.width, together * to.tile.height, {views[target].aspect, piece.to_level, base, 1}, write.offset, write.extent});
                buffer_bytes += Common::AlignUp(bytes, BUFFER_ALIGN);
            }
            continue;
        }
        Rect read = HostRect(from, piece.from_level, piece.from_x, piece.from_y, piece.width,
                                   piece.height, resolution);
        Rect write = HostRect(to, piece.to_level, piece.to_x, piece.to_y, piece.width,
                                    piece.height, resolution);
        const auto [read_base, read_slice] = LayerOrSlice(from, piece.from_layer);
        const auto [write_base, write_slice] = LayerOrSlice(to, piece.to_layer);
        VkImageSubresourceLayers read_layer{views[source].aspect, piece.from_level, read_base, 1};
        VkImageSubresourceLayers write_layer{views[target].aspect, piece.to_level, write_base, 1};
        read.offset.z = read_slice;
        write.offset.z = write_slice;
        // Rows in texels of whole elements, for either format
        const u32 row = Common::AlignUp(write.extent.width, to.tile.width);
        const u32 rows = Common::AlignUp(write.extent.height, to.tile.height);
        // (a compressed edge block has another extent than a whole one: only the buffer takes both)
        if (from.format == to.format && from.depth == 0 && to.depth == 0 && uses[source] == 1 && uses[target] == 2 &&
            read.extent.width == write.extent.width && read.extent.height == write.extent.height) {
            Add(direct_groups, directs, views[source].image, views[target].image,
                VkImageCopy{read_layer, read.offset, write_layer, write.offset, read.extent});
            continue;
        }
        const u32 read_row = Common::AlignUp(read.extent.width, from.tile.width);
        const u32 read_rows = Common::AlignUp(read.extent.height, from.tile.height);
        // Several tiles of one array often take the same rectangle of it: it is read once.
        const std::array<u32, 7> rect{source, piece.from_level, piece.from_layer, piece.from_x, piece.from_y, piece.width, piece.height};
        const auto [known, first] = source == target ? shared.emplace(rect, buffer_bytes) : std::pair{shared.end(), true};
        u64 at = first ? buffer_bytes : known->second;
        for (const VkImageAspectFlags aspect : {VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_ASPECT_STENCIL_BIT}) {
            u64 bytes = u64{read_row / from.tile.width} * from.bytes * (read_rows / from.tile.height);
            if (views[source].aspect == DEPTH_STENCIL) {
                // (floats of 4 bytes and stencils of 1, whatever the guest's element is)
                read_layer.aspectMask = write_layer.aspectMask = aspect;
                bytes = u64{read_row} * read_rows * (aspect == VK_IMAGE_ASPECT_DEPTH_BIT ? 4 : 1);
            } else if (aspect == VK_IMAGE_ASPECT_STENCIL_BIT) {
                break;
            }
            if (first) {
                Add(read_groups, reads, views[source].image, VkImage{},
                    VkBufferImageCopy{at, read_row, read_rows, read_layer, read.offset, read.extent});
                buffer_bytes += Common::AlignUp(bytes, BUFFER_ALIGN);
            }
            Add(write_groups, writes, VkImage{}, views[target].image,
                VkBufferImageCopy{at, row, rows, write_layer, write.offset, write.extent});
            at += Common::AlignUp(bytes, BUFFER_ALIGN);
        }
    }
    if (!plan.segments.empty()) {
        MakeDispatches(plan, shapes, runs, views, resolution);
    }
}

/// The rows of a level and layer that the segments touch, in the temporary buffer: x and width in
/// elements at guest size. An image that is source and target has one of each.
struct MoveCommands::Box {
    u32 view;
    bool written;
    u16 level, layer;
    u32 left, top, right, bottom;
    std::array<MovePush::Side, 2> sides; ///< Of depth with stencil: a plane each. Else the first
};

void MoveCommands::MakeDispatches(const Move::Plan& plan, std::span<const Move::Shape> shapes,
                                  std::span<const Move::Run> runs, std::span<const View> views,
                                  const Settings::ResolutionScalingInfo& resolution) {
    std::vector<Box> boxes;
    const auto find = [&](u32 view, bool written, u16 level, u16 layer) -> Box& {
        for (Box& box : boxes) {
            if (box.view == view && box.written == written && box.level == level && box.layer == layer) {
                return box;
            }
        }
        return boxes.emplace_back(Box{view, written, level, layer, ~0U, ~0U, 0, 0, {}});
    };
    const auto touch = [&](u32 view, bool written, u16 level, u16 layer, u64 at, u64 size) {
        const Move::Shape& shape = shapes[view];
        if (shape.kind != Move::Kind::Image) {
            return;
        }
        Box& box = find(view, written, level, layer);
        const VideoCommon::LevelBands& bands = shape.levels[level];
        const u32 width = Move::LevelBytes(shape, level) / shape.bytes;
        const u32 height = Move::LevelRows(shape, level);
        if (shape.shrunk) { // (a guest texel without a host texel of its own is read beside it)
            box = {view, written, level, layer, 0, 0, width, height, {}};
            return;
        }
        const u64 first = at / bands.band_bytes;
        const u64 last = (at + size - 1) / bands.band_bytes;
        u32 left = 0;
        u32 right = width;
        if (first == last) { // some blocks of one band
            const u32 block = 64 / shape.bytes;
            left = static_cast<u32>(at % bands.band_bytes / bands.block_bytes) * block;
            right = static_cast<u32>((at + size - 1) % bands.band_bytes / bands.block_bytes + 1) * block;
        }
        const u32 rows = bands.band_px / shape.tile.height;
        box.left = (std::min)({box.left, left, width});
        box.right = (std::max)(box.right, (std::min)(right, width));
        box.top = (std::min)(box.top, (std::min)(static_cast<u32>(first) * rows, height));
        box.bottom = (std::max)(box.bottom, (std::min)(static_cast<u32>(last + 1) * rows, height));
    };
    for (const Move::Segment& segment : plan.segments) {
        const Move::Run& run = runs[segment.run];
        touch(run.source, false, segment.from_level, segment.from_layer, segment.from_at, segment.size);
        touch(run.target, true, segment.to_level, segment.to_layer, segment.to_at, segment.size);
    }
    const auto layout_of = [&](const Move::Shape& shape, u32 level) {
        return static_cast<u32>(std::countr_zero(shape.bytes)) |
               (static_cast<u32>(std::countr_zero(shape.levels[level].block_bytes / 512)) << 4) |
               (shape.native ? 1U << 8 : 0) | (shape.scaled ? 1U << 9 : 0);
    };
    const auto side_of = [&](const Move::Shape& shape, u32 level) {
        return MovePush::Side{
            .width = Move::LevelBytes(shape, level),
            .rows = Move::LevelRows(shape, level),
            .blocks = static_cast<u32>(shape.levels[level].band_bytes / shape.levels[level].block_bytes),
            .layout = layout_of(shape, level),
        };
    };
    for (Box& box : boxes) {
        const Move::Shape& shape = shapes[box.view];
        box.sides.fill(side_of(shape, box.level));
        if (box.left >= box.right || box.top >= box.bottom) {
            continue; // padding only
        }
        Rect rect = HostRect(shape, box.level, box.left * shape.bytes, box.top,
                                   (box.right - box.left) * shape.bytes, box.bottom - box.top, resolution);
        // 16 bytes that lie side by side in the guest's block lie so here too, on a multiple of 16
        const u32 per_row = Common::AlignUp(Common::DivCeil(rect.extent.width, shape.tile.width), 16U);
        const u32 height = Common::DivCeil(rect.extent.height, shape.tile.height);
        const u32 x = static_cast<u32>(rect.offset.x) / shape.tile.width;
        const u32 y = static_cast<u32>(rect.offset.y) / shape.tile.height;
        const auto [base_layer, slice] = LayerOrSlice(shape, box.layer);
        rect.offset.z = slice;
        for (u32 plane = 0; plane < (shape.planes ? 2U : 1U); ++plane) {
            const VkBufferImageCopy copy{
                .bufferOffset = buffer_bytes,
                .bufferRowLength = per_row * shape.tile.width,
                .bufferImageHeight = height * shape.tile.height,
                .imageSubresource{shape.planes ? PLANES[plane] : views[box.view].aspect, box.level, base_layer, 1},
                .imageOffset = rect.offset,
                .imageExtent = rect.extent,
            };
            Add(read_groups, reads, views[box.view].image, VkImage{}, copy);
            if (box.written) {
                Add(write_groups, writes, VkImage{}, views[box.view].image, copy);
            }
            // (floats of 4 bytes and stencils of 1, whatever the guest's element is)
            const u32 held = !shape.planes ? shape.bytes : plane == 0 ? 4 : 1;
            MovePush::Side& side = box.sides[plane];
            side.pitch = per_row * held;
            side.base = static_cast<u32>(buffer_bytes) - y * side.pitch - x * held;
            side.layout |= shape.planes ? (plane + 1) << 11 | PlanePlaces(shape.format) << 13 : 0;
            buffer_bytes += u64{side.pitch} * height;
        }
    }
    for (const Move::Segment& segment : plan.segments) {
        const Move::Run& run = runs[segment.run];
        const Move::Shape& from = shapes[run.source];
        const Move::Shape& to = shapes[run.target];
        Dispatch dispatch{
            .push{
                .size = static_cast<u32>(segment.size),
                .up = resolution.up_scale,
                .shift = resolution.down_shift,
            },
        };
        MovePush::Side& source = dispatch.push.from;
        if (from.kind == Move::Kind::Image) {
            source = find(run.source, false, segment.from_level, segment.from_layer).sides[0];
        } else if (from.kind == Move::Kind::Rows) {
            const Move::RowsOf& rows = from.rows[segment.from_level];
            source = side_of(from, segment.from_level);
            source.pitch = rows.pitch;
            source.base = static_cast<u32>(from.start + rows.offset + segment.from_layer * rows.layer);
            dispatch.from = views[run.source].buffer;
        } else {
            source.base = static_cast<u32>(from.start);
            dispatch.from = views[run.source].buffer;
            if (std::ranges::any_of(plan.segments, [&](const Move::Segment& other) {
                    return views[runs[other.run].target].buffer == dispatch.from;
                })) {
                // Written in this batch too: its bytes are put aside first
                const u64 lead = (from.start + segment.from_at) % BUFFER_ALIGN;
                keeps.push_back({dispatch.from,
                                 {from.start + segment.from_at, buffer_bytes + lead, segment.size}});
                source.base = static_cast<u32>(buffer_bytes + lead - segment.from_at);
                buffer_bytes += Common::AlignUp(segment.size + lead, BUFFER_ALIGN);
                dispatch.from = VkBuffer{};
            }
        }
        source.at = static_cast<u32>(segment.from_at);
        MovePush::Side& target = dispatch.push.to;
        if (to.kind == Move::Kind::Image) {
            target = find(run.target, true, segment.to_level, segment.to_layer).sides[0];
            target.layout |= segment.detail ? 1U << 10 : 0;
        } else {
            target.base = static_cast<u32>(to.start);
            dispatch.to = views[run.target].buffer;
        }
        target.at = static_cast<u32>(segment.to_at);
        if (Move::TexelBytes(from, to, run)) { // (each plane of the one with each of the other: the shader takes the bytes both have)
            const MovePush::Side own_source = source, own_target = target;
            for (u32 a = 0; a < (from.planes ? 2U : 1U); ++a) {
                if (from.planes) source = find(run.source, false, segment.from_level, segment.from_layer).sides[a];
                source.at = own_source.at;
                for (u32 b = 0; b < (to.planes ? 2U : 1U); ++b) {
                    if (to.planes) target = find(run.target, true, segment.to_level, segment.to_layer).sides[b];
                    target.at = own_target.at;
                    target.layout = (target.layout | (own_target.layout & 1U << 10)) | 1U << 15;
                    // A part of 24 bits goes into the float that stands there: after whoever wrote another part of it
                    dispatch.after = to.planes && b == 0 && PlanePlaces(to.format) != 0 &&
                                     (from.planes || (run.to | run.size) % to.bytes != 0);
                    dispatches.push_back(dispatch);
                }
            }
            continue;
        }
        dispatches.push_back(dispatch);
        if (to.planes) { // the stencil, at the same texels
            const u32 detail = target.layout & (1U << 10);
            source = find(run.source, false, segment.from_level, segment.from_layer).sides[1];
            target = find(run.target, true, segment.to_level, segment.to_layer).sides[1];
            source.at = static_cast<u32>(segment.from_at);
            target.at = static_cast<u32>(segment.to_at);
            target.layout |= detail;
            dispatches.push_back(dispatch);
        }
    }
}

void MoveCommands::Record(vk::CommandBuffer cmdbuf, VkBuffer temporary, u64 start,
                          const Dispatcher& dispatch) const {
    constexpr VkAccessFlags transfer = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    constexpr VkAccessFlags shader = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    constexpr VkPipelineStageFlags TRANSFER = VK_PIPELINE_STAGE_TRANSFER_BIT;
    constexpr VkPipelineStageFlags COMPUTE = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
    constexpr VkImageLayout layout = VK_IMAGE_LAYOUT_GENERAL;
    const auto barrier = [&](VkPipelineStageFlags before, VkPipelineStageFlags after,
                             VkAccessFlags source, VkAccessFlags target) {
        cmdbuf.PipelineBarrier(before, after, 0,
                               VkMemoryBarrier{
                                   .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                                   .pNext = nullptr,
                                   .srcAccessMask = source,
                                   .dstAccessMask = target,
                               });
    };
    const bool computes = !dispatches.empty();
    const VkPipelineStageFlags inner = computes ? TRANSFER | COMPUTE : TRANSFER;
    const VkAccessFlags inner_access = computes ? transfer | shader : transfer;
    barrier(vk::PIPELINE_STAGE_GRAPHICS_COMPUTE_TRANSFER, inner, VK_ACCESS_MEMORY_WRITE_BIT,
            inner_access);
    for (const Fresh& image : fresh) {
        cmdbuf.PipelineBarrier(TRANSFER, TRANSFER, 0,
                               VkImageMemoryBarrier{
                                   .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                                   .pNext = nullptr,
                                   .srcAccessMask = 0,
                                   .dstAccessMask = transfer,
                                   .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
                                   .newLayout = layout,
                                   .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                                   .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                                   .image = image.image,
                                   .subresourceRange{image.aspect, 0, VK_REMAINING_MIP_LEVELS, 0,
                                                     VK_REMAINING_ARRAY_LAYERS},
                               });
    }
    // (a direct copy's images are in no other copy the other way round: Make)
    for (const Group& group : direct_groups) {
        cmdbuf.CopyImage(group.from, layout, group.to, layout,
                         std::span{directs}.subspan(group.first, group.count));
    }
    for (const Group& group : read_groups) {
        cmdbuf.CopyImageToBuffer(group.from, layout, temporary,
                                 std::span{reads}.subspan(group.first, group.count));
    }
    for (Keep keep : keeps) {
        keep.copy.dstOffset += start;
        cmdbuf.CopyBuffer(keep.buffer, temporary, keep.copy);
    }
    if (computes) {
        barrier(TRANSFER, inner, VK_ACCESS_TRANSFER_WRITE_BIT, inner_access);
        for (const Dispatch& one : dispatches) {
            if (one.after) {
                barrier(COMPUTE, COMPUTE, VK_ACCESS_SHADER_WRITE_BIT, shader);
            }
            MovePush push = one.push;
            for (const auto& [side, own] : {std::pair{&push.from, one.from}, std::pair{&push.to, one.to}}) {
                if (own == VkBuffer{}) {
                    side->base += static_cast<u32>(start);
                }
            }
            dispatch(cmdbuf, one.from != VkBuffer{} ? one.from : temporary,
                     one.to != VkBuffer{} ? one.to : temporary, push);
        }
    }
    if (!write_groups.empty()) {
        barrier(inner, TRANSFER, VK_ACCESS_TRANSFER_WRITE_BIT | (computes ? VK_ACCESS_SHADER_WRITE_BIT : 0),
                transfer);
        for (const Group& group : write_groups) {
            cmdbuf.CopyBufferToImage(temporary, group.to, layout,
                                     std::span{writes}.subspan(group.first, group.count));
        }
    }
    barrier(inner, vk::PIPELINE_STAGE_GRAPHICS_COMPUTE_TRANSFER,
            VK_ACCESS_TRANSFER_WRITE_BIT | (computes ? VK_ACCESS_SHADER_WRITE_BIT : 0),
            VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT);
}

MovePass::MovePass(const Device& device_, Scheduler& scheduler, DescriptorPool& descriptor_pool)
    : ComputePass(device_, scheduler, descriptor_pool,
                  std::array{
                      VkDescriptorSetLayoutBinding{0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
                                                   VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                      VkDescriptorSetLayoutBinding{1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
                                                   VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                  },
                  std::array{
                      VkDescriptorUpdateTemplateEntry{0, 0, 2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 0,
                                                      sizeof(DescriptorUpdateEntry)},
                  },
                  DescriptorBankInfo{
                      .uniform_buffers = 0,
                      .storage_buffers = 2,
                      .texture_buffers = 0,
                      .image_buffers = 0,
                      .textures = 0,
                      .images = 0,
                      .score = 2,
                  },
                  VkPushConstantRange{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(MovePush)},
                  NX2_MOVE_COMP_SPV) {}

void MovePass::Dispatch(vk::CommandBuffer cmdbuf, VkBuffer from, VkBuffer to, const MovePush& push) {
    const std::array<DescriptorUpdateEntry, 2> buffers{
        VkDescriptorBufferInfo{from, 0, VK_WHOLE_SIZE},
        VkDescriptorBufferInfo{to, 0, VK_WHOLE_SIZE},
    };
    const VkDescriptorSet set = descriptor_allocator.Commit();
    device.GetLogical().UpdateDescriptorSet(set, *descriptor_template, buffers.data());
    cmdbuf.BindPipeline(VK_PIPELINE_BIND_POINT_COMPUTE, *pipeline);
    cmdbuf.BindDescriptorSets(VK_PIPELINE_BIND_POINT_COMPUTE, *layout, 0, set, {});
    cmdbuf.PushConstants(*layout, VK_SHADER_STAGE_COMPUTE_BIT, push);
    cmdbuf.Dispatch(Common::DivCeil(push.to.at % 16 + push.size, 16U * GROUP), 1, 1);
}

Mover::Mover(const Device& device_, Scheduler& scheduler_, MemoryAllocator& memory_allocator_,
             const Settings::ResolutionScalingInfo& resolution_)
    : device{device_}, scheduler{scheduler_}, memory_allocator{memory_allocator_}, resolution{resolution_} {}

bool Mover::HaveTemporary(u64 size) {
    constexpr u64 Unit = 4ULL << 20;
    constexpr u64 Idle = 4096; ///< Ticks without a batch that needed so much
    const u64 now = scheduler.CurrentTick();
    std::erase_if(replaced, [this](const Temporary& t) { return scheduler.IsFreeRecorded(t.tick); });
    if (size > temporary.size || (temporary.size > Unit && now - temporary.wanted > Idle)) {
        u64 going = temporary.size;
        for (const Temporary& t : replaced) {
            going += t.size;
        }
        const u64 bytes = Common::AlignUp(size, Unit);
        if (size > MaxBytes || (going > MaxBytes && size > temporary.size)) {
            return false;
        }
        const VkBufferCreateInfo buffer_ci{
            .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            .pNext = nullptr,
            .flags = 0,
            .size = bytes,
            .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                     VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
            .queueFamilyIndexCount = 0,
            .pQueueFamilyIndices = nullptr,
        };
        try {
            Temporary next{VideoCommon::EntryCheck::HostOnly(VideoCommon::EntryCheck::Why::Staging,
                                                             memory_allocator.CreateBuffer(buffer_ci, MemoryUsage::DeviceLocal), false),
                           bytes, now, now};
            if (temporary.size != 0) {
                replaced.push_back(std::move(temporary));
            }
            temporary = std::move(next);
        } catch (const vk::Exception&) { // (no memory now)
            if (size > temporary.size) {
                return false;
            }
        }
    }
    temporary.tick = now;
    if (size * 2 > temporary.size) {
        temporary.wanted = now;
    }
    return true;
}

void Mover::Prepare(DescriptorPool& descriptor_pool) {
    if (!pass) {
        pass.emplace(device, scheduler, descriptor_pool);
    }
}

Move::Shape Mover::ShapeOf(const Image& image) const {
    using VideoCore::Surface::PixelFormat;
    using VideoCore::Surface::SurfaceType;
    Move::Shape shape =
        Move::ShapeOf(image.info, image.guest_size_bytes, image.IsRescaled() ? &resolution : nullptr);
    shape.identity = reinterpret_cast<u64>(image.Handle());
    if (shape.refusal != Move::Refusal::None) {
        return shape;
    }
    // The host image holds the guest's own bytes: uploads copy them, unless one of these is set
    if (True(image.flags & (ImageFlagBits::Converted | ImageFlagBits::AcceleratedUpload |
                            ImageFlagBits::AsynchronousDecode))) {
        shape.refusal = Move::Refusal::Converted;
    } else if (True(image.flags & (ImageFlagBits::UnwrittenSparse | ImageFlagBits::TrimmedLevels)) ||
               (True(image.flags & ImageFlagBits::Unbacked) && False(image.flags & ImageFlagBits::SparseLayers))) {
        // (an image in layers is Unbacked as a whole as well: which of them have memory is said below)
        shape.refusal = Move::Refusal::Partial;
    } else {
        const VkFormat host =
            MaxwellToVK::SurfaceFormat(device, FormatType::Optimal, false, shape.format).format;
        bool same = false;
        switch (VideoCore::Surface::GetFormatType(shape.format)) {
        case SurfaceType::ColorTexture:
            same = shape.bytes == 8 || host != VK_FORMAT_R16G16B16A16_SFLOAT;
            break;
        case SurfaceType::Depth:
            // (Guest bytes may be floats beyond 0 and 1, which Vulkan wants an extension for. The
            // driver is ours, KosmicKrisp: kk_CmdCopyBufferToImage2 hands the bytes to Metal as
            // they are, and D32Float keeps every bit, as the guest's depth buffer does.)
            same = (shape.format == PixelFormat::D32_FLOAT && host == VK_FORMAT_D32_SFLOAT) ||
                   (shape.format == PixelFormat::D16_UNORM && host == VK_FORMAT_D16_UNORM);
            break;
        case SurfaceType::DepthStencil:
            same = host == VK_FORMAT_D32_SFLOAT_S8_UINT;
            break;
        default:
            break;
        }
        if (!same) {
            shape.refusal = Move::Refusal::Format;
        } else if (True(image.flags & ImageFlagBits::SparseLayers)) {
            using Memory = Move::Shape::LayerMemory;
            for (u32 layer = 0; layer < shape.layers; ++layer) {
                shape.memory.push_back(image.SparseLayerWhole(layer)   ? Memory::Whole
                                       : image.SparseLayerBound(layer) ? Memory::Some
                                                                       : Memory::None);
            }
        }
    }
    return shape;
}

Move::Shape Mover::ShapeOf(const MoveView& view) const {
    if (view.image != nullptr) {
        Move::Shape shape = ShapeOf(*view.image);
        if (view.tiles_asked) {
            std::ranges::replace(shape.memory, Move::Shape::LayerMemory::Some, Move::Shape::LayerMemory::Whole);
        }
        return shape;
    }
    if (view.save == nullptr) {
        return {.kind = Move::Kind::Bytes,
                .start = view.offset,
                .held = view.size,
                .bytes = 1,
                .total = view.size,
                .identity = reinterpret_cast<u64>(view.buffer)};
    }
    Move::Shape shape = Move::ShapeOf(*view.save, view.size, nullptr);
    shape.kind = Move::Kind::Rows;
    shape.start = view.offset;
    shape.identity = reinterpret_cast<u64>(view.buffer);
    for (const VideoCommon::BufferImageCopy& copy : VideoCommon::FullDownloadCopies(*view.save)) {
        // (of a pitch image the rows lie as far apart as the guest's)
        shape.rows.push_back({copy.buffer_offset, shape.pitch != 0 ? shape.pitch : Move::LevelBytes(shape, copy.image_subresource.base_level),
                              copy.buffer_size / Move::LevelLayers(shape, copy.image_subresource.base_level)});
        shape.held = copy.buffer_offset + copy.buffer_size;
    }
    return shape;
}

Mover::Receipt Mover::Go(std::span<const MoveView> views, std::span<const Move::Run> runs,
                         bool may_end_pass) {
    shapes.clear();
    targets.clear();
    for (const MoveView& view : views) {
        shapes.push_back(ShapeOf(view));
        const Image* const image = view.image;
        targets.push_back({image != nullptr ? image->Handle() : VkImage{},
                           image != nullptr ? image->AspectMask() : 0,
                           image != nullptr && !image->IsInitialized(), view.buffer});
        shapes.back().empty = targets.back().fresh;
    }
    plan.Make(shapes, runs, pass.has_value());
    MoveCommands commands;
    commands.Make(plan, shapes, runs, targets, resolution);
    if (commands.Empty()) {
        return {.runs = plan.results};
    }
    // (their owners say so: a pass that is open or waits to be one, and memory without a wait)
    const bool in_pass = scheduler.IsRenderPassActive() || scheduler.IsClearDeferred();
    const u64 room = commands.buffer_bytes != 0 ? commands.buffer_bytes + BUFFER_ALIGN : 0;
    const bool passes = !in_pass || may_end_pass;
    if (!passes || (room != 0 && !HaveTemporary(room))) {
        for (u32 i = 0; i < runs.size(); ++i) {
            if (plan.results[i].why == Move::Refusal::None) {
                plan.results[i] = {.refused = runs[i].size,
                                   .why = passes ? Move::Refusal::Room : Move::Refusal::Pass};
            }
        }
        return {.runs = plan.results};
    }
    if (permit) {
        scheduler.RequestOutsideRenderPassOperationContext(VideoCommon::Nx2Perf::BreakReason::Texture);
        if (!permit()) {
            for (u32 i = 0; i < runs.size(); ++i) {
                plan.results[i] = {.refused = runs[i].size, .why = Move::Refusal::Pass};
            }
            return {.runs = plan.results, .ended_pass = in_pass};
        }
    }
    if (spoil) {
        spoil(commands);
    }
    for (u32 i = 0; i < runs.size(); ++i) {
        if (plan.results[i].moved != 0 && views[runs[i].target].image != nullptr) {
            (void)views[runs[i].target].image->ExchangeInitialization();
        }
    }
    // (a clear that waits to be a load op is recorded by this, so before the batch)
    scheduler.RequestOutsideRenderPassOperationContext(VideoCommon::Nx2Perf::BreakReason::Texture);
    const Receipt receipt{
        .runs = plan.results,
        .tick = scheduler.CurrentTick(),
        .ended_pass = in_pass,
        .direct = static_cast<u32>(commands.directs.size()),
        .buffered = static_cast<u32>(commands.writes.size()),
        .dispatches = static_cast<u32>(commands.dispatches.size()),
    };
    scheduler.Record([this, commands = std::move(commands),
                      buffer = *temporary.buffer](vk::CommandBuffer cmdbuf) {
        commands.Record(cmdbuf, buffer, 0,
                        [this](vk::CommandBuffer into, VkBuffer from, VkBuffer to, const MovePush& push) {
                            pass->Dispatch(into, from, to, push);
                        });
    });
    return receipt;
}

} // namespace Vulkan
