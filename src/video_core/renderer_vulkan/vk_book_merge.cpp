// SPDX-FileCopyrightText: Copyright 2026 MacGlantine Project
// SPDX-License-Identifier: GPL-3.0-or-later


#include "video_core/renderer_vulkan/vk_book_merge.h"

#include <algorithm>
#include <array>

#include "common/alignment.h"
#include "common/div_ceil.h"
#include "video_core/host_shaders/nx2_merge_comp_spv.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"
#include "video_core/vulkan_common/vulkan_device.h"

namespace Vulkan {
namespace Move = VideoCommon::Move;

namespace {
constexpr u64 Atom = 16;
/// Of the views of all pieces: one each, whatever is taken from it.
struct Views {
    std::vector<MoveView> all;
    u32 Of(const MoveView& wanted) {
        const auto it = std::ranges::find_if(all, [&](const MoveView& v) { return wanted.image ? v.image == wanted.image : !v.image && v.buffer == wanted.buffer; });
        if (it != all.end()) return static_cast<u32>(it - all.begin());
        all.push_back(wanted);
        return static_cast<u32>(all.size() - 1);
    }
};
bool AllMoved(const Mover::Receipt& receipt) {
    return std::ranges::all_of(receipt.runs, [](const Move::Result& r) { return r.refused == 0; });
}
} // Anonymous namespace

BookMerge::Pass::Pass(const Device& device_, Scheduler& scheduler_, DescriptorPool& descriptor_pool_)
    : ComputePass(device_, scheduler_, descriptor_pool_,
                  std::array{
                      VkDescriptorSetLayoutBinding{0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                      VkDescriptorSetLayoutBinding{1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                  },
                  std::array{VkDescriptorUpdateTemplateEntry{0, 0, 2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 0, sizeof(DescriptorUpdateEntry)}},
                  DescriptorBankInfo{.uniform_buffers = 0, .storage_buffers = 2, .texture_buffers = 0, .image_buffers = 0, .textures = 0, .images = 0, .score = 2},
                  VkPushConstantRange{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(Push)}, NX2_MERGE_COMP_SPV) {}

void BookMerge::Pass::Dispatch(vk::CommandBuffer cmdbuf, VkBuffer buffer, const Push& push) {
    const std::array<DescriptorUpdateEntry, 2> buffers{VkDescriptorBufferInfo{buffer, 0, VK_WHOLE_SIZE}, VkDescriptorBufferInfo{buffer, 0, VK_WHOLE_SIZE}};
    const VkDescriptorSet set = descriptor_allocator.Commit();
    device.GetLogical().UpdateDescriptorSet(set, *descriptor_template, buffers.data());
    cmdbuf.BindPipeline(VK_PIPELINE_BIND_POINT_COMPUTE, *pipeline);
    cmdbuf.BindDescriptorSets(VK_PIPELINE_BIND_POINT_COMPUTE, *layout, 0, set, {});
    cmdbuf.PushConstants(*layout, VK_SHADER_STAGE_COMPUTE_BIT, push);
    cmdbuf.Dispatch(Common::DivCeil(static_cast<u32>(push.before % Atom + push.size), static_cast<u32>(Atom) * 256U), 1, 1);
}

BookMerge::BookMerge(const Device& device_, Scheduler& scheduler_, DescriptorPool& descriptor_pool_, StagingBufferPool& staging_pool_, Mover& mover_)
    : scheduler{scheduler_}, staging_pool{staging_pool_}, mover{mover_}, pass{device_, scheduler_, descriptor_pool_} {}

BookMerge::~BookMerge() {
    Forget();
}

void BookMerge::Forget() {
    if (ref.buffer) staging_pool.FreeDeferred(ref);
    ref = {};
    places.clear();
    results.clear();
}

bool BookMerge::Bring(std::span<const Piece> pieces, std::span<const MoveView> views, bool after) {
    Views all;
    const u32 own = all.Of({.buffer = ref.buffer, .offset = ref.offset, .size = size});
    std::vector<Move::Run> runs;
    size_t i = 0;
    for (const Piece& piece : pieces) {
        for (const auto& output : piece.outputs) {
            runs.push_back({all.Of(views[i]), own, output.side.offset, after ? places[i].after : places[i].before, piece.size});
            ++i;
        }
    }
    return AllMoved(mover.Go(all.all, runs, true));
}

bool BookMerge::Keep(std::span<const Piece> pieces, std::span<const MoveView> views, std::span<const u32> elements) {
    Forget();
    u64 cursor = 0;
    const auto take = [&](const Piece& piece) {
        const u64 at = cursor + piece.place % Atom;
        cursor += Common::AlignUp(piece.size + Atom, Atom);
        return at;
    };
    size_t i = 0;
    for (const Piece& piece : pieces) {
        for (const auto& output : piece.outputs) {
            if (output.side.offset % Atom != piece.place % Atom) return false;
            const u64 before = take(piece), after = take(piece);
            places.push_back({before, after, elements[i++]});
        }
        results.push_back(take(piece));
    }
    size = cursor;
    if (size > MostBytes || !staging_pool.HasRoom(size)) {
        Forget();
        return false;
    }
    ref = staging_pool.Request(size, MemoryUsage::DeviceLocal, true);
    if (Bring(pieces, views, false)) return true;
    Forget();
    return false;
}

bool BookMerge::Merge(std::span<const Piece> pieces, std::span<const MoveView> views) {
    if (!ref.buffer || !Bring(pieces, views, true)) {
        Forget();
        return false;
    }
    std::vector<VkBufferCopy> starts;
    std::vector<std::vector<Push>> rounds; ///< Of all pieces the first output, then the second ...
    Views all;
    const u32 own = all.Of({.buffer = ref.buffer, .offset = ref.offset, .size = size});
    std::vector<Move::Run> back;
    size_t i = 0;
    for (size_t p = 0; p < pieces.size(); ++p) {
        size_t round = 0, last = ~size_t{0};
        for (const auto& output : pieces[p].outputs) {
            const size_t at = i++;
            if (!output.counts) continue;
            // All of them had the same bytes before: so has the result, until one was hit.
            if (round == 0) starts.push_back({ref.offset + places[at].before, ref.offset + results[p], pieces[p].size});
            if (rounds.size() == round) rounds.emplace_back();
            const auto in = [&](u64 place) { return static_cast<u32>(ref.offset + place); };
            rounds[round++].push_back({in(places[at].before), in(places[at].after), in(results[p]), static_cast<u32>(pieces[p].size), places[at].element});
            last = at;
        }
        if (last == ~size_t{0}) continue; // (a store came over it: memory has it)
        const auto& output = pieces[p].outputs[last - (i - pieces[p].outputs.size())];
        back.push_back({own, all.Of(views[last]), results[p], output.side.offset, pieces[p].size});
    }
    if (back.empty()) {
        Forget();
        return true;
    }
    scheduler.RequestOutsideRenderPassOperationContext(VideoCommon::Nx2Perf::BreakReason::Texture);
    scheduler.Record([this, buffer = ref.buffer, starts = std::move(starts), rounds = std::move(rounds)](vk::CommandBuffer cmdbuf) {
        const auto barrier = [&] {
            cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, 0,
                                   VkMemoryBarrier{
                                       .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                                       .pNext = nullptr,
                                       .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                                       .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                                   });
        };
        barrier();
        cmdbuf.CopyBuffer(buffer, buffer, starts);
        for (const std::vector<Push>& round : rounds) {
            barrier();
            for (const Push& push : round) pass.Dispatch(cmdbuf, buffer, push);
        }
        barrier();
    });
    const bool good = AllMoved(mover.Go(all.all, back, true));
    Forget();
    return good;
}

} // namespace Vulkan

