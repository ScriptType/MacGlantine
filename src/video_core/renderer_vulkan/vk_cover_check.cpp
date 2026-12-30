// SPDX-FileCopyrightText: Copyright 2026 MacGlantine Project
// SPDX-License-Identifier: GPL-3.0-or-later


#include "video_core/renderer_vulkan/vk_cover_check.h"

#include <algorithm>
#include <bit>
#include <utility>

#include "common/alignment.h"
#include "common/logging.h"
#include "core/core.h"
#include "video_core/engines/maxwell_3d.h"
#include "video_core/nx2_entry_check.h"
#include "video_core/renderer_vulkan/vk_move_diag.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"
#include "video_core/renderer_vulkan/vk_texture_cache.h"
#include "video_core/texture_cache/formatter.h"

namespace Vulkan {
namespace Check = VideoCommon::CoverCheck;
namespace Feed = VideoCommon::CohBook::Feed;

namespace {
constexpr u64 MostBytes = 64ULL << 20; ///< of one target
constexpr u32 MostInPicture = 4;       ///< samples; each waits for the chip
constexpr u64 ReportPictures = 1800;
constexpr u32 MaxLines = 64;

u64 HandleOf(const Image& image) {
    return reinterpret_cast<u64>(image.Handle());
}
Check::Kind KindOf(const CoverCheck::Coverage& c, const Image& image) {
    using Top = Tegra::Engines::Maxwell3D::Regs::PrimitiveTopology;
    if (c.kind == CoverCheck::Coverage::Kind::Compute) return image.info.type == VideoCommon::ImageType::e3D ? Check::Kind::Compute3D : Check::Kind::Compute2D;
    return c.topology == static_cast<u32>(Top::Quads) ? Check::Kind::Quad : c.topology == static_cast<u32>(Top::TriangleStrip) ? Check::Kind::Strip : Check::Kind::Triangle;
}
} // Anonymous namespace

CoverCheck::~CoverCheck() {
    if (option.every != 0) Report();
}

bool CoverCheck::On() {
    if (!Feed::ProofsOn()) return false;
    if (!std::exchange(asked, true)) {
        option = Check::ReadOption(Feed::CoverOption());
        LOG_INFO(Render_Vulkan, "coh_cover every={} plant={} option={}", option.every, option.plant, Feed::CoverOption());
    }
    return option.every != 0;
}

bool CoverCheck::Due(u64 program) {
    if (const u64 now = Core::g_nx2_present_count.load(std::memory_order_relaxed); now != picture) {
        picture = now;
        in_picture = 0;
        if (now >= reported + ReportPictures) {
            reported = now;
            Report();
        }
    }
    if (!programs.Due(program)) return false;
    if (in_picture < MostInPicture) return true;
    programs.Capped(program);
    return false;
}

bool CoverCheck::Choose(u64 program, const Coverage& coverage, std::span<const Output> outputs) {
    samples.clear();
    const bool draw = coverage.kind == Coverage::Kind::Draw;
    bool proof = false;
    u64 room = 0;
    for (const Output& o : outputs) {
        if (Feed::PaperCovers(coverage, HandleOf(*o.image), draw, o.slot, o.format) != nullptr) continue; // (Committed counts why)
        proof = true;
        const auto& info = o.image->info;
        const u32 texel = VideoCore::Surface::BytesPerBlock(info.format);
        const auto marker = Check::Marker::For(fmt::format("{}", info.format), texel);
        const std::array<u32, 3> size{info.size.width, info.size.height, info.size.depth};
        const u64 bytes = u64{size[0]} * size[1] * size[2] * texel;
        const auto refusal = runtime.mover.ShapeOf({.image = o.image}).refusal; // (Layout: a volume, which the mover does not take)
        const char* const why = std::ranges::count(outputs, o.image, &Output::image) != 1 ? "twice" :
            !o.image->IsInitialized() ? "fresh" : !marker ? "format" :
            u64{size[0]} * size[1] * size[2] < 2 * Check::FewestTexels ? "small" : // (some may meet the marker, and enough have to be left)
            refusal != VideoCommon::Move::Refusal::None && refusal != VideoCommon::Move::Refusal::Layout ? "host_layout" :
            bytes > MostBytes ? "size" : !runtime.staging_buffer_pool.HasRoom(room + 4 * bytes) ? "room" : nullptr;
        if (why != nullptr) {
            ++skipped[why];
            continue;
        }
        room += 4 * bytes;
        samples.push_back({.image = o.image, .slot = o.slot, .proved = false, .kind = KindOf(coverage, *o.image), .marker = *marker, .size = size});
        samples.back().bytes.resize(bytes);
    }
    if (samples.empty()) {
        programs.Wait(program, proof ? option.every : 1, proof ? Check::Programs::Miss::Skipped : Check::Programs::Miss::NoProof);
        return false;
    }
    ++in_picture;
    state = coverage;
    program_now = program;
    turn = programs.Next(program, option.plant);
    shortened = false;
    return true;
}

void CoverCheck::Copy(const Sample& s, const StagingBufferRef& buffer, u64 offset, bool to_buffer) {
    const VkBufferImageCopy copy{
        .bufferOffset = offset,
        .bufferRowLength = 0,
        .bufferImageHeight = 0,
        .imageSubresource{VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
        .imageOffset{},
        .imageExtent{s.size[0], s.size[1], s.size[2]},
    };
    MoveDiag::Copies(runtime.scheduler, {&copy, 1}, s.image->Handle(), buffer.buffer, to_buffer);
}

void CoverCheck::Upload(const Sample& s, std::span<const u8> bytes) {
    const StagingBufferRef ref = runtime.staging_buffer_pool.Request(bytes.size() + 16, MemoryUsage::Upload);
    const u64 start = Common::AlignUp(ref.offset, VkDeviceSize{16});
    std::ranges::copy(bytes, ref.mapped_span.subspan(start - ref.offset).begin());
    Copy(s, ref, start, false);
}

void CoverCheck::Plant() {
    const VideoCommon::EntryCheck::NoSave dumps{VideoCommon::EntryCheck::Reader::Diagnosis};
    const auto dump = [&](const Sample& s) {
        const StagingBufferRef ref = runtime.staging_buffer_pool.Request(s.bytes.size(), MemoryUsage::Download, true);
        Copy(s, ref, ref.offset, true); // (its barriers hold back what comes after it; what was held back comes before it)
        return ref;
    };
    for (Sample& s : samples) {
        s.before = dump(s);
        s.marker.Fill(s.bytes, turn.other);
        Upload(s, s.bytes);
        s.arrived = dump(s);
    }
}

void CoverCheck::Shorten(const LeaveOut& pipeline_without) {
    if (!turn.plant) return;
    if (turn.channel) {
        std::array<u8, 8> left_out{};
        for (const Sample& s : samples) {
            const u32 channels = Feed::PaperChannels(static_cast<u32>(s.image->info.format));
            left_out[s.slot] = static_cast<u8>(1U << (*turn.channel % static_cast<u32>(std::popcount(channels))));
        }
        variant = pipeline_without(left_out);
        if (variant) {
            shortened = true;
            runtime.scheduler.Record([bound = *variant](vk::CommandBuffer cmdbuf) { cmdbuf.BindPipeline(VK_PIPELINE_BIND_POINT_GRAPHICS, bound); });
            return;
        }
    }
    turn.channel.reset();
    if (state.width < 2 || state.height < 2) return;
    shortened = true;
    const VkRect2D scissor{{}, {static_cast<u32>(state.width) - 1, static_cast<u32>(state.height) - 1}};
    runtime.scheduler.Record([scissor](vk::CommandBuffer cmdbuf) { cmdbuf.SetScissor(0, scissor); });
}

std::array<u32, 3> CoverCheck::Grid(std::array<u32, 3> grid) {
    if (samples.empty() || !turn.plant) return grid;
    turn.channel.reset();
    // Only where the last group is known to be needed: the groups before it do not reach the edge.
    const std::array<u64, 2> reach{state.width, state.height};
    for (u32 axis = 0; axis < 2; ++axis) {
        if (grid[axis] < 2 || !std::ranges::all_of(samples, [&](const Sample& s) { return reach[axis] / grid[axis] * (grid[axis] - 1) < s.size[axis]; })) continue;
        shortened = true;
        --grid[axis];
        break;
    }
    return grid;
}

void CoverCheck::Committed(u64 program, const Coverage& coverage, std::span<const Output> outputs) {
    bool any = false;
    for (const Output& o : outputs) {
        const char* const why = Feed::PaperCovers(coverage, HandleOf(*o.image), coverage.kind == Coverage::Kind::Draw, o.slot, o.format);
        if (why != nullptr) {
            ++skipped[why];
            continue;
        }
        any = true;
        ++tally[static_cast<size_t>(KindOf(coverage, *o.image))].met;
        for (Sample& s : samples) s.proved |= s.image == o.image;
    }
    if (any) programs.Proved(program);
}

void CoverCheck::After() {
    if (samples.empty()) return;
    const VideoCommon::EntryCheck::NoSave dumps{VideoCommon::EntryCheck::Reader::Diagnosis};
    for (Sample& s : samples) {
        s.after = runtime.staging_buffer_pool.Request(s.bytes.size(), MemoryUsage::Download, true);
        Copy(s, s.after, s.after.offset, true);
    }
    turn.plant = shortened;
    if (runtime.scheduler.Finish()) {
        bool hole = false;
        for (Sample& s : samples) hole |= Judge(s);
        if (programs.Sampled(program_now, option.every, turn, hole)) ++tally[static_cast<size_t>(samples.front().kind)].wrong;
    }
    for (Sample& s : samples) {
        for (StagingBufferRef* const ref : {&s.before, &s.arrived, &s.after}) runtime.staging_buffer_pool.FreeDeferred(*ref);
    }
    samples.clear();
    variant = {}; // (the chip is done with it)
}

bool CoverCheck::Judge(const Sample& s) {
    const auto bytes = [&](const StagingBufferRef& ref) { return std::span<const u8>{ref.mapped_span}.first(s.bytes.size()); };
    // What an undrawn texel holds is what really arrived; that it is the marker is asked by itself.
    const std::span<const u8> arrived = bytes(s.arrived);
    const Check::Found f = Check::Look(arrived, bytes(s.after), s.marker, s.size);
    if (f.hole) {
        const auto after = bytes(s.after);
        std::vector<u8> healed(after.begin(), after.end());
        Check::Heal(arrived, bytes(s.before), healed, s.marker.texel, f.unwritten);
        Upload(s, healed);
    }
    Check::Tally& t = tally[static_cast<size_t>(s.kind)];
    if (!std::ranges::equal(arrived, s.bytes)) {
        ++t.lost;
        return false;
    }
    if (!s.proved) {
        ++t.changed;
        return false;
    }
    const bool draw = state.kind == Coverage::Kind::Draw;
    if (turn.plant && turn.channel) {
        ++t.channels;
        const bool some = std::ranges::any_of(f.unwritten, [](u8 bits) { return bits != 0; });
        t.channels_caught += f.left == f.texels || some; // (its only channel; or one of several)
        t.packed += std::ranges::any_of(f.unwritten, [](u8 bits) { return bits != 0 && bits != 0xFF; });
        return false;
    }
    if (turn.plant) {
        ++t.planted;
        t.caught += f.hole && (!draw || (f.hi[0] == s.size[0] - 1 && f.hi[1] == s.size[1] - 1));
        return false;
    }
    ++t.sampled;
    if (!f.hole) {
        t.Clean(f);
        return false;
    }
    ++t.holes;
    if (lines++ < MaxLines) {
        const auto [low, high] = std::bit_cast<std::array<u64, 2>>(f.unwritten);
        LOG_ERROR(Render_Vulkan,
                  "cover_hole kind={} marker={} program={:016x} vs={:016x} fs={:016x} image={:#x} format={} size={}x{}x{} slot={} left={}/{} unwritten={:016x}{:016x} "
                  "rect={},{},{}-{},{},{} source={} count={} first={} indexed={} topology={} flags={:#x} mask={:#x} outputs={:#x} viewport={},{},{},{} scissor={},{},{},{}",
                  Check::KindNames[static_cast<size_t>(s.kind)], turn.other, program_now, state.vertex, state.fragment, s.image->gpu_addr, s.image->info.format,
                  s.size[0], s.size[1], s.size[2], s.slot, f.left, f.texels, high, low, f.lo[0], f.lo[1], f.lo[2], f.hi[0], f.hi[1], f.hi[2],
                  state.source ? state.source : "none", state.count, state.first, state.indexed, state.topology, state.flags,
                  s.slot < 8 ? state.masks[s.slot] : 0, s.slot < 8 ? state.outputs[s.slot] : 0, state.viewport[0], state.viewport[1], state.viewport[2],
                  state.viewport[3], state.scissor[0], state.scissor[1], state.scissor[2], state.scissor[3]);
    }
    return true;
}

void CoverCheck::Report() const {
    std::string text = fmt::format("coh_cover p={} programs={}", picture, programs.Count());
    const auto unsampled = programs.Unsampled(); // (proved, and never looked at)
    for (size_t i = 0; i < unsampled.size(); ++i) text += fmt::format(" unsampled.{}={}", Check::Programs::MissNames[i], unsampled[i]);
    for (size_t i = 0; i < tally.size(); ++i) {
        const Check::Tally& t = tally[i];
        text += fmt::format(" {}={} met={} sampled={} clean={} holes={} wrong={} changed={} lost={} caught={}/{} channels={}/{} packed={} left=+{:.0f}/{:.0f}", Check::KindNames[i],
                            Check::Verdict(t, i < static_cast<size_t>(Check::Kind::Compute2D)),
                            t.met, t.sampled, t.clean, t.holes, t.wrong, t.changed, t.lost, t.caught, t.planted,
                            t.channels_caught, t.channels, t.packed, t.over, t.limit);
    }
    for (const auto& [why, count] : skipped) text += fmt::format(" skip.{}={}", why, count);
    LOG_INFO(Render_Vulkan, "{}", text);
}

} // namespace Vulkan

