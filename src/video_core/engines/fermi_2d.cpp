// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2018 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <atomic>
#include <bit>
#include <cstdlib>
#include <optional>
#include "common/assert.h"
#include "common/logging.h"
#include "video_core/nx2_held_done.h"
#include "video_core/draw_prep.h"
#include "video_core/engines/fermi_2d.h"
#include "video_core/engines/maxwell_dma.h"
#include "video_core/engines/sw_blitter/blitter.h"
#include "video_core/memory_manager.h"
#include "video_core/nx2_perf_counters.h"
#include "video_core/nx2_store_rect.h"
#include "video_core/rasterizer_interface.h"
#include "video_core/surface.h"
#include "video_core/textures/decoders.h"

using VideoCore::Surface::BytesPerBlock;
using VideoCore::Surface::PixelFormatFromRenderTargetFormat;

namespace Tegra::Engines {

using namespace Texture;

Fermi2D::Fermi2D(MemoryManager& memory_manager_) : memory_manager{memory_manager_} {
    sw_blitter = std::make_unique<Blitter::SoftwareBlitEngine>(memory_manager);
    // Nvidia's OpenGL driver seems to assume these values
    regs.src.depth = 1;
    regs.dst.depth = 1;

    execution_mask.reset();
    execution_mask[FERMI2D_REG_INDEX(pixels_from_memory.src_y0) + 1] = true;
}

Fermi2D::~Fermi2D() = default;

void Fermi2D::BindRasterizer(VideoCore::RasterizerInterface* rasterizer_) {
    rasterizer = rasterizer_;
}

void Fermi2D::CallMethod(Core::System& system, u32 method, u32 method_argument, bool is_last_call) {
    ASSERT_MSG(method < Regs::NUM_REGS, "Invalid Fermi2D register, increase the size of the Regs structure");
    regs.reg_array[method] = method_argument;

    if (method == FERMI2D_REG_INDEX(pixels_from_memory.src_y0) + 1) {
        Blit();
    }
}

void Fermi2D::CallMultiMethod(Core::System& system, u32 method, const u32* base_start, u32 amount, u32 methods_pending) {
    for (u32 i = 0; i < amount; ++i) {
        CallMethod(system, method, base_start[i], methods_pending - i <= 1);
    }
}

void Fermi2D::ConsumeSinkImpl(Core::System& system) {
    for (auto [method, value] : method_sink) {
        regs.reg_array[method] = value;
    }
    method_sink.clear();
}

void Fermi2D::Blit() {
    if (prep != nullptr) [[unlikely]] {
        // Draw prep: the blit runs on the back with these registers (a mirror engine).
        prep->Blit(*this);
        return;
    }
    if (VideoCommon::HeldWords::count.load(std::memory_order_relaxed) != 0) [[unlikely]] {
        for (const Surface* const surface : {&regs.src, &regs.dst}) {
            const u32 bytes = BytesPerBlock(PixelFormatFromRenderTargetFormat(surface->format));
            VideoCommon::LandHeldIn(*rasterizer, memory_manager, surface->Address(),
                                    surface->linear == MemoryLayout::Pitch
                                        ? u64{surface->pitch} * surface->height
                                        : CalculateSize(true, bytes, surface->width, surface->height, surface->depth,
                                                        surface->block_height, surface->block_depth),
                                    surface == &regs.src ? VideoCommon::GateDiag::Key::HeldWaitSource
                                                         : VideoCommon::GateDiag::Key::HeldWaitTarget);
        }
    }
    LOG_DEBUG(HW_GPU, "called. source address={:#x}, destination address={:#x}", regs.src.Address(), regs.dst.Address());

    UNIMPLEMENTED_IF_MSG(regs.operation != Operation::SrcCopy, "Operation is not copy");
    UNIMPLEMENTED_IF_MSG(regs.src.layer != 0, "Source layer is not zero");
    UNIMPLEMENTED_IF_MSG(regs.dst.layer != 0, "Destination layer is not zero");
    UNIMPLEMENTED_IF_MSG(regs.clip_enable != 0, "Clipped blit enabled");

    const auto& args = regs.pixels_from_memory;
    constexpr s64 null_derivative = 1ULL << 32;
    Surface src = regs.src;
    // The byte size below drives the delegation decision and the pitch alignment arithmetic, and
    // the software blitter copies rows with it: guessing 4 bytes for an undecodable format makes
    // a pitch linear copy read past the end of the source. Skip the blit instead.
    // The destination's too: the accelerated path builds its image with a guessed format, the
    // software blitter writes rows with its byte size.
    const auto src_pixel_format =
        VideoCore::Surface::TryPixelFormatFromRenderTargetFormat(src.format);
    const bool dst_decodable =
        VideoCore::Surface::TryPixelFormatFromRenderTargetFormat(regs.dst.format).has_value();
    if (!src_pixel_format || !dst_decodable) {
        VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::SwBlitRefused);
        static std::atomic<u32> logged{};
        if (logged.fetch_add(1, std::memory_order_relaxed) < 8) {
            LOG_CRITICAL(HW_GPU, "Fermi2D: undecodable {} format {:#x}, blit skipped",
                         src_pixel_format ? "destination" : "source",
                         static_cast<u32>(src_pixel_format ? regs.dst.format : src.format));
        }
        return;
    }
    const auto bytes_per_pixel = BytesPerBlock(*src_pixel_format);
    const bool delegate_to_gpu = src.width > 512 && src.height > 512 && bytes_per_pixel <= 8 &&
                                 src.format != regs.dst.format;

    auto srcX = args.src_x0;
    auto srcY = args.src_y0;
    if (args.sample_mode.origin == Origin::Corner) {
        srcX -= (args.du_dx >> 33) << 32;
        srcY -= (args.dv_dy >> 33) << 32;
    }

    Config config{
        .operation = regs.operation,
        .filter = args.sample_mode.filter,
        .must_accelerate =
            args.du_dx != null_derivative || args.dv_dy != null_derivative || delegate_to_gpu,
        .dst_x0 = args.dst_x0,
        .dst_y0 = args.dst_y0,
        .dst_x1 = args.dst_x0 + args.dst_width,
        .dst_y1 = args.dst_y0 + args.dst_height,
        .src_x0 = static_cast<s32>(srcX >> 32),
        .src_y0 = static_cast<s32>(srcY >> 32),
        .src_x1 = static_cast<s32>((srcX + args.du_dx * args.dst_width) >> 32),
        .src_y1 = static_cast<s32>((srcY + args.dv_dy * args.dst_height) >> 32),
    };

    const auto need_align_to_pitch =
        src.linear == Tegra::Engines::Fermi2D::MemoryLayout::Pitch &&
        static_cast<s32>(src.width) == config.src_x1 &&
        config.src_x1 > static_cast<s32>(src.pitch / bytes_per_pixel) && config.src_x0 > 0;
    if (need_align_to_pitch) {
        auto address = src.Address() + config.src_x0 * bytes_per_pixel;
        src.addr_upper = static_cast<u32>(address >> 32);
        src.addr_lower = static_cast<u32>(address);
        src.width -= config.src_x0;
        config.src_x1 -= config.src_x0;
        config.src_x0 = 0;
    }

    if (!rasterizer->AccelerateSurfaceCopy(src, regs.dst, config) && !CopyPiece(src, config)) {
        VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::SwBlitFallback);
        sw_blitter->Blit(src, regs.dst, config); // false: refused (sw_blit_refused, logged there)
    }
}

namespace {
/// Where the rectangle's bytes lie in the surface: offset and size, if they are one piece of it (the runs the software blitter writes).
std::optional<std::pair<u32, u32>> OnePiece(const Fermi2D::Surface& surface, u32 bytes_per_pixel, u32 x, u32 y, u32 width, u32 height, bool native) {
    VideoCommon::StoreRect::Runs runs;
    u64 size = 0;
    if (surface.linear == Fermi2D::MemoryLayout::BlockLinear) {
        if (!HasRuns(bytes_per_pixel, surface.width, x, width)) return std::nullopt;
        size = CalculateSize(true, bytes_per_pixel, surface.width, surface.height, surface.depth, surface.block_height, surface.block_depth);
        SwizzledRuns(runs, bytes_per_pixel, surface.width, surface.height, surface.depth, x, y, width, height, surface.block_height, surface.block_depth, native);
    } else {
        size = u64{surface.pitch} * surface.height;
        VideoCommon::StoreRect::Rows(runs, u64{surface.pitch} * y + u64{bytes_per_pixel} * x, surface.pitch, u64{width} * bytes_per_pixel, height, size);
    }
    if (runs.size() != 1 || runs.front().second != u64{width} * height * bytes_per_pixel || u64{runs.front().first} + runs.front().second > size) return std::nullopt;
    return runs.front();
}
} // Anonymous namespace

bool Fermi2D::CopyPiece(const Surface& src, const Config& config) {
    constexpr u64 RowPiece = 16; // So many bytes of a row follow each other in a tiled surface. More rows or longer ones lie in another order there.
    const Surface& dst = regs.dst;
    const s64 width = s64{config.src_x1} - config.src_x0, height = s64{config.src_y1} - config.src_y0;
    // The software blitter moves the bytes as they are only in this case. Everything else converts or scales, and stays with it.
    if (src.format != dst.format || config.src_x0 < 0 || config.src_y0 < 0 || config.dst_x0 < 0 || config.dst_y0 < 0 || width <= 0 || height <= 0 ||
        s64{config.dst_x1} - config.dst_x0 != width || s64{config.dst_y1} - config.dst_y0 != height) return false;
    const u32 bytes_per_pixel = BytesPerBlock(PixelFormatFromRenderTargetFormat(src.format));
    const bool pitch = src.linear == MemoryLayout::Pitch && dst.linear == MemoryLayout::Pitch;
    if (!std::has_single_bit(bytes_per_pixel) || (!pitch && (height != 1 || static_cast<u64>(width) * bytes_per_pixel > RowPiece))) return false;
    const bool native = memory_manager.NativeOrder();
    const auto from = OnePiece(src, bytes_per_pixel, config.src_x0, config.src_y0, static_cast<u32>(width), static_cast<u32>(height), native);
    const auto to = from ? OnePiece(dst, bytes_per_pixel, config.dst_x0, config.dst_y0, static_cast<u32>(width), static_cast<u32>(height), native) : std::nullopt;
    return to && rasterizer->AccessAccelerateDMA().BufferCopyInPlace(src.Address() + from->first, dst.Address() + to->first, from->second);
}

} // namespace Tegra::Engines
