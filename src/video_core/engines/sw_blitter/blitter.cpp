// SPDX-FileCopyrightText: Copyright 2022 yuzu Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <mutex>
#include <vector>

#include "common/logging.h"
#include "common/scope_exit.h"
#include "common/scratch_buffer.h"
#include "video_core/nx2_coh_ingress.h"
#include "video_core/engines/maxwell_dma.h"
#include "video_core/rasterizer_interface.h"
#include "video_core/engines/sw_blitter/blitter.h"
#include "video_core/engines/sw_blitter/converter.h"
#include "video_core/guest_memory.h"
#include "video_core/memory_manager.h"
#include "video_core/nx2_store_rect.h"
#include "video_core/nx2_perf_counters.h"
#include "video_core/surface.h"
#include "video_core/textures/decoders.h"

namespace Tegra {
class MemoryManager;
}

using VideoCore::Surface::BytesPerBlock;
using VideoCore::Surface::TryPixelFormatFromRenderTargetFormat;

namespace Tegra::Engines::Blitter {

using namespace Texture;

namespace {

constexpr size_t ir_components = 4;

void NearestNeighbor(std::span<const u8> input, std::span<u8> output, u32 src_width, u32 src_height,
                     u32 dst_width, u32 dst_height, size_t bpp) {
    const size_t dx_du = std::llround((static_cast<f64>(src_width) / dst_width) * (1ULL << 32));
    const size_t dy_dv = std::llround((static_cast<f64>(src_height) / dst_height) * (1ULL << 32));
    size_t src_y = 0;
    for (u32 y = 0; y < dst_height; y++) {
        size_t src_x = 0;
        for (u32 x = 0; x < dst_width; x++) {
            const size_t read_from = ((src_y * src_width + src_x) >> 32) * bpp;
            const size_t write_to = (y * dst_width + x) * bpp;

            std::memcpy(&output[write_to], &input[read_from], bpp);
            src_x += dx_du;
        }
        src_y += dy_dv;
    }
}

void NearestNeighborFast(std::span<const f32> input, std::span<f32> output, u32 src_width,
                         u32 src_height, u32 dst_width, u32 dst_height) {
    const size_t dx_du = std::llround((static_cast<f64>(src_width) / dst_width) * (1ULL << 32));
    const size_t dy_dv = std::llround((static_cast<f64>(src_height) / dst_height) * (1ULL << 32));
    size_t src_y = 0;
    for (u32 y = 0; y < dst_height; y++) {
        size_t src_x = 0;
        for (u32 x = 0; x < dst_width; x++) {
            const size_t read_from = ((src_y * src_width + src_x) >> 32) * ir_components;
            const size_t write_to = (y * dst_width + x) * ir_components;

            std::memcpy(&output[write_to], &input[read_from], sizeof(f32) * ir_components);
            src_x += dx_du;
        }
        src_y += dy_dv;
    }
}

void Bilinear(std::span<const f32> input, std::span<f32> output, size_t src_width,
              size_t src_height, size_t dst_width, size_t dst_height) {
    const auto bilinear_sample = [](std::span<const f32> x0_y0, std::span<const f32> x1_y0,
                                    std::span<const f32> x0_y1, std::span<const f32> x1_y1,
                                    f32 weight_x, f32 weight_y) {
        std::array<f32, ir_components> result{};
        for (size_t i = 0; i < ir_components; i++) {
            const f32 a = std::lerp(x0_y0[i], x1_y0[i], weight_x);
            const f32 b = std::lerp(x0_y1[i], x1_y1[i], weight_x);
            result[i] = std::lerp(a, b, weight_y);
        }
        return result;
    };
    const f32 dx_du =
        dst_width > 1 ? static_cast<f32>(src_width - 1) / static_cast<f32>(dst_width - 1) : 0.f;
    const f32 dy_dv =
        dst_height > 1 ? static_cast<f32>(src_height - 1) / static_cast<f32>(dst_height - 1) : 0.f;
    for (u32 y = 0; y < dst_height; y++) {
        for (u32 x = 0; x < dst_width; x++) {
            const f32 x_low = std::floor(static_cast<f32>(x) * dx_du);
            const f32 y_low = std::floor(static_cast<f32>(y) * dy_dv);
            const f32 x_high = std::ceil(static_cast<f32>(x) * dx_du);
            const f32 y_high = std::ceil(static_cast<f32>(y) * dy_dv);
            const f32 weight_x = (static_cast<f32>(x) * dx_du) - x_low;
            const f32 weight_y = (static_cast<f32>(y) * dy_dv) - y_low;

            const auto read_src = [&](f32 in_x, f32 in_y) {
                const size_t read_from =
                    ((static_cast<size_t>(in_x) * src_width + static_cast<size_t>(in_y)) >> 32) *
                    ir_components;
                return std::span<const f32>(&input[read_from], ir_components);
            };

            auto x0_y0 = read_src(x_low, y_low);
            auto x1_y0 = read_src(x_high, y_low);
            auto x0_y1 = read_src(x_low, y_high);
            auto x1_y1 = read_src(x_high, y_high);

            const auto result = bilinear_sample(x0_y0, x1_y0, x0_y1, x1_y1, weight_x, weight_y);

            const size_t write_to = (y * dst_width + x) * ir_components;

            std::memcpy(&output[write_to], &result, sizeof(f32) * ir_components);
        }
    }
}

template <bool unpack>
void ProcessPitchLinear(std::span<const u8> input, std::span<u8> output, size_t extent_x,
                        size_t extent_y, u32 pitch, u32 x0, u32 y0, size_t bpp) {
    const size_t base_offset = x0 * bpp;
    const size_t copy_size = extent_x * bpp;
    for (size_t y = 0; y < extent_y; y++) {
        const size_t first_offset = (y + y0) * pitch + base_offset;
        const size_t second_offset = y * extent_x * bpp;
        Tegra::Texture::CopyInside(output, unpack ? first_offset : second_offset, input, unpack ? second_offset : first_offset, copy_size);
    }
}

} // namespace

struct SoftwareBlitEngine::BlitEngineImpl {
    Common::ScratchBuffer<u8> tmp_buffer;
    std::vector<u8> order_buffer; ///< Coh::Ingress: a Maxwell source's bytes, read before its walk
    Common::ScratchBuffer<u8> src_buffer;
    Common::ScratchBuffer<u8> dst_buffer;
    Common::ScratchBuffer<f32> intermediate_src;
    Common::ScratchBuffer<f32> intermediate_dst;
    ConverterFactory converter_factory;
    std::chrono::steady_clock::time_point last_large{}; ///< Last blit that used > 8 MiB
    std::mutex scratch_mutex; ///< Blit vs TickFrame (frame end), which may be another thread
};

namespace {
constexpr size_t BlitKeepBytes = size_t{8} << 20;
std::mutex engines_mutex;
std::vector<SoftwareBlitEngine*> engines; ///< Live engines, for TickFrame
} // namespace

SoftwareBlitEngine::SoftwareBlitEngine(MemoryManager& memory_manager_)
    : memory_manager{memory_manager_} {
    impl = std::make_unique<BlitEngineImpl>();
    std::scoped_lock lock{engines_mutex};
    engines.push_back(this);
}

SoftwareBlitEngine::~SoftwareBlitEngine() {
    std::scoped_lock lock{engines_mutex};
    std::erase(engines, this);
}

void SoftwareBlitEngine::TickFrame() {
    // Scratch over 8 MiB is kept while blits that large come less than a second apart, so they
    // do not map it again per blit, and freed a second after the last one (MKW held 2 x 64 MiB
    // for the whole session). An engine blitting right now is left for the next frame.
    const auto now = std::chrono::steady_clock::now();
    std::scoped_lock lock{engines_mutex};
    for (SoftwareBlitEngine* const engine : engines) {
        BlitEngineImpl& impl = *engine->impl;
        std::unique_lock scratch_lock{impl.scratch_mutex, std::try_to_lock};
        if (!scratch_lock || now - impl.last_large < std::chrono::seconds{1}) {
            continue;
        }
        const auto trim = [](auto& buffer) {
            if (buffer.capacity() * sizeof(*buffer.data()) > BlitKeepBytes) {
                buffer.release();
            }
        };
        trim(impl.tmp_buffer);
        trim(impl.src_buffer);
        trim(impl.dst_buffer);
        trim(impl.intermediate_src);
        trim(impl.intermediate_dst);
    }
}

bool SoftwareBlitEngine::Blit(Fermi2D::Surface& src, Fermi2D::Surface& dst,
                              Fermi2D::Config& config, VideoCore::RasterizerInterface* rasterizer) {
    // A blit that used scratch over 8 MiB stamps last_large; TickFrame frees that scratch a
    // second after the last such blit. Each blit resizes what it uses, so the sizes are reset
    // here: they show only the next blit's use. Declared after the lock and before the guest
    // memory views below, so it runs after they wrote tmp_buffer back, still under the lock.
    std::scoped_lock scratch_lock{impl->scratch_mutex};
    SCOPE_EXIT {
        bool used_large = false;
        const auto note = [&used_large](auto& buffer) {
            used_large |= buffer.size() * sizeof(*buffer.data()) > BlitKeepBytes;
            buffer.resize_destructive(0);
        };
        note(impl->tmp_buffer);
        note(impl->src_buffer);
        note(impl->dst_buffer);
        note(impl->intermediate_src);
        note(impl->intermediate_dst);
        if (used_large) {
            impl->last_large = std::chrono::steady_clock::now();
        }
    };
    const auto get_surface_size = [](Fermi2D::Surface& surface, u32 bytes_per_pixel) {
        if (surface.linear == Fermi2D::MemoryLayout::BlockLinear) {
            return CalculateSize(true, bytes_per_pixel, surface.width, surface.height,
                                 surface.depth, surface.block_height, surface.block_depth);
        }
        return static_cast<size_t>(surface.pitch * surface.height);
    };

    const u32 src_extent_x = config.src_x1 - config.src_x0;
    const u32 src_extent_y = config.src_y1 - config.src_y0;

    const u32 dst_extent_x = config.dst_x1 - config.dst_x0;
    const u32 dst_extent_y = config.dst_y1 - config.dst_y0;
    // The byte sizes below drive this copy's row arithmetic, the destination's its writes: a
    // guessed four bytes per pixel for an undecodable format writes past the bounded spans. The
    // copy is refused instead (counted; the first few formats logged).
    const auto src_pixel_format = TryPixelFormatFromRenderTargetFormat(src.format);
    const auto dst_pixel_format = TryPixelFormatFromRenderTargetFormat(dst.format);
    if (!src_pixel_format || !dst_pixel_format) [[unlikely]] {
        VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::SwBlitRefused);
        static std::atomic<u32> logged{};
        if (logged.fetch_add(1, std::memory_order_relaxed) < 8) {
            LOG_ERROR(HW_GPU, "Software blit refused: undecodable {} format {:#x}",
                      src_pixel_format ? "destination" : "source",
                      static_cast<u32>(src_pixel_format ? dst.format : src.format));
        }
        return false;
    }
    const auto src_bytes_per_pixel = BytesPerBlock(*src_pixel_format);
    const auto dst_bytes_per_pixel = BytesPerBlock(*dst_pixel_format);
    const size_t src_size = get_surface_size(src, src_bytes_per_pixel);

    Tegra::Memory::GpuGuestMemory<u8, Tegra::Memory::GuestMemoryFlags::SafeRead> tmp_buffer(
        memory_manager, src.Address(), src_size, &impl->tmp_buffer);

    const size_t src_copy_size = src_extent_x * src_extent_y * src_bytes_per_pixel;
    const size_t dst_copy_size = dst_extent_x * dst_extent_y * dst_bytes_per_pixel;

    impl->src_buffer.resize_destructive(src_copy_size);

    const bool no_passthrough =
        src.format != dst.format || src_extent_x != dst_extent_x || src_extent_y != dst_extent_y;

    const auto conversion_phase_same_format = [&]() {
        NearestNeighbor(impl->src_buffer, impl->dst_buffer, src_extent_x, src_extent_y,
                        dst_extent_x, dst_extent_y, dst_bytes_per_pixel);
    };

    const auto conversion_phase_ir = [&]() {
        auto* input_converter = impl->converter_factory.GetFormatConverter(src.format);
        impl->intermediate_src.resize_destructive((src_copy_size / src_bytes_per_pixel) *
                                                  ir_components);
        impl->intermediate_dst.resize_destructive((dst_copy_size / dst_bytes_per_pixel) *
                                                  ir_components);
        input_converter->ConvertTo(impl->src_buffer, impl->intermediate_src);

        if (config.filter != Fermi2D::Filter::Bilinear) {
            NearestNeighborFast(impl->intermediate_src, impl->intermediate_dst, src_extent_x,
                                src_extent_y, dst_extent_x, dst_extent_y);
        } else {
            Bilinear(impl->intermediate_src, impl->intermediate_dst, src_extent_x, src_extent_y,
                     dst_extent_x, dst_extent_y);
        }

        auto* output_converter = impl->converter_factory.GetFormatConverter(dst.format);
        output_converter->ConvertFrom(impl->intermediate_dst, impl->dst_buffer);
    };

    // Do actual Blit

    impl->dst_buffer.resize_destructive(dst_copy_size);
    if (src.linear == Fermi2D::MemoryLayout::BlockLinear) {
        // Coh::Ingress: a Maxwell source only if every live image over it is and, its bytes read,
        // the verdict of a load says so (read, fence, walk).
        bool src_maxwell =
            VideoCommon::Coh::Ingress::active && rasterizer &&
            VideoCommon::Coh::Ingress::maxwell_images.load(std::memory_order_relaxed) &&
            rasterizer->AccessAccelerateDMA().MaxwellOrderAt(src.Address(), src_size);
        std::span<const u8> source = tmp_buffer;
        if (src_maxwell) [[unlikely]] { // the span may be live memory: copy, then walk
            impl->order_buffer.assign(source.begin(), source.end());
            source = impl->order_buffer;
            src_maxwell = VideoCommon::Coh::Ingress::ContentMaxwell(
                memory_manager, src.Address(), src_size, src_bytes_per_pixel, src.width, src.height,
                src.depth, src.block_height, src.block_depth, impl->order_buffer);
        }
        UnswizzleSubrect(impl->src_buffer, source, src_bytes_per_pixel, src.width, src.height,
                         src.depth, config.src_x0, config.src_y0, src_extent_x, src_extent_y,
                         src.block_height, src.block_depth, src_extent_x * src_bytes_per_pixel,
                         memory_manager.UsesNativeTiling() && !src_maxwell);
    } else {
        ProcessPitchLinear<false>(tmp_buffer, impl->src_buffer, src_extent_x, src_extent_y,
                                  src.pitch, config.src_x0, config.src_y0, src_bytes_per_pixel);
    }

    // Conversion Phase
    if (no_passthrough) {
        if (src.format != dst.format || config.filter == Fermi2D::Filter::Bilinear) {
            conversion_phase_ir();
        } else {
            conversion_phase_same_format();
        }
    } else {
        impl->dst_buffer.swap(impl->src_buffer);
    }

    const size_t dst_size = get_surface_size(dst, dst_bytes_per_pixel);
    // Coh::Ingress: Maxwell when every live image over the destination is; a native write
    // marks its destination before the bytes.
    bool maxwell = false;
    bool late = false;
    SCOPE_EXIT { // after `tmp_buffer2` wrote: pages the write gave memory
        if (late) [[unlikely]] (void)VideoCommon::Coh::Ingress::MarkGpu(memory_manager, dst.Address(), dst_size);
    };
    if (VideoCommon::Coh::Ingress::active && dst.linear == Fermi2D::MemoryLayout::BlockLinear)
        [[unlikely]] {
        maxwell = rasterizer && VideoCommon::Coh::Ingress::maxwell_images.load(std::memory_order_relaxed) &&
                  rasterizer->AccessAccelerateDMA().MaxwellOrderAt(dst.Address(), dst_size);
        if (!maxwell) late = VideoCommon::Coh::Ingress::MarkGpu(memory_manager, dst.Address(), dst_size);
#ifdef NX2_COH_DIAG
        if (maxwell) VideoCommon::Coh::Ingress::NoteMaxwellWrite(memory_manager, dst.Address(), dst_size);
#endif
    }
    const bool tiled = dst.linear == Fermi2D::MemoryLayout::BlockLinear;
    const bool native = memory_manager.UsesNativeTiling() && !maxwell;
    VideoCommon::StoreRect::Store<Tegra::Memory::GuestMemoryFlags::SafeReadWrite>(
        memory_manager, dst.Address(), dst_size, tiled ? HasRuns(dst_bytes_per_pixel, dst.width, config.dst_x0, dst_extent_x) : std::has_single_bit(dst_bytes_per_pixel), impl->tmp_buffer,
        [&](VideoCommon::StoreRect::Runs& runs) {
            if (tiled) {
                SwizzledRuns(runs, dst_bytes_per_pixel, dst.width, dst.height, dst.depth, config.dst_x0, config.dst_y0, dst_extent_x,
                             dst_extent_y, dst.block_height, dst.block_depth, native);
            } else {
                VideoCommon::StoreRect::Rows(runs, u64{dst.pitch} * config.dst_y0 + u64{dst_bytes_per_pixel} * config.dst_x0, dst.pitch,
                                             u64{dst_extent_x} * dst_bytes_per_pixel, dst_extent_y, dst_size);
            }
        },
        [&](std::span<u8> surface) {
            if (tiled) {
                SwizzleSubrect(surface, impl->dst_buffer, dst_bytes_per_pixel, dst.width, dst.height, dst.depth, config.dst_x0,
                               config.dst_y0, dst_extent_x, dst_extent_y, dst.block_height, dst.block_depth,
                               dst_extent_x * dst_bytes_per_pixel, native);
            } else {
                ProcessPitchLinear<true>(impl->dst_buffer, surface, dst_extent_x, dst_extent_y, dst.pitch, config.dst_x0, config.dst_y0,
                                         static_cast<size_t>(dst_bytes_per_pixel));
            }
        });
    return true;
}

} // namespace Tegra::Engines::Blitter
