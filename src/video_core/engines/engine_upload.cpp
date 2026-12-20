// SPDX-FileCopyrightText: Copyright 2025 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2019 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <cstring>

#include "common/algorithm.h"
#include "common/alignment.h"
#include "common/assert.h"
#include "common/scope_exit.h"
#include "video_core/draw_prep.h"
#include "video_core/engines/engine_upload.h"
#include "video_core/guest_memory.h"
#include "video_core/memory_manager.h"
#include "video_core/nx2_coh_ingress.h"
#include "video_core/engines/maxwell_dma.h"
#include "video_core/rasterizer_interface.h"
#include "video_core/textures/decoders.h"
#ifdef NX2_COH_DIAG
#include "video_core/nx2_l5_diag.h"
#endif

namespace Tegra::Engines::Upload {

State::State(MemoryManager& memory_manager_, Registers& regs_)
    : regs{regs_}, memory_manager{memory_manager_} {}

State::~State() = default;

void State::BindRasterizer(VideoCore::RasterizerInterface* rasterizer_) {
    rasterizer = rasterizer_;
}

void State::ProcessExec(const bool is_linear_) {
    write_offset = 0;
    flushed_offset = 0;
    copy_size = regs.line_length_in * regs.line_count;
    inner_buffer.resize_destructive(copy_size);
    is_linear = is_linear_;
}

void State::ProcessData(const u32 data, const bool is_last_call) {
    const u32 sub_copy_size = (std::min)(4U, copy_size - write_offset);
    std::memcpy(&inner_buffer[write_offset], &data, sub_copy_size);
    write_offset += sub_copy_size;
    if (!is_last_call) {
        return;
    }
    if (native_partial && is_linear && regs.line_count == 1) {
        if (!defer_partial) {
            FlushPartial();
        }
        return;
    }
#ifdef NX2_COH_DIAG
    // Non-partial paths consume the entire scratch buffer, not only the written prefix.
    VideoCommon::L5::SinglePayload(regs.dest.Address(), write_offset,
                                   u64{regs.line_length_in} * regs.line_count);
#endif
    ProcessData(inner_buffer);
}

void State::FlushPartial() {
    if (!native_partial || !is_linear || regs.line_count != 1) {
        return;
    }
    const u32 count = write_offset - flushed_offset;
    if (count == 0) {
        return;
    }
    const GPUVAddr address = regs.dest.Address() + flushed_offset;
    const u8* const words = inner_buffer.data() + flushed_offset;
    if (memory_manager.IsContinuousRange(address, count)) {
        rasterizer->AccelerateInlineToMemory(address, count, std::span<const u8>{words, count});
    } else {
        // One inline write takes one run of device memory: split at the 4 KiB pages.
        for (u32 done = 0; done < count;) {
            const u32 chunk = (std::min)(count - done,
                static_cast<u32>(Common::AlignUp(address + done + 1, 4096) - (address + done)));
            rasterizer->AccelerateInlineToMemory(address + done, chunk,
                                                 std::span<const u8>{words + done, chunk});
            done += chunk;
        }
    }
    flushed_offset = write_offset;
}

void State::ProcessData(const u32* data, size_t num_data) {
#ifdef NX2_COH_DIAG
    if (VideoCommon::L5::path) {
        using namespace VideoCommon::L5;
        Note(Bulk, regs.dest.Address(), num_data * sizeof(u32), copy_size);
        if (write_offset > flushed_offset) {
            Note(PartialPending, regs.dest.Address(), write_offset, flushed_offset);
            if (!(native_partial && is_linear && regs.line_count == 1)) {
                Note(UnsatisfiedPrefix, regs.dest.Address(), write_offset, flushed_offset);
            }
        }
    }
#endif
    if (native_partial && is_linear && regs.line_count == 1) {
        FlushPartial();
        const auto count = std::min<size_t>(num_data * sizeof(u32), copy_size - write_offset);
#ifdef NX2_COH_DIAG
        VideoCommon::L5::InlineRange(memory_manager, regs.dest.Address() + write_offset, count);
#endif
        if (count) {
            rasterizer->AccelerateInlineToMemory(regs.dest.Address() + write_offset, count,
                std::span<const u8>{reinterpret_cast<const u8*>(data), count});
            write_offset += static_cast<u32>(count);
            flushed_offset = write_offset;
        }
        return;
    }
    std::span<const u8> read_buffer(reinterpret_cast<const u8*>(data), num_data * sizeof(u32));
#ifdef NX2_COH_DIAG
    if (read_buffer.size() < u64{regs.line_length_in} * regs.line_count) {
        VideoCommon::L5::Note(VideoCommon::L5::ShortPayload, regs.dest.Address(),
                              read_buffer.size(), u64{regs.line_length_in} * regs.line_count);
    }
#endif
    ProcessData(read_buffer);
}

void State::ProcessData(std::span<const u8> read_buffer) {
    const GPUVAddr address{regs.dest.Address()};
    if (is_linear) {
        for (size_t line = 0; line < regs.line_count; ++line) {
            const GPUVAddr dest_line = address + line * regs.dest.pitch;
#ifdef NX2_COH_DIAG
            VideoCommon::L5::InlineRange(memory_manager, dest_line, regs.line_length_in);
#endif
            std::span<const u8> buffer(read_buffer.data() + line * regs.line_length_in,
                                       regs.line_length_in);
            rasterizer->AccelerateInlineToMemory(dest_line, regs.line_length_in, buffer);
        }
    } else if (auto* const prep = rasterizer->AsPrep()) {
        // Draw prep: the back writes it at its place in the order.
        prep->UploadBlockLinear(regs, read_buffer);
    } else {
        WriteBlockLinear(memory_manager, regs, read_buffer, tmp_buffer,
                         MaxwellOrderAt(*rasterizer, regs));
    }
}

namespace {
u32 BlockLinearBppShift(const Registers& regs) {
    return Common::FoldRight(
        4U, [](u32 x, u32 y) { return (std::min)(x, static_cast<u32>(std::countr_zero(y))); },
        regs.dest.width, regs.line_length_in, regs.dest.x,
        static_cast<u32>(regs.dest.Address()));
}
} // Anonymous namespace

bool State::MaxwellOrderAt(VideoCore::RasterizerInterface& rasterizer, const Registers& regs) {
    return VideoCommon::Coh::Ingress::active &&
           VideoCommon::Coh::Ingress::maxwell_images.load(std::memory_order_relaxed) &&
           rasterizer.AccessAccelerateDMA().MaxwellOrderAt(regs.dest.Address(), BlockLinearSize(regs));
}

std::size_t State::BlockLinearSize(const Registers& regs) {
    const u32 bpp_shift = BlockLinearBppShift(regs);
    return Tegra::Texture::CalculateSize(true, 1U << bpp_shift, regs.dest.width >> bpp_shift,
                                         regs.dest.height, regs.dest.depth,
                                         regs.dest.BlockHeight(), regs.dest.BlockDepth());
}

void State::WriteBlockLinear(MemoryManager& memory_manager, const Registers& regs,
                             std::span<const u8> read_buffer,
                             Common::ScratchBuffer<u8>& tmp_buffer, bool maxwell) {
    const GPUVAddr address{regs.dest.Address()};
    u32 width = regs.dest.width;
    u32 x_elements = regs.line_length_in;
    u32 x_offset = regs.dest.x;
    const u32 bpp_shift = BlockLinearBppShift(regs);
    width >>= bpp_shift;
    x_elements >>= bpp_shift;
    x_offset >>= bpp_shift;
    const u32 bytes_per_pixel = 1U << bpp_shift;
    const std::size_t dst_size = BlockLinearSize(regs);
    // Coh::Ingress: Maxwell when every live image over the destination is (the caller asked
    // the texture cache); a native write marks its destination before the bytes.
    bool late = false;
    SCOPE_EXIT { // after `tmp` wrote: pages the write gave memory (Nx2BackSparseWrite)
        if (late) [[unlikely]] (void)VideoCommon::Coh::Ingress::MarkGpu(memory_manager, address, dst_size);
    };
    if (VideoCommon::Coh::Ingress::active && !maxwell) [[unlikely]] {
        late = VideoCommon::Coh::Ingress::MarkGpu(memory_manager, address, dst_size);
    }

    Tegra::Memory::GpuGuestMemoryScoped<u8, Tegra::Memory::GuestMemoryFlags::SafeReadCachedWrite>
        tmp(memory_manager, address, dst_size, &tmp_buffer);

    Tegra::Texture::SwizzleSubrect(tmp, read_buffer, bytes_per_pixel, width, regs.dest.height,
                                   regs.dest.depth, x_offset, regs.dest.y, x_elements,
                                   regs.line_count, regs.dest.BlockHeight(), regs.dest.BlockDepth(),
                                   regs.line_length_in, memory_manager.UsesNativeTiling() && !maxwell);
}

} // namespace Tegra::Engines::Upload
