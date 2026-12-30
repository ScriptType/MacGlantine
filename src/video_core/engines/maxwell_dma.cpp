// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2018 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <cstdlib>
#include "common/algorithm.h"
#include "common/assert.h"
#include "common/logging.h"
#include "common/nx2_direct_hook.h"
#include "video_core/nx2_held_done.h"
#include <ranges>
#include "common/scope_exit.h"
#include "common/settings.h"
#include "core/core.h"
#include "video_core/engines/maxwell_3d.h"
#include "video_core/draw_prep.h"
#include "video_core/engines/maxwell_dma.h"
#include "video_core/guest_memory.h"
#include "video_core/memory_manager.h"
#include "video_core/nx2_store_rect.h"
#include "video_core/nx2_coh_ingress.h"
#include "video_core/nx2_bind_diag.h"
#include "video_core/nx2_prov.h"
#include "video_core/renderer_base.h"
#include "video_core/textures/decoders.h"

namespace Tegra::Engines {

using namespace Texture;

MaxwellDMA::MaxwellDMA(MemoryManager& memory_manager_)
    : memory_manager{memory_manager_}
{
    execution_mask.reset();
    execution_mask[offsetof(Regs, launch_dma) / sizeof(u32)] = true;
}

MaxwellDMA::~MaxwellDMA() = default;

void MaxwellDMA::BindRasterizer(VideoCore::RasterizerInterface* rasterizer_) {
    rasterizer = rasterizer_;
}

void MaxwellDMA::ConsumeSinkImpl(Core::System& system) {
    for (auto [method, value] : method_sink) {
        regs.reg_array[method] = value;
    }
    method_sink.clear();
}

void MaxwellDMA::CallMethod(Core::System& system, u32 method, u32 method_argument, bool is_last_call) {
    if (method >= NUM_REGS) {
        // Ampere copy (Switch 2) can use methods past this register file; don't write past it.
        VideoCommon::Nx2Diag::NoteKey(
            VideoCommon::Nx2Diag::Counter::DmaMethodDropped, method,
            [&] { return fmt::format("{:#x}", method); },
            [&] {
                return fmt::format("DMA method {:#x} past the register file ignored (arg {:#x})",
                                   method, method_argument);
            });
        return;
    }

    regs.reg_array[method] = method_argument;

    if (method == offsetof(Regs, launch_dma) / sizeof(u32)) {
        Launch();
    }
}

void MaxwellDMA::CallMultiMethod(Core::System& system, u32 method, const u32* base_start, u32 amount, u32 methods_pending) {
    for (u32 i = 0; i < amount; ++i) {
        CallMethod(system, method, base_start[i], methods_pending - i <= 1);
    }
}

bool MaxwellDMA::AdmitRead(GPUVAddr address, u64 size) {
    if (!Common::Nx2Direct::g_pending_writes.load(std::memory_order_relaxed) || !size) [[likely]] {
        return true;
    }
    // As in DMACopy's fallback, holes need no wait but later mapped runs still do.
    auto& accelerate = rasterizer->AccessAccelerateDMA();
    for (const auto& [gpu, bytes] : memory_manager.GetSubmappedRange(address, size)) {
        const auto device = memory_manager.GpuToCpuAddress(gpu);
        if (!device || !accelerate.WaitForRead(*device, bytes)) [[unlikely]] {
            return false;
        }
    }
    return true;
}

void MaxwellDMA::Launch() {
    if (prep != nullptr) [[unlikely]] {
        // Draw prep: the copy runs on the back with these registers (a mirror engine).
        prep->DmaLaunch(*this);
        return;
    }
    LOG_TRACE(Render_OpenGL, "DMA copy {:#x} -> {:#x}", static_cast<GPUVAddr>(regs.offset_in), GPUVAddr(regs.offset_out));
    // TODO(Subv): Perform more research and implement all features of this engine.
    const LaunchDMA& launch = regs.launch_dma;
    if (VideoCommon::HeldWords::count.load(std::memory_order_relaxed) != 0) [[unlikely]] {
        // Source and target whole: pitch rows from the first to the last, a block linear surface by its size.
        const u64 unit = launch.remap_enable
                             ? u64{regs.remap_const.component_size_minus_one + 1} *
                                   ((std::max)(regs.remap_const.num_src_components_minus_one.Value(),
                                               regs.remap_const.num_dst_components_minus_one.Value()) + 1)
                             : 1;
        const u64 line = u64{regs.line_length_in} * unit;
        const u64 rows = launch.multi_line_enable ? std::max<u32>(regs.line_count, 1) : 1;
        const auto land = [&](GPUVAddr at, LaunchDMA::MemoryLayout layout, s64 pitch, const DMA::Parameters& params,
                              VideoCommon::GateDiag::Key key) {
            const s64 span = static_cast<s64>(rows - 1) * pitch;
            const u64 back = span < 0 ? static_cast<u64>(-span) : 0;
            const bool pitched = layout == LaunchDMA::MemoryLayout::PITCH || !launch.multi_line_enable;
            VideoCommon::LandHeldIn(*rasterizer, memory_manager, pitched ? at - back : at,
                                    pitched ? (span < 0 ? back : static_cast<u64>(span)) + line
                                            : Tegra::Texture::CalculateSize(
                                                  true, static_cast<u32>(unit), params.width, params.height,
                                                  params.depth, params.block_size.height, params.block_size.depth),
                                    key);
        };
        land(regs.offset_in, launch.src_memory_layout, regs.pitch_in, regs.src_params,
             VideoCommon::GateDiag::Key::HeldWaitSource);
        land(regs.offset_out, launch.dst_memory_layout, regs.pitch_out, regs.dst_params,
             VideoCommon::GateDiag::Key::HeldWaitTarget);
    }
    if (VideoCommon::g_prep_check_writes) [[unlikely]] {
        // Draw-prep verify (the census formula): the destination rows, a block linear one as
        // its packed bytes from the start (approximate).
        const u64 rows = launch.multi_line_enable ? std::max<u32>(regs.line_count, 1) : 1;
        const u64 line_bytes =
            launch.remap_enable ? u64{regs.line_length_in} *
                                      (regs.remap_const.component_size_minus_one + 1) *
                                      (regs.remap_const.num_dst_components_minus_one + 1)
                                : u64{regs.line_length_in};
        const bool dst_pitch = launch.dst_memory_layout == LaunchDMA::MemoryLayout::PITCH;
        // The pitch is signed (as PrepChannel::DmaLaunch predicts it).
        const s64 span = dst_pitch ? static_cast<s64>(rows - 1) * s64{regs.pitch_out} : 0;
        const u64 bytes = !dst_pitch ? rows * line_bytes
                          : span >= 0 ? static_cast<u64>(span) + line_bytes
                                      : static_cast<u64>(-span) + line_bytes;
        VideoCommon::PrepBackWrite(VideoCommon::PrepWrite::Dma,
                                   GPUVAddr(regs.offset_out) - (span < 0 ? static_cast<u64>(-span) : 0),
                                   bytes);
    }
    if (VideoCommon::Prov::On()) {
        // A pitch destination's rows are explicit-copy writes (not the padding between them);
        // past MaxRows padded rows, the bounding range is only a candidate (kind 0).
        constexpr u64 MaxRows = 256;
        const bool dst_pitch = launch.dst_memory_layout == LaunchDMA::MemoryLayout::PITCH;
        const u64 rows = launch.multi_line_enable ? std::max<u32>(regs.line_count, 1) : 1;
        const bool packed = rows == 1 || regs.pitch_out == regs.line_length_in;
        const u64 lines = packed ? 1 : rows;
        const u64 line_length = packed ? rows * regs.line_length_in : regs.line_length_in;
        const auto& origin = VideoCommon::Prov::CurrentOrigin();
        const u64 seq = VideoCommon::Prov::Write(
            "cpy", fmt::format(R"("t":"dma","src":"{:x}","dst":"{:x}","len":{},"lines":{},)"
                               R"("pin":{},"pout":{},"ml":{},"sp":{},"dp":{},"remap":{},)"
                               R"("sub":{},"pbe":{},"mac":{})",
                               GPUVAddr(regs.offset_in), GPUVAddr(regs.offset_out),
                               regs.line_length_in, regs.line_count, regs.pitch_in, regs.pitch_out,
                               launch.multi_line_enable.Value(),
                               launch.src_memory_layout == LaunchDMA::MemoryLayout::PITCH ? 1 : 0,
                               dst_pitch ? 1 : 0, launch.remap_enable.Value(), origin.sub,
                               origin.pbe, origin.mac));
        if (dst_pitch && !launch.remap_enable && lines <= MaxRows) {
            for (u64 line = 0; line < lines; ++line) {
                if (const auto daddr = memory_manager.GpuToCpuAddress(
                        GPUVAddr(regs.offset_out) + line * regs.pitch_out)) {
                    VideoCommon::Prov::NoteWrite(*daddr, line_length, 1, seq);
                }
            }
        } else if (dst_pitch && !launch.remap_enable) {
            if (const auto daddr = memory_manager.GpuToCpuAddress(regs.offset_out)) {
                VideoCommon::Prov::NoteWrite(
                    *daddr, (lines - 1) * regs.pitch_out + regs.line_length_in, 0, seq);
            }
        }
    }
    ASSERT(launch.interrupt_type == LaunchDMA::InterruptType::NONE);

    if (launch.multi_line_enable) {
        const bool is_src_pitch = launch.src_memory_layout == LaunchDMA::MemoryLayout::PITCH;
        const bool is_dst_pitch = launch.dst_memory_layout == LaunchDMA::MemoryLayout::PITCH;
        if (!is_src_pitch && !is_dst_pitch) {
            if (!CopyBlockLinearToBlockLinear()) return;
        } else if (is_src_pitch && is_dst_pitch) {
            // Admit all rows before the first store, including a descending pitch.
            if (Common::Nx2Direct::g_pending_writes.load(std::memory_order_relaxed)) [[unlikely]] {
                if (s64{regs.pitch_in} == regs.line_length_in) {
                    if (!AdmitRead(regs.offset_in, u64{regs.line_count} * regs.line_length_in)) return;
                } else {
                    for (u32 line = 0; line < regs.line_count; ++line) {
                        if (!AdmitRead(regs.offset_in + static_cast<size_t>(line) * regs.pitch_in,
                                       regs.line_length_in)) return;
                    }
                }
            }
            memory_manager.CopyRows(regs.offset_out, regs.offset_in, regs.line_length_in,
                                    regs.line_count, s64{regs.pitch_out}, s64{regs.pitch_in});
        } else if (is_dst_pitch) {
            if (!CopyBlockLinearToPitch()) return;
        } else {
            if (!CopyPitchToBlockLinear()) return;
        }
    } else {
        // TODO: allow multisized components.
        auto& accelerate = rasterizer->AccessAccelerateDMA();
        const bool is_const_a_dst = regs.remap_const.dst_x == RemapConst::Swizzle::CONST_A;
        if (regs.launch_dma.remap_enable != 0 && is_const_a_dst) {
            const u32 component_size = regs.remap_const.component_size_minus_one + 1;
            ASSERT(component_size == 1 || component_size == 2 || component_size == 4);
            if (component_size == 4 &&
                accelerate.BufferClearInPlace(regs.offset_out, regs.line_length_in,
                                              regs.remap_const.remap_consta_value)) {
                ReleaseSemaphore();
                return;
            }
            const bool buffer_cleared =
                component_size == 4 &&
                accelerate.BufferClear(regs.offset_out, regs.line_length_in,
                                       regs.remap_const.remap_consta_value);
            read_buffer.resize_destructive(regs.line_length_in * sizeof(u32));
            // count x component_size bytes go out: an 8- or 16-bit component repeats in each word.
            const u32 value = regs.remap_const.remap_consta_value;
            const u32 fill = component_size == 1   ? (value & 0xffU) * 0x01010101U
                             : component_size == 2 ? (value & 0xffffU) * 0x00010001U
                                                   : value;
            std::ranges::fill(std::span<u32>(reinterpret_cast<u32*>(read_buffer.data()), regs.line_length_in), fill);
            // Guest memory gets the fill too, and the caches that hold it hear of the write (the
            // texture cache's images over it; the buffer cache unless it cleared on the GPU).
            const size_t fill_size = static_cast<size_t>(regs.line_length_in) * component_size;
            if (buffer_cleared) {
                memory_manager.MirrorFill(regs.offset_out, read_buffer.data(), fill_size);
            } else {
                memory_manager.WriteBlock(regs.offset_out, read_buffer.data(), fill_size);
            }
        } else {
            const auto convert_linear_2_blocklinear_addr = [](u64 address) {
                return (address & ~0x1f0ULL) | ((address & 0x40) >> 2) | ((address & 0x10) << 1) |
                       ((address & 0x180) >> 1) | ((address & 0x20) << 3);
            };
            const auto src_kind = memory_manager.GetPageKind(regs.offset_in);
            const auto dst_kind = memory_manager.GetPageKind(regs.offset_out);
            const bool is_src_pitch = IsPitchKind(src_kind);
            const bool is_dst_pitch = IsPitchKind(dst_kind);
            if (!is_src_pitch && is_dst_pitch) {
                // The permutation changes bits 4..8 only. Cover each touched GOB
                // before creating any scoped write, including a partial first GOB.
                const GPUVAddr src = regs.offset_in;
                const GPUVAddr first = src & ~0x1ffULL;
                const GPUVAddr end = (src + regs.line_length_in + 511) & ~0x1ffULL;
                if (regs.line_length_in && !AdmitRead(first, end - first + (src & 15))) return;
                UNIMPLEMENTED_IF(regs.line_length_in % 16 != 0);
                UNIMPLEMENTED_IF(regs.offset_in % 16 != 0);
                UNIMPLEMENTED_IF(regs.offset_out % 16 != 0);
                read_buffer.resize_destructive(16);
                for (u32 offset = 0; offset < regs.line_length_in; offset += 16) {
                    const Tegra::Memory::GpuGuestMemory<u8, Tegra::Memory::GuestMemoryFlags::SafeRead>
                        source(memory_manager,
                               convert_linear_2_blocklinear_addr(regs.offset_in + offset), 16,
                               &read_buffer);
                    memory_manager.WriteBlock(regs.offset_out + offset, source.data(), 16);
                }
            } else if (is_src_pitch && !is_dst_pitch) {
                if (!AdmitRead(regs.offset_in, (u64{regs.line_length_in} + 15) & ~15ULL)) return;
                UNIMPLEMENTED_IF(regs.line_length_in % 16 != 0);
                UNIMPLEMENTED_IF(regs.offset_in % 16 != 0);
                UNIMPLEMENTED_IF(regs.offset_out % 16 != 0);
                // A software block-linear write: evidence over every GOB it reaches, again
                // after the writes for GOBs they gave memory (Nx2BackSparseWrite).
                const bool late = VideoCommon::Coh::Ingress::active &&
                                  MarkGobs(regs.offset_out, regs.line_length_in);
                read_buffer.resize_destructive(16);
                for (u32 offset = 0; offset < regs.line_length_in; offset += 16) {
                    const Tegra::Memory::GpuGuestMemory<u8, Tegra::Memory::GuestMemoryFlags::SafeRead>
                        source(memory_manager, regs.offset_in + offset, 16, &read_buffer);
                    memory_manager.WriteBlock(
                        convert_linear_2_blocklinear_addr(regs.offset_out + offset), source.data(), 16);
                }
                if (late) [[unlikely]] {
                    (void)MarkGobs(regs.offset_out, regs.line_length_in);
                }
            } else {
                const auto result = accelerate.BufferCopy(regs.offset_in, regs.offset_out,
                                                          regs.line_length_in);
                if (result == DMA::CopyResult::Cancelled) [[unlikely]] {
                    return;
                }
                if (result == DMA::CopyResult::Fallback) {
                    if (VideoCommon::Coh::Ingress::active) [[unlikely]] {
                        // Capture the source (a flushed private copy: a span is live memory),
                        // then the fenced inheritance walk, then write the captured bytes;
                        // again after the write for pages it gave memory.
                        read_buffer.resize_destructive(regs.line_length_in);
                        memory_manager.ReadBlock(regs.offset_in, read_buffer.data(), regs.line_length_in);
                        const bool late = VideoCommon::Coh::Ingress::CopyGpu(
                            memory_manager, regs.offset_out, regs.offset_in, regs.line_length_in);
                        memory_manager.WriteBlock(regs.offset_out, read_buffer.data(),
                                                        regs.line_length_in);
                        if (late) [[unlikely]] {
                            (void)VideoCommon::Coh::Ingress::CopyGpu(
                                memory_manager, regs.offset_out, regs.offset_in, regs.line_length_in);
                        }
                    } else {
                        const Tegra::Memory::GpuGuestMemory<
                            u8, Tegra::Memory::GuestMemoryFlags::SafeRead>
                            source(memory_manager, regs.offset_in, regs.line_length_in, &read_buffer);
                        memory_manager.WriteBlock(regs.offset_out, source.data(),
                                                        regs.line_length_in);
                    }
                }
            }
        }
    }

    ReleaseSemaphore();
}

[[gnu::noinline]] bool MaxwellDMA::MarkGobs(GPUVAddr address, u64 size) {
    const GPUVAddr first = address & ~0x1ffULL;
    const GPUVAddr end = (address + size + 511) & ~0x1ffULL;
    return VideoCommon::Coh::Ingress::MarkGpu(memory_manager, first, end - first);
}

std::span<const u8> MaxwellDMA::OrderedSource(GPUVAddr address, std::span<const u8> bytes,
                                              bool& maxwell, const SourceShape& shape) {
    // A Maxwell source decode needs its bytes read, then a fenced walk: copy the (possibly
    // live) span, then walk; the verdict is the one of a load.
    if (!maxwell) {
        return bytes;
    }
    order_buffer.assign(bytes.begin(), bytes.end());
    maxwell = VideoCommon::Coh::Ingress::ContentMaxwell(memory_manager, address, bytes.size(),
                                                        shape.bytes_per_pixel, shape.width,
                                                        shape.height, shape.depth,
                                                        shape.block_height, shape.block_depth,
                                                        order_buffer);
    return order_buffer;
}

bool MaxwellDMA::SourceOrder(GPUVAddr address, u64 size) {
    return VideoCommon::Coh::Ingress::active &&
           VideoCommon::Coh::Ingress::maxwell_images.load(std::memory_order_relaxed) &&
           rasterizer->AccessAccelerateDMA().MaxwellOrderAt(address, size);
}

[[gnu::noinline]] bool MaxwellDMA::WriterOrder(GPUVAddr address, u64 size, bool& late) {
    // mxw-prov MxwPartial: Maxwell only if every live image over the destination agrees;
    // native otherwise, and a native write marks before its bytes.
    if (!VideoCommon::Coh::Ingress::active) [[likely]] {
        return false;
    }
    if (VideoCommon::Coh::Ingress::maxwell_images.load(std::memory_order_relaxed) &&
        rasterizer->AccessAccelerateDMA().MaxwellOrderAt(address, size)) {
#ifdef NX2_COH_DIAG
        VideoCommon::Coh::Ingress::NoteMaxwellWrite(memory_manager, address, size);
#endif
        return true;
    }
    late = VideoCommon::Coh::Ingress::MarkGpu(memory_manager, address, size);
    return false;
}

bool MaxwellDMA::CopyBlockLinearToPitch() {
   

    u32 bytes_per_pixel = 1;
    DMA::ImageOperand src_operand;
    src_operand.bytes_per_pixel = bytes_per_pixel;
    src_operand.params = regs.src_params;
    src_operand.address = regs.offset_in;

    DMA::BufferOperand dst_operand;
    dst_operand.pitch = static_cast<u32>(std::abs(regs.pitch_out));
    dst_operand.width = regs.line_length_in;
    dst_operand.height = regs.line_count;
    dst_operand.address = regs.offset_out;
    DMA::ImageCopy copy_info{};
    copy_info.length_x = regs.line_length_in;
    copy_info.length_y = regs.line_count;
    copy_info.remapped = regs.launch_dma.remap_enable != 0;
    auto& accelerate = rasterizer->AccessAccelerateDMA();
    if (accelerate.ImageToBuffer(copy_info, src_operand, dst_operand)) {
        return true;
    }

    UNIMPLEMENTED_IF(regs.src_params.block_size.width != 0);
    UNIMPLEMENTED_IF(regs.src_params.block_size.depth != 0);
    UNIMPLEMENTED_IF(regs.src_params.block_size.depth == 0 && regs.src_params.depth != 1);

    // Deswizzle the input and copy it over.
    const DMA::Parameters& src_params = regs.src_params;

    const bool is_remapping = regs.launch_dma.remap_enable != 0;

    const u32 num_remap_components = regs.remap_const.num_dst_components_minus_one + 1;
    const u32 remap_components_size = regs.remap_const.component_size_minus_one + 1;

    const u32 base_bpp = !is_remapping ? 1U : num_remap_components * remap_components_size;

    u32 width = src_params.width;
    u32 x_elements = regs.line_length_in;
    u32 x_offset = src_params.origin.x;
    u32 bpp_shift = 0U;
    if (!is_remapping) {
        bpp_shift = Common::FoldRight(
            4U, [](u32 x, u32 y) { return (std::min)(x, static_cast<u32>(std::countr_zero(y))); },
            width, x_elements, x_offset, static_cast<u32>(regs.offset_in));
        width >>= bpp_shift;
        x_elements >>= bpp_shift;
        x_offset >>= bpp_shift;
    }

    bytes_per_pixel = base_bpp << bpp_shift;
    const u32 height = src_params.height;
    const u32 depth = src_params.depth;
    const u32 block_height = src_params.block_size.height;
    const u32 block_depth = src_params.block_size.depth;
    const size_t src_size =
        CalculateSize(true, bytes_per_pixel, width, height, depth, block_height, block_depth);

    // (one row can be longer than the pitch)
    const size_t dst_size = regs.line_count == 0 ? 0 : size_t{dst_operand.pitch} * (regs.line_count - 1) + (std::max<size_t>)(dst_operand.pitch, size_t{x_elements} * bytes_per_pixel);

    // The destination is read-modify-write: padding and untouched bytes survive.
    if (!AdmitRead(src_operand.address, src_size) || !AdmitRead(dst_operand.address, dst_size)) {
        return false;
    }
    bool src_maxwell = SourceOrder(src_operand.address, src_size);
    Tegra::Memory::GpuGuestMemory<u8, Tegra::Memory::GuestMemoryFlags::SafeRead> tmp_read_buffer(
        memory_manager, src_operand.address, src_size, &read_buffer);
    const auto source = OrderedSource(src_operand.address, tmp_read_buffer, src_maxwell,
                                      {bytes_per_pixel, width, height, depth, block_height, block_depth});
    // Bytes the copy leaves alone may exist only on the GPU: flush them first. Not when nothing
    // is left alone: rows that fill the pitch, all of them inside the source (UnswizzleSubrect
    // stops at its height).
    const bool packed = dst_operand.pitch == x_elements * bytes_per_pixel &&
                        src_params.origin.y <= height &&
                        regs.line_count <= height - src_params.origin.y;
    const auto write = [&]<Tegra::Memory::GuestMemoryFlags Flags>() {
        VideoCommon::StoreRect::Store<Flags>(
            memory_manager, dst_operand.address, dst_size, std::has_single_bit(bytes_per_pixel), write_buffer,
            [&](VideoCommon::StoreRect::Runs& runs) {
                // (as UnswizzleSubrect: the lines behind the source's height come from its next slices)
                const u64 rows = src_params.origin.y < height ? u64{height - src_params.origin.y} * depth : 0;
                VideoCommon::StoreRect::Rows(runs, 0, dst_operand.pitch, u64{x_elements} * bytes_per_pixel, (std::min<u64>)(regs.line_count, rows),
                                             dst_size);
            },
            [&](std::span<u8> surface) {
                UnswizzleSubrect(surface, source, bytes_per_pixel, width, height, depth, x_offset, src_params.origin.y, x_elements,
                                 regs.line_count, block_height, block_depth, dst_operand.pitch,
                                 memory_manager.UsesNativeTiling() && !src_maxwell);
            });
    };
    if (packed) {
        write.template operator()<Tegra::Memory::GuestMemoryFlags::UnsafeReadCachedWrite>();
    } else {
        write.template operator()<Tegra::Memory::GuestMemoryFlags::SafeReadCachedWrite>();
    }
    return true;
}

bool MaxwellDMA::CopyPitchToBlockLinear() {
    UNIMPLEMENTED_IF_MSG(regs.dst_params.block_size.width != 0, "Block width is not one");
    UNIMPLEMENTED_IF(regs.dst_params.layer != 0);

    const bool is_remapping = regs.launch_dma.remap_enable != 0;
    const u32 num_remap_components = regs.remap_const.num_dst_components_minus_one + 1;
    const u32 remap_components_size = regs.remap_const.component_size_minus_one + 1;

    u32 bytes_per_pixel = 1;
    DMA::ImageOperand dst_operand;
    dst_operand.bytes_per_pixel = bytes_per_pixel;
    dst_operand.params = regs.dst_params;
    dst_operand.address = regs.offset_out;
    DMA::BufferOperand src_operand;
    src_operand.pitch = regs.pitch_in;
    src_operand.width = regs.line_length_in;
    src_operand.height = regs.line_count;
    src_operand.address = regs.offset_in;
    DMA::ImageCopy copy_info{};
    copy_info.length_x = regs.line_length_in;
    copy_info.length_y = regs.line_count;
    copy_info.remapped = regs.launch_dma.remap_enable != 0;
    auto& accelerate = rasterizer->AccessAccelerateDMA();
    if (accelerate.BufferToImage(copy_info, src_operand, dst_operand)) {
        return true;
    }

    const auto& dst_params = regs.dst_params;

    const u32 base_bpp = !is_remapping ? 1U : num_remap_components * remap_components_size;

    u32 width = dst_params.width;
    u32 x_elements = regs.line_length_in;
    u32 x_offset = dst_params.origin.x;
    u32 bpp_shift = 0U;
    if (!is_remapping) {
        bpp_shift = Common::FoldRight(
            4U, [](u32 x, u32 y) { return (std::min)(x, static_cast<u32>(std::countr_zero(y))); },
            width, x_elements, x_offset, static_cast<u32>(regs.offset_out));
        width >>= bpp_shift;
        x_elements >>= bpp_shift;
        x_offset >>= bpp_shift;
    }

    bytes_per_pixel = base_bpp << bpp_shift;
    const u32 height = dst_params.height;
    const u32 depth = dst_params.depth;
    const u32 block_height = dst_params.block_size.height;
    const u32 block_depth = dst_params.block_size.depth;
    const size_t dst_size =
        CalculateSize(true, bytes_per_pixel, width, height, depth, block_height, block_depth);
    const size_t src_pitch = static_cast<size_t>(regs.pitch_in);
    const size_t src_size = regs.line_count == 0 ? 0 : src_pitch * (regs.line_count - 1) + (std::max)(src_pitch, size_t{x_elements} * bytes_per_pixel);

    GPUVAddr src_addr = regs.offset_in;
    GPUVAddr dst_addr = regs.offset_out;
    // The destination is read-modify-write: padding and untouched bytes survive.
    if (!AdmitRead(src_addr, src_size) || !AdmitRead(dst_addr, dst_size)) {
        return false;
    }
    bool late = false;
    const bool maxwell = WriterOrder(dst_addr, dst_size, late);
    SCOPE_EXIT { // after the destination write below: pages it gave memory
        if (late) [[unlikely]] (void)VideoCommon::Coh::Ingress::MarkGpu(memory_manager, dst_addr, dst_size);
    };
    Tegra::Memory::GpuGuestMemory<u8, Tegra::Memory::GuestMemoryFlags::SafeRead> tmp_read_buffer(
        memory_manager, src_addr, src_size, &read_buffer);
    // As in CopyBlockLinearToPitch: no flush when the copy replaces the whole image (only the
    // alignment padding around it is left alone). OoT's video writes its planes like this, every
    // frame, over an image the GPU wrote.
    const bool whole = x_offset == 0 && x_elements == width && dst_params.origin.y == 0 &&
                       regs.line_count >= height && depth == 1 && dst_params.layer == 0;
    const auto write = [&]<Tegra::Memory::GuestMemoryFlags Flags>() {
        const bool native = memory_manager.UsesNativeTiling() && !maxwell;
        VideoCommon::StoreRect::Store<Flags>(
            memory_manager, dst_addr, dst_size, HasRuns(bytes_per_pixel, width, x_offset, x_elements), write_buffer,
            [&](VideoCommon::StoreRect::Runs& runs) {
                SwizzledRuns(runs, bytes_per_pixel, width, height, depth, x_offset, dst_params.origin.y, x_elements, regs.line_count,
                             block_height, block_depth, native);
            },
            [&](std::span<u8> surface) {
                //  If the input is linear and the output is tiled, swizzle the input and copy it over.
                SwizzleSubrect(surface, tmp_read_buffer, bytes_per_pixel, width, height, depth, x_offset, dst_params.origin.y, x_elements,
                               regs.line_count, block_height, block_depth, regs.pitch_in, native);
            });
    };
    if (whole) {
        write.template operator()<Tegra::Memory::GuestMemoryFlags::UnsafeReadCachedWrite>();
    } else {
        write.template operator()<Tegra::Memory::GuestMemoryFlags::SafeReadCachedWrite>();
    }
    return true;
}

bool MaxwellDMA::CopyBlockLinearToBlockLinear() {
    UNIMPLEMENTED_IF(regs.src_params.block_size.width != 0);

    const bool is_remapping = regs.launch_dma.remap_enable != 0;

    // Deswizzle the input and copy it over.
    const DMA::Parameters& src = regs.src_params;
    const DMA::Parameters& dst = regs.dst_params;

    const u32 num_remap_components = regs.remap_const.num_dst_components_minus_one + 1;
    const u32 remap_components_size = regs.remap_const.component_size_minus_one + 1;

    const u32 base_bpp = !is_remapping ? 1U : num_remap_components * remap_components_size;

    u32 src_width = src.width;
    u32 dst_width = dst.width;
    u32 x_elements = regs.line_length_in;
    u32 src_x_offset = src.origin.x;
    u32 dst_x_offset = dst.origin.x;
    u32 bpp_shift = 0U;
    if (!is_remapping) {
        bpp_shift = Common::FoldRight(
            4U, [](u32 x, u32 y) { return (std::min)(x, static_cast<u32>(std::countr_zero(y))); },
            src_width, dst_width, x_elements, src_x_offset, dst_x_offset,
            static_cast<u32>(regs.offset_in), static_cast<u32>(regs.offset_out));
        src_width >>= bpp_shift;
        dst_width >>= bpp_shift;
        x_elements >>= bpp_shift;
        src_x_offset >>= bpp_shift;
        dst_x_offset >>= bpp_shift;
    }

    const u32 bytes_per_pixel = base_bpp << bpp_shift;
    const size_t src_size = CalculateSize(true, bytes_per_pixel, src_width, src.height, src.depth,
                                          src.block_size.height, src.block_size.depth);
    const size_t dst_size = CalculateSize(true, bytes_per_pixel, dst_width, dst.height, dst.depth,
                                          dst.block_size.height, dst.block_size.depth);

    const u32 pitch = x_elements * bytes_per_pixel;
    const size_t mid_buffer_size = pitch * regs.line_count;

    intermediate_buffer.resize_destructive(mid_buffer_size);

    // The destination is read-modify-write: padding and untouched bytes survive.
    if (!AdmitRead(regs.offset_in, src_size) || !AdmitRead(regs.offset_out, dst_size)) {
        return false;
    }
    bool src_maxwell = SourceOrder(regs.offset_in, src_size);
    bool late = false;
    const bool dst_maxwell = WriterOrder(regs.offset_out, dst_size, late);
    SCOPE_EXIT { // after the destination write below: pages it gave memory
        if (late) [[unlikely]] (void)VideoCommon::Coh::Ingress::MarkGpu(memory_manager, regs.offset_out, dst_size);
    };
    Tegra::Memory::GpuGuestMemory<u8, Tegra::Memory::GuestMemoryFlags::SafeRead> tmp_read_buffer(
        memory_manager, regs.offset_in, src_size, &read_buffer);
    const auto source = OrderedSource(regs.offset_in, tmp_read_buffer, src_maxwell,
                                      {bytes_per_pixel, src_width, src.height, src.depth,
                                       src.block_size.height, src.block_size.depth});
    UnswizzleSubrect(intermediate_buffer, source, bytes_per_pixel, src_width, src.height,
                     src.depth, src_x_offset, src.origin.y, x_elements, regs.line_count,
                     src.block_size.height, src.block_size.depth, pitch,
                     memory_manager.UsesNativeTiling() && !src_maxwell);

    const bool native = memory_manager.UsesNativeTiling() && !dst_maxwell;
    VideoCommon::StoreRect::Store<Tegra::Memory::GuestMemoryFlags::SafeReadCachedWrite>(
        memory_manager, regs.offset_out, dst_size, HasRuns(bytes_per_pixel, dst_width, dst_x_offset, x_elements), write_buffer,
        [&](VideoCommon::StoreRect::Runs& runs) {
            SwizzledRuns(runs, bytes_per_pixel, dst_width, dst.height, dst.depth, dst_x_offset, dst.origin.y, x_elements, regs.line_count,
                         dst.block_size.height, dst.block_size.depth, native);
        },
        [&](std::span<u8> surface) {
            SwizzleSubrect(surface, intermediate_buffer, bytes_per_pixel, dst_width, dst.height, dst.depth, dst_x_offset, dst.origin.y,
                           x_elements, regs.line_count, dst.block_size.height, dst.block_size.depth, pitch, native);
        });
    return true;
}

void MaxwellDMA::ReleaseSemaphore() {
    const auto type = regs.launch_dma.semaphore_type;
    const GPUVAddr address = regs.semaphore.address;
    const u32 payload = regs.semaphore.payload;
    VideoCommon::QueryPropertiesFlags flags{VideoCommon::QueryPropertiesFlags::IsAFence};
    switch (type) {
    case LaunchDMA::SemaphoreType::NONE:
        break;
    case LaunchDMA::SemaphoreType::RELEASE_ONE_WORD_SEMAPHORE: {
        rasterizer->Query(address, VideoCommon::QueryType::Payload, flags, payload, 0);
        break;
    }
    case LaunchDMA::SemaphoreType::RELEASE_FOUR_WORD_SEMAPHORE: {
        rasterizer->Query(address, VideoCommon::QueryType::Payload,
                          flags | VideoCommon::QueryPropertiesFlags::HasTimeout, payload, 0);
        break;
    }
    default:
        ASSERT_MSG(false, "Unknown semaphore type: {}", static_cast<u32>(type.Value()));
        break;
    }
}

} // namespace Tegra::Engines
