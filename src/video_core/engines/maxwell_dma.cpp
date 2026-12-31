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
#include "video_core/nx2_tile_order.h"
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
        StoreRegister(method, value);
    }
    method_sink.clear();
}

void MaxwellDMA::StoreRegister(u32 method, u32 value) {
    regs.reg_array[method] = value;
    // The packed origin and the two 32-bit ones are one state: the last write counts.
    if (method == offsetof(Regs, src_params.origin) / sizeof(u32)) {
        regs.src_origin_x = value & 0xffff;
        regs.src_origin_y = value >> 16;
    } else if (method == offsetof(Regs, dst_params.origin) / sizeof(u32)) {
        regs.dst_origin_x = value & 0xffff;
        regs.dst_origin_y = value >> 16;
    }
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

    StoreRegister(method, method_argument);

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

DmaLineOrder MaxwellDMA::FindLineOrder() const {
    const LaunchDMA& launch = regs.launch_dma;
    if (launch.multi_line_enable ||
        (launch.remap_enable && regs.remap_const.dst_x == RemapConst::Swizzle::CONST_A)) {
        return DmaLineOrder::Straight;
    }
    const bool is_src_pitch = IsPitchKind(memory_manager.GetPageKind(regs.offset_in));
    const bool is_dst_pitch = IsPitchKind(memory_manager.GetPageKind(regs.offset_out));
    return is_src_pitch == is_dst_pitch ? DmaLineOrder::Straight
           : is_dst_pitch               ? DmaLineOrder::FromTiled
                                        : DmaLineOrder::ToTiled;
}

MaxwellDMA::Bytes MaxwellDMA::RowBytes(bool target, DmaLineOrder order) const {
    const LaunchDMA& launch = regs.launch_dma;
    const auto& remap = regs.remap_const;
    const u64 unit = launch.remap_enable
                         ? u64{remap.component_size_minus_one + 1} *
                               ((std::max)(remap.num_src_components_minus_one.Value(),
                                           remap.num_dst_components_minus_one.Value()) + 1)
                         : 1;
    const u64 line = u64{regs.line_length_in} * unit;
    const u64 rows = launch.multi_line_enable ? (std::max<u32>)(regs.line_count, 1) : 1;
    const s64 pitch = target ? regs.pitch_out : regs.pitch_in;
    const u64 step = static_cast<u64>(pitch < 0 ? -pitch : pitch);
    GPUVAddr begin = target ? regs.offset_out : regs.offset_in;
    u64 size = (rows - 1) * step + line;
    if (pitch < 0) {
        begin -= (rows - 1) * step;
    }
    const auto other = target ? launch.src_memory_layout : launch.dst_memory_layout;
    if (launch.multi_line_enable && other == LaunchDMA::MemoryLayout::BLOCKLINEAR) {
        size = (std::max)(size, rows * step); // the chip's way takes the last pitch whole
    }
    if (order == (target ? DmaLineOrder::ToTiled : DmaLineOrder::FromTiled)) {
        // The order of a GOB puts a byte anywhere in it.
        const GPUVAddr end = (begin + size + GOB_SIZE - 1) & ~u64{GOB_SIZE - 1};
        begin &= ~u64{GOB_SIZE - 1};
        size = end - begin;
    }
    return {begin, size};
}

void MaxwellDMA::Launch() {
    const DmaLineOrder order = FindLineOrder();
    if (prep != nullptr) [[unlikely]] {
        // Draw prep: the copy runs on the back with these registers (a mirror engine).
        prep->DmaLaunch(*this, order);
        return;
    }
    Execute(order);
}

void MaxwellDMA::Execute(DmaLineOrder order) {
    LOG_TRACE(Render_OpenGL, "DMA copy {:#x} -> {:#x}", static_cast<GPUVAddr>(regs.offset_in), GPUVAddr(regs.offset_out));
    // TODO(Subv): Perform more research and implement all features of this engine.
    const LaunchDMA& launch = regs.launch_dma;
    if (VideoCommon::HeldWords::count.load(std::memory_order_relaxed) != 0) [[unlikely]] {
        // Source and target whole: rows from the lowest to the highest, a block linear surface by its size.
        const u64 unit = launch.remap_enable
                             ? u64{regs.remap_const.component_size_minus_one + 1} *
                                   ((std::max)(regs.remap_const.num_src_components_minus_one.Value(),
                                               regs.remap_const.num_dst_components_minus_one.Value()) + 1)
                             : 1;
        const auto land = [&](bool target, LaunchDMA::MemoryLayout layout, const DMA::Parameters& params,
                              VideoCommon::GateDiag::Key key) {
            const bool rows = layout == LaunchDMA::MemoryLayout::PITCH || !launch.multi_line_enable;
            const Bytes bytes = rows ? RowBytes(target, order)
                                     : Bytes{target ? regs.offset_out : regs.offset_in,
                                             CalculateSize(true, static_cast<u32>(unit), params.width, params.height,
                                                           params.depth, params.block_size.height, params.block_size.depth)};
            VideoCommon::LandHeldIn(*rasterizer, memory_manager, bytes.begin, bytes.size, key);
        };
        land(false, launch.src_memory_layout, regs.src_params,
             VideoCommon::GateDiag::Key::HeldWaitSource);
        land(true, launch.dst_memory_layout, regs.dst_params,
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
        const bool packed = rows == 1 || static_cast<u32>(regs.pitch_out) == regs.line_length_in;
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
            // The order moves 16 bytes of the tiled side together: whole ones, and what is left at
            // the two ends of the copy.
            const auto by_unit = [&](GPUVAddr tiled, auto&& copy) {
                for (u32 offset = 0; offset < regs.line_length_in;) {
                    const u32 bytes = (std::min)(regs.line_length_in - offset, 16 - static_cast<u32>((tiled + offset) & 15));
                    copy(convert_linear_2_blocklinear_addr(tiled + offset), offset, bytes);
                    offset += bytes;
                }
            };
            using Source = Tegra::Memory::GpuGuestMemory<u8, Tegra::Memory::GuestMemoryFlags::SafeRead>;
            if (order == DmaLineOrder::FromTiled) {
                // Cover each touched GOB before the first write.
                const Bytes tiled = RowBytes(false, order);
                if (regs.line_length_in && !AdmitRead(tiled.begin, tiled.size)) return;
                read_buffer.resize_destructive(16);
                by_unit(regs.offset_in, [&](GPUVAddr at, u32 offset, u32 bytes) {
                    const Source source(memory_manager, at, bytes, &read_buffer);
                    memory_manager.WriteBlock(regs.offset_out + offset, source.data(), bytes);
                });
            } else if (order == DmaLineOrder::ToTiled) {
                if (!AdmitRead(regs.offset_in, regs.line_length_in)) return;
                read_buffer.resize_destructive(16);
                by_unit(regs.offset_out, [&](GPUVAddr at, u32 offset, u32 bytes) {
                    const Source source(memory_manager, regs.offset_in + offset, bytes, &read_buffer);
                    memory_manager.WriteBlock(at, source.data(), bytes);
                    if (VideoCommon::g_prep_check_writes) [[unlikely]] { // where the bytes really go
                        VideoCommon::PrepBackWrite(VideoCommon::PrepWrite::Dma, at, bytes);
                    }
                });
            } else {
                const auto result = accelerate.BufferCopy(regs.offset_in, regs.offset_out,
                                                          regs.line_length_in);
                if (result == DMA::CopyResult::Cancelled) [[unlikely]] {
                    return;
                }
                if (result == DMA::CopyResult::Fallback) {
                    // The source first, into a copy of its own (a span is live memory, and the two may overlap).
                    read_buffer.resize_destructive(regs.line_length_in);
                    memory_manager.ReadBlock(regs.offset_in, read_buffer.data(), regs.line_length_in);
                    memory_manager.WriteBlock(regs.offset_out, read_buffer.data(), regs.line_length_in);
                }
            }
        }
    }

    ReleaseSemaphore();
}

namespace {
/// The slice of a volume a copy begins in. A layer the surface does not have is ignored.
u32 FirstSlice(const DMA::Parameters& params) {
    return params.layer < params.depth ? params.layer : 0;
}

/// How many of `lines` lines, the first one at `y` of the first slice, the surface has: those behind
/// the end of a slice go on in the next one.
u32 LinesInside(const DMA::Parameters& params, u32 y, u32 lines) {
    const u64 inside = y < params.height ? u64{params.height - y} * (params.depth - FirstSlice(params)) : 0;
    return static_cast<u32>((std::min<u64>)(lines, inside));
}

/// Bytes from the lowest to the highest of `lines` lines, and the lowest one's place against the first.
struct Lines {
    u64 size;
    u64 below;

    Lines(s64 pitch, u64 bytes, u32 lines)
        : size{lines == 0 ? 0 : static_cast<u64>(pitch < 0 ? -pitch : pitch) * (lines - 1) + bytes},
          below{pitch < 0 && lines != 0 ? size - bytes : 0} {}
};
} // Anonymous namespace

bool MaxwellDMA::CopyBlockLinearToPitch() {
    u32 bytes_per_pixel = 1;
    DMA::ImageOperand src_operand;
    src_operand.bytes_per_pixel = bytes_per_pixel;
    src_operand.params = regs.src_params;
    src_operand.origin_x = regs.src_origin_x;
    src_operand.origin_y = regs.src_origin_y;
    src_operand.address = regs.offset_in;

    DMA::BufferOperand dst_operand;
    dst_operand.pitch = static_cast<u32>(regs.pitch_out);
    dst_operand.width = regs.line_length_in;
    dst_operand.height = regs.line_count;
    dst_operand.address = regs.offset_out;
    DMA::ImageCopy copy_info{};
    copy_info.length_x = regs.line_length_in;
    copy_info.length_y = regs.line_count;
    copy_info.remapped = regs.launch_dma.remap_enable != 0;
    auto& accelerate = rasterizer->AccessAccelerateDMA();
    // (the chip's way knows the first slice and ascending lines only)
    const u32 slice = FirstSlice(regs.src_params);
    if (slice == 0 && regs.pitch_out >= 0 &&
        accelerate.ImageToBuffer(copy_info, src_operand, dst_operand)) {
        return true;
    }

    UNIMPLEMENTED_IF(regs.src_params.block_size.width != 0);

    // Deswizzle the input and copy it over.
    const DMA::Parameters& src_params = regs.src_params;

    const bool is_remapping = regs.launch_dma.remap_enable != 0;

    const u32 num_remap_components = regs.remap_const.num_dst_components_minus_one + 1;
    const u32 remap_components_size = regs.remap_const.component_size_minus_one + 1;

    const u32 base_bpp = !is_remapping ? 1U : num_remap_components * remap_components_size;

    u32 width = src_params.width;
    u32 x_elements = regs.line_length_in;
    u32 x_offset = regs.src_origin_x;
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

    // Only the lines the source has are written.
    const u32 y_offset = regs.src_origin_y;
    const u32 lines = LinesInside(src_params, y_offset, regs.line_count);
    if (lines == 0 || x_elements == 0) {
        return true;
    }
    const s64 pitch = regs.pitch_out;
    const u64 row_bytes = u64{x_elements} * bytes_per_pixel;
    const Lines rows(pitch, row_bytes, lines);
    const size_t dst_size = rows.size;
    const GPUVAddr dst_addr = regs.offset_out - rows.below;

    // The destination is read-modify-write: padding and untouched bytes survive.
    if (!AdmitRead(src_operand.address, src_size) || !AdmitRead(dst_addr, dst_size)) {
        return false;
    }
    const bool native = memory_manager.NativeOrder();
    Tegra::TileOrder::Check(Tegra::TileOrder::Use::Dma, src_operand.address, native);
    Tegra::Memory::GpuGuestMemory<u8, Tegra::Memory::GuestMemoryFlags::SafeRead> tmp_read_buffer(
        memory_manager, src_operand.address, src_size, &read_buffer);
    // Bytes the copy leaves alone may exist only on the GPU: flush them first. Not when nothing
    // is left alone: rows that fill the pitch.
    const u64 step = static_cast<u64>(pitch < 0 ? -pitch : pitch);
    const bool packed = lines == 1 || step == row_bytes;
    const auto write = [&]<Tegra::Memory::GuestMemoryFlags Flags>() {
        VideoCommon::StoreRect::Store<Flags>(
            memory_manager, dst_addr, dst_size, true, write_buffer,
            [&](VideoCommon::StoreRect::Runs& runs) {
                VideoCommon::StoreRect::Rows(runs, 0, step, row_bytes, lines, dst_size);
            },
            [&](std::span<u8> surface) {
                UnswizzleSubrect(surface, tmp_read_buffer, bytes_per_pixel, width, height, depth, x_offset, y_offset, x_elements,
                                 lines, block_height, block_depth, pitch, native, slice);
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

    const bool is_remapping = regs.launch_dma.remap_enable != 0;
    const u32 num_remap_components = regs.remap_const.num_dst_components_minus_one + 1;
    const u32 remap_components_size = regs.remap_const.component_size_minus_one + 1;

    u32 bytes_per_pixel = 1;
    DMA::ImageOperand dst_operand;
    dst_operand.bytes_per_pixel = bytes_per_pixel;
    dst_operand.params = regs.dst_params;
    dst_operand.origin_x = regs.dst_origin_x;
    dst_operand.origin_y = regs.dst_origin_y;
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
    // (as in CopyBlockLinearToPitch)
    const u32 slice = FirstSlice(regs.dst_params);
    if (slice == 0 && regs.pitch_in >= 0 &&
        accelerate.BufferToImage(copy_info, src_operand, dst_operand)) {
        return true;
    }

    const auto& dst_params = regs.dst_params;

    const u32 base_bpp = !is_remapping ? 1U : num_remap_components * remap_components_size;

    u32 width = dst_params.width;
    u32 x_elements = regs.line_length_in;
    u32 x_offset = regs.dst_origin_x;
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
    const u32 y_offset = regs.dst_origin_y;
    const u32 lines = LinesInside(dst_params, y_offset, regs.line_count);
    if (lines == 0 || x_elements == 0) {
        return true;
    }
    const s64 pitch = regs.pitch_in;
    const Lines rows(pitch, u64{x_elements} * bytes_per_pixel, lines);
    const size_t src_size = rows.size;

    const GPUVAddr src_addr = regs.offset_in - rows.below;
    const GPUVAddr dst_addr = regs.offset_out;
    // The destination is read-modify-write: padding and untouched bytes survive.
    if (!AdmitRead(src_addr, src_size) || !AdmitRead(dst_addr, dst_size)) {
        return false;
    }
    const bool native = memory_manager.NativeOrder();
    Tegra::TileOrder::Check(Tegra::TileOrder::Use::Dma, dst_addr, native);
    Tegra::Memory::GpuGuestMemory<u8, Tegra::Memory::GuestMemoryFlags::SafeRead> tmp_read_buffer(
        memory_manager, src_addr, src_size, &read_buffer);
    // As in CopyBlockLinearToPitch: no flush when the copy replaces the whole image (only the
    // alignment padding around it is left alone). OoT's video writes its planes like this, every
    // frame, over an image the GPU wrote.
    const bool whole = x_offset == 0 && x_elements == width && y_offset == 0 &&
                       lines >= height && depth == 1;
    const auto write = [&]<Tegra::Memory::GuestMemoryFlags Flags>() {
        VideoCommon::StoreRect::Store<Flags>(
            memory_manager, dst_addr, dst_size, HasRuns(bytes_per_pixel, width, x_offset, x_elements), write_buffer,
            [&](VideoCommon::StoreRect::Runs& runs) {
                SwizzledRuns(runs, bytes_per_pixel, width, height, depth, x_offset, y_offset, x_elements, lines,
                             block_height, block_depth, native, slice);
            },
            [&](std::span<u8> surface) {
                //  If the input is linear and the output is tiled, swizzle the input and copy it over.
                SwizzleSubrect(surface, tmp_read_buffer, bytes_per_pixel, width, height, depth, x_offset, y_offset, x_elements,
                               lines, block_height, block_depth, pitch, native, slice);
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
    u32 src_x_offset = regs.src_origin_x;
    u32 dst_x_offset = regs.dst_origin_x;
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
    // The lines both surfaces have.
    const u32 lines = LinesInside(dst, regs.dst_origin_y, LinesInside(src, regs.src_origin_y, regs.line_count));
    if (lines == 0 || x_elements == 0) {
        return true;
    }
    const size_t mid_buffer_size = size_t{pitch} * lines;

    intermediate_buffer.resize_destructive(mid_buffer_size);

    // The destination is read-modify-write: padding and untouched bytes survive.
    if (!AdmitRead(regs.offset_in, src_size) || !AdmitRead(regs.offset_out, dst_size)) {
        return false;
    }
    const bool native = memory_manager.NativeOrder();
    Tegra::TileOrder::Check(Tegra::TileOrder::Use::Dma, regs.offset_in, native);
    Tegra::TileOrder::Check(Tegra::TileOrder::Use::Dma, regs.offset_out, native);
    Tegra::Memory::GpuGuestMemory<u8, Tegra::Memory::GuestMemoryFlags::SafeRead> tmp_read_buffer(
        memory_manager, regs.offset_in, src_size, &read_buffer);
    UnswizzleSubrect(intermediate_buffer, tmp_read_buffer, bytes_per_pixel, src_width, src.height,
                     src.depth, src_x_offset, regs.src_origin_y, x_elements, lines,
                     src.block_size.height, src.block_size.depth, pitch,
                     native, FirstSlice(src));

    VideoCommon::StoreRect::Store<Tegra::Memory::GuestMemoryFlags::SafeReadCachedWrite>(
        memory_manager, regs.offset_out, dst_size, HasRuns(bytes_per_pixel, dst_width, dst_x_offset, x_elements), write_buffer,
        [&](VideoCommon::StoreRect::Runs& runs) {
            SwizzledRuns(runs, bytes_per_pixel, dst_width, dst.height, dst.depth, dst_x_offset, regs.dst_origin_y, x_elements, lines,
                         dst.block_size.height, dst.block_size.depth, native, FirstSlice(dst));
        },
        [&](std::span<u8> surface) {
            SwizzleSubrect(surface, intermediate_buffer, bytes_per_pixel, dst_width, dst.height, dst.depth, dst_x_offset, regs.dst_origin_y,
                           x_elements, lines, dst.block_size.height, dst.block_size.depth, pitch, native, FirstSlice(dst));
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
