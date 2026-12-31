// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2022 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include "core/core.h"
#include <cstring>
#include <utility>

#include "common/scope_exit.h"
#include "common/settings.h"
#include "video_core/dirty_flags.h"
#include "video_core/engines/maxwell_3d.h"
#include "video_core/nx2_perf_counters.h"
#include "video_core/rasterizer_interface.h"

// Counts of instance loops, in diagnostic builds only.
#ifdef NX2_COH_DIAG
#define NX2_INST_COUNT(name)                                                                       \
    VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::name)
#else
#define NX2_INST_COUNT(name) static_cast<void>(0)
#endif

namespace Tegra::Engines {

void Maxwell3D::DrawManager::ProcessMethodCall(Maxwell3D& maxwell3d, u32 method, u32 argument) {
    // Draw prep sends the draw state with the next packet; also after a synchronous call in
    // between (native indirect materialization) took the mark.
    maxwell3d.prep_draw_touched = true;
    SCOPE_EXIT {
        maxwell3d.prep_draw_touched = true;
    };
    switch (method) {
    case MAXWELL3D_REG_INDEX(index_buffer32_first):
    case MAXWELL3D_REG_INDEX(index_buffer16_first):
    case MAXWELL3D_REG_INDEX(index_buffer8_first):
    case MAXWELL3D_REG_INDEX(index_buffer32_subsequent):
    case MAXWELL3D_REG_INDEX(index_buffer16_subsequent):
    case MAXWELL3D_REG_INDEX(index_buffer8_subsequent):
    case MAXWELL3D_REG_INDEX(vertex_array_instance_first):
    case MAXWELL3D_REG_INDEX(vertex_array_instance_subsequent):
        maxwell3d.PrepareNativeInstanceContinuation();
        break;
    default:
        break;
    }
    switch (method) {
    case MAXWELL3D_REG_INDEX(clear_surface):
        return Clear(maxwell3d, 1);
    case MAXWELL3D_REG_INDEX(draw.begin):
        return DrawBegin(maxwell3d);
    case MAXWELL3D_REG_INDEX(draw.end):
        return DrawEnd(maxwell3d);
    case MAXWELL3D_REG_INDEX(vertex_buffer.first):
    case MAXWELL3D_REG_INDEX(vertex_buffer.count):
    case MAXWELL3D_REG_INDEX(index_buffer.first):
        break;
    case MAXWELL3D_REG_INDEX(index_buffer.count):
        draw_state.draw_indexed = true;
        break;
    case MAXWELL3D_REG_INDEX(index_buffer32_subsequent):
    case MAXWELL3D_REG_INDEX(index_buffer16_subsequent):
    case MAXWELL3D_REG_INDEX(index_buffer8_subsequent):
        instance_index++;
        return DrawIndexSmall(maxwell3d, argument);
    case MAXWELL3D_REG_INDEX(index_buffer32_first):
    case MAXWELL3D_REG_INDEX(index_buffer16_first):
    case MAXWELL3D_REG_INDEX(index_buffer8_first):
        instance_index = 0;
        return DrawIndexSmall(maxwell3d, argument);
    case MAXWELL3D_REG_INDEX(draw_inline_index):
        SetInlineIndexBuffer(maxwell3d, argument);
        break;
    case MAXWELL3D_REG_INDEX(inline_index_2x16.even):
        SetInlineIndexBuffer(maxwell3d, maxwell3d.regs.inline_index_2x16.even);
        SetInlineIndexBuffer(maxwell3d, maxwell3d.regs.inline_index_2x16.odd);
        break;
    case MAXWELL3D_REG_INDEX(inline_index_4x8.index0):
        SetInlineIndexBuffer(maxwell3d, maxwell3d.regs.inline_index_4x8.index0);
        SetInlineIndexBuffer(maxwell3d, maxwell3d.regs.inline_index_4x8.index1);
        SetInlineIndexBuffer(maxwell3d, maxwell3d.regs.inline_index_4x8.index2);
        SetInlineIndexBuffer(maxwell3d, maxwell3d.regs.inline_index_4x8.index3);
        break;
    case MAXWELL3D_REG_INDEX(vertex_array_instance_first):
        DrawArrayInstanced(maxwell3d, maxwell3d.regs.vertex_array_instance_first.topology.Value(), maxwell3d.regs.vertex_array_instance_first.start.Value(), maxwell3d.regs.vertex_array_instance_first.count.Value(), false);
        break;
    case MAXWELL3D_REG_INDEX(vertex_array_instance_subsequent): {
        DrawArrayInstanced(maxwell3d, maxwell3d.regs.vertex_array_instance_subsequent.topology.Value(), maxwell3d.regs.vertex_array_instance_subsequent.start.Value(), maxwell3d.regs.vertex_array_instance_subsequent.count.Value(), true);
        break;
    }
    case MAXWELL3D_REG_INDEX(draw_begin_end.index_count):
        return DrawBeginEnd(maxwell3d, true);
    case MAXWELL3D_REG_INDEX(draw_begin_end.vertex_count):
        return DrawBeginEnd(maxwell3d, false);
    case MAXWELL3D_REG_INDEX(draw_texture.src_y0): {
        DrawTexture(maxwell3d);
        break;
    }
    default:
        break;
    }
}

void Maxwell3D::DrawManager::Clear(Maxwell3D& maxwell3d, u32 layer_count) {
    if (maxwell3d.ShouldExecute()) {
        maxwell3d.rasterizer->Clear(layer_count);
    }
}

void Maxwell3D::DrawManager::DrawDeferred(Maxwell3D& maxwell3d) {
    if (draw_state.instance_count == 0) {
        return;
    }
    maxwell3d.prep_draw_touched = true;
    ProcessDraw(maxwell3d, deferred_indexed, std::exchange(draw_state.instance_count, 0));
    // The draw took the dirty flag; the registers may hold the next draw's indices already.
    const auto& next = maxwell3d.regs.index_buffer;
    if (deferred_indexed && (next.first != draw_state.index_buffer.first ||
                             next.count != draw_state.index_buffer.count)) {
        maxwell3d.dirty.flags[VideoCommon::Dirty::IndexBuffer] = true;
    }
}

void Maxwell3D::DrawManager::DeferInstance(Maxwell3D& maxwell3d) {
    const auto& regs = maxwell3d.regs;
    const bool indexed = std::exchange(draw_state.draw_indexed, false);
    const bool subsequent = draw_state.draw_mode == DrawMode::Instance;
    const u32 instance = regs.global_base_instance_index + (subsequent ? instance_index : 0);
    if (draw_state.instance_count != 0) {
        // Every other register is the waiting draw's: a write that changes one draws it first.
        const bool same_range =
            indexed ? regs.index_buffer.first == draw_state.index_buffer.first &&
                          regs.index_buffer.count == draw_state.index_buffer.count
                    : regs.vertex_buffer.first == draw_state.vertex_buffer.first &&
                          regs.vertex_buffer.count == draw_state.vertex_buffer.count;
        if (indexed == deferred_indexed && same_range &&
            instance == draw_state.base_instance + draw_state.instance_count) {
            ++draw_state.instance_count;
            if (instance_index == 1) {
                NX2_INST_COUNT(InstLoops);
            }
            return;
        }
        NX2_INST_COUNT(InstSplitParams);
        DrawDeferred(maxwell3d);
    }
    draw_state.base_instance = instance;
    draw_state.base_index = regs.global_base_vertex_index;
    if (indexed) {
        draw_state.index_buffer = regs.index_buffer;
    } else {
        draw_state.vertex_buffer = regs.vertex_buffer;
    }
    deferred_indexed = indexed;
    draw_state.instance_count = 1;
    if (!subsequent) {
        return;
    }
    if (!hold_first && instance_index == 1) {
        // A loop outside a macro call: END drew the first instance at once. It is drawn again
        // here, because a shader's instance ID counts from the start of the batch.
        --draw_state.base_instance;
        draw_state.instance_count = 2;
        NX2_INST_COUNT(InstLoopsDirect);
    } else {
        NX2_INST_COUNT(InstSplits);
    }
}

bool Maxwell3D::DrawManager::IsInstanceLoopMethod(u32 method) noexcept {
    switch (method) {
    case MAXWELL3D_REG_INDEX(draw.begin):
    case MAXWELL3D_REG_INDEX(draw.end):
    case MAXWELL3D_REG_INDEX(vertex_buffer.first):
    case MAXWELL3D_REG_INDEX(vertex_buffer.count):
    case MAXWELL3D_REG_INDEX(index_buffer.first):
    case MAXWELL3D_REG_INDEX(index_buffer.count):
    case MAXWELL3D_REG_INDEX(index_buffer32_first):
    case MAXWELL3D_REG_INDEX(index_buffer16_first):
    case MAXWELL3D_REG_INDEX(index_buffer8_first):
    case MAXWELL3D_REG_INDEX(index_buffer32_subsequent):
    case MAXWELL3D_REG_INDEX(index_buffer16_subsequent):
    case MAXWELL3D_REG_INDEX(index_buffer8_subsequent):
    case MAXWELL3D_REG_INDEX(draw_inline_index):
    case MAXWELL3D_REG_INDEX(inline_index_2x16.count):
    case MAXWELL3D_REG_INDEX(inline_index_2x16.even):
    case MAXWELL3D_REG_INDEX(inline_index_4x8.count):
    case MAXWELL3D_REG_INDEX(inline_index_4x8.index0):
    case MAXWELL3D_REG_INDEX(vertex_array_instance_first):
    case MAXWELL3D_REG_INDEX(vertex_array_instance_subsequent):
        return true;
    default:
        return false;
    }
}

void Maxwell3D::DrawManager::DrawArray(Maxwell3D& maxwell3d, Maxwell3D::Regs::PrimitiveTopology topology, u32 vertex_first, u32 vertex_count, u32 base_instance, u32 num_instances) {
    maxwell3d.prep_draw_touched = true;
    draw_state.topology = topology;
    draw_state.vertex_buffer.first = vertex_first;
    draw_state.vertex_buffer.count = vertex_count;
    draw_state.base_instance = base_instance;
    ProcessDraw(maxwell3d, false, num_instances);
}

void Maxwell3D::DrawManager::DrawArrayInstanced(Maxwell3D& maxwell3d, Maxwell3D::Regs::PrimitiveTopology topology, u32 vertex_first, u32 vertex_count, bool subsequent) {
    DrawDeferred(maxwell3d);
    instance_index = subsequent ? instance_index + 1 : 0;
    draw_state.topology = topology;
    draw_state.vertex_buffer.first = vertex_first;
    draw_state.vertex_buffer.count = vertex_count;
    draw_state.base_instance = instance_index;
    draw_state.draw_mode = DrawMode::General;
    ProcessDraw(maxwell3d, false, 1);
}

void Maxwell3D::DrawManager::DrawIndex(Maxwell3D& maxwell3d, Maxwell3D::Regs::PrimitiveTopology topology, u32 index_first, u32 index_count, u32 base_index, u32 base_instance, u32 num_instances) {
    maxwell3d.prep_draw_touched = true;
    draw_state.topology = topology;
    draw_state.index_buffer = maxwell3d.regs.index_buffer;
    draw_state.index_buffer.first = index_first;
    draw_state.index_buffer.count = index_count;
    draw_state.base_index = base_index;
    draw_state.base_instance = base_instance;
    ProcessDraw(maxwell3d, true, num_instances);
    maxwell3d.dirty.flags[VideoCommon::Dirty::IndexBuffer] = true; // (as in DrawIndexSmall)
}

void Maxwell3D::DrawManager::DrawArrayIndirect(Maxwell3D& maxwell3d, Maxwell3D::Regs::PrimitiveTopology topology) {
    maxwell3d.prep_draw_touched = true;
    draw_state.topology = topology;
    ProcessDrawIndirect(maxwell3d);
}

void Maxwell3D::DrawManager::DrawIndexedIndirect(Maxwell3D& maxwell3d, Maxwell3D::Regs::PrimitiveTopology topology,
                                               u32 index_first, u32 index_count) {
    maxwell3d.prep_draw_touched = true;
    draw_state.topology = topology;
    draw_state.index_buffer = maxwell3d.regs.index_buffer;
    draw_state.index_buffer.first = index_first;
    draw_state.index_buffer.count = index_count;
    ProcessDrawIndirect(maxwell3d);
}

void Maxwell3D::DrawManager::SetInlineIndexBuffer(Maxwell3D& maxwell3d, u32 index) {
    maxwell3d.PrepareNativeInstanceContinuation();
    DrawDeferred(maxwell3d);
    maxwell3d.prep_draw_touched = true;
    draw_state.inline_index_draw_indexes.push_back(u8(index & 0x000000ff));
    draw_state.inline_index_draw_indexes.push_back(u8((index & 0x0000ff00) >> 8));
    draw_state.inline_index_draw_indexes.push_back(u8((index & 0x00ff0000) >> 16));
    draw_state.inline_index_draw_indexes.push_back(u8((index & 0xff000000) >> 24));
    draw_state.draw_mode = DrawMode::InlineIndex;
}

void Maxwell3D::DrawManager::SetInlineIndexBuffer(Maxwell3D& maxwell3d, u32 method,
                                                  const u32* base_start, u32 amount) {
    maxwell3d.PrepareNativeInstanceContinuation();
    DrawDeferred(maxwell3d);
    maxwell3d.prep_draw_touched = true;
    auto& index_buffer = draw_state.inline_index_draw_indexes;
    switch (method) {
    case MAXWELL3D_REG_INDEX(draw_inline_index): {
        const auto* const bytes = reinterpret_cast<const u8*>(base_start);
        index_buffer.insert(index_buffer.end(), bytes, bytes + size_t(amount) * sizeof(u32));
        break;
    }
    case MAXWELL3D_REG_INDEX(inline_index_2x16.even): {
        const size_t offset = index_buffer.size();
        index_buffer.resize(offset + size_t(amount) * 2 * sizeof(u32));
        u8* dst = index_buffer.data() + offset;
        for (u32 i = 0; i < amount; ++i) {
            const u32 word = base_start[i];
            const u32 indexes[2]{word & 0xFFFF, word >> 16};
            std::memcpy(dst, indexes, sizeof(indexes));
            dst += sizeof(indexes);
        }
        break;
    }
    case MAXWELL3D_REG_INDEX(inline_index_4x8.index0): {
        const size_t offset = index_buffer.size();
        index_buffer.resize(offset + size_t(amount) * 4 * sizeof(u32));
        u8* dst = index_buffer.data() + offset;
        for (u32 i = 0; i < amount; ++i) {
            const u32 word = base_start[i];
            const u32 indexes[4]{word & 0xFF, (word >> 8) & 0xFF, (word >> 16) & 0xFF,
                                 word >> 24};
            std::memcpy(dst, indexes, sizeof(indexes));
            dst += sizeof(indexes);
        }
        break;
    }
    }
    draw_state.draw_mode = DrawMode::InlineIndex;
}

void Maxwell3D::DrawManager::DrawBegin(Maxwell3D& maxwell3d) {
    auto reset_instance_count = maxwell3d.regs.draw.instance_id == Maxwell3D::Regs::Draw::InstanceId::First;
    maxwell3d.PrepareNativeDrawBegin(reset_instance_count);
    auto increment_instance_count = maxwell3d.regs.draw.instance_id == Maxwell3D::Regs::Draw::InstanceId::Subsequent;
    if (reset_instance_count || draw_state.topology != maxwell3d.regs.draw.topology) {
        DrawDeferred(maxwell3d);
    }
    if (reset_instance_count) {
        instance_index = 0;
        draw_state.draw_mode = DrawMode::General;
    } else if (increment_instance_count) {
        instance_index++;
        draw_state.draw_mode = DrawMode::Instance;
    }
    draw_state.topology = maxwell3d.regs.draw.topology;
}

void Maxwell3D::DrawManager::DrawEnd(Maxwell3D& maxwell3d) {
    maxwell3d.PrepareNativeDrawEnd();
    switch (draw_state.draw_mode) {
    case DrawMode::Instance:
        DeferInstance(maxwell3d);
        break;
    case DrawMode::General:
        if (hold_first) {
            DeferInstance(maxwell3d);
            break;
        }
        draw_state.base_instance = maxwell3d.regs.global_base_instance_index;
        draw_state.base_index = maxwell3d.regs.global_base_vertex_index;
        if (draw_state.draw_indexed) {
            draw_state.index_buffer = maxwell3d.regs.index_buffer;
            ProcessDraw(maxwell3d, true, 1);
        } else {
            draw_state.vertex_buffer = maxwell3d.regs.vertex_buffer;
            ProcessDraw(maxwell3d, false, 1);
        }
        draw_state.draw_indexed = false;
        break;
    case DrawMode::InlineIndex:
        draw_state.base_instance = maxwell3d.regs.global_base_instance_index;
        draw_state.base_index = maxwell3d.regs.global_base_vertex_index;
        draw_state.index_buffer = maxwell3d.regs.index_buffer;
        // The inline upload starts at byte zero, independent of the last memory draw.
        draw_state.index_buffer.first = 0;
        draw_state.index_buffer.count = u32(draw_state.inline_index_draw_indexes.size() / 4);
        draw_state.index_buffer.format = Maxwell3D::Regs::IndexFormat::UnsignedInt;
        maxwell3d.dirty.flags[VideoCommon::Dirty::IndexBuffer] = true;
        ProcessDraw(maxwell3d, true, 1);
        maxwell3d.dirty.flags[VideoCommon::Dirty::IndexBuffer] = true; // (as in DrawIndexSmall)
        draw_state.inline_index_draw_indexes.clear();
        draw_state.draw_mode = DrawMode::General;
        draw_state.draw_indexed = false;
        break;
    }
}

void Maxwell3D::DrawManager::DrawBeginEnd(Maxwell3D& maxwell3d, bool indexed) {
    using InstanceId = Maxwell3D::Regs::Draw::InstanceId;
    const auto& regs = maxwell3d.regs;
    const auto& draw = regs.draw_begin_end;
    const auto id = static_cast<InstanceId>(draw.instance_id.Value());
    maxwell3d.PrepareNativeDrawBegin(id == InstanceId::First);
    // Written by GPU commands and not known here yet: the first vertex and count of an array draw,
    // which this one has registers of its own for, and the bases it reads.
    const bool was_indexed = std::exchange(draw_state.draw_indexed, true);
    maxwell3d.PrepareNativeDrawEnd();
    draw_state.draw_indexed = was_indexed;
    DrawDeferred(maxwell3d);
    if (draw.split_mode != 0) [[unlikely]] {
        static u32 logged{};
        if (logged++ < 4) {
            LOG_WARNING(HW_GPU, "Draw in open pieces (split mode {}) drawn as a whole one", draw.split_mode.Value());
        }
    }
    if (id == InstanceId::First) {
        instance_index = 0;
    } else if (id == InstanceId::Subsequent) {
        ++instance_index;
    }
    draw_state.draw_mode = DrawMode::General;
    const u32 instances = draw.instance_iterate ? draw.instance_count : 1;
    const u32 count = indexed ? draw.index_count : draw.vertex_count;
    if (count == 0 || instances == 0) {
        return;
    }
    const auto topology = static_cast<Maxwell3D::Regs::PrimitiveTopology>(draw.topology.Value());
    const u32 base_instance = (draw.ignore_base_instance ? 0 : regs.global_base_instance_index) + instance_index;
    if (indexed) {
        maxwell3d.dirty.flags[VideoCommon::Dirty::IndexBuffer] = true;
        DrawIndex(maxwell3d, topology, draw.index_first, count,
                  draw.ignore_base_vertex ? 0 : regs.global_base_vertex_index, base_instance, instances);
    } else {
        DrawArray(maxwell3d, topology, draw.vertex_first, count, base_instance, instances);
    }
    instance_index += instances - 1;
}

void Maxwell3D::DrawManager::DrawIndexSmall(Maxwell3D& maxwell3d, u32 argument) {
    DrawDeferred(maxwell3d);
    Maxwell3D::Regs::IndexBufferSmall index_small_params{argument};
    draw_state.base_instance = maxwell3d.regs.global_base_instance_index;
    draw_state.base_index = maxwell3d.regs.global_base_vertex_index;
    draw_state.index_buffer = maxwell3d.regs.index_buffer;
    draw_state.index_buffer.first = index_small_params.first;
    draw_state.index_buffer.count = index_small_params.count;
    draw_state.topology = index_small_params.topology;
    maxwell3d.dirty.flags[VideoCommon::Dirty::IndexBuffer] = true;
    ProcessDraw(maxwell3d, true, 1);
    // What is bound now are not the registers' indices. The next draw of those may write no register.
    maxwell3d.dirty.flags[VideoCommon::Dirty::IndexBuffer] = true;
}

void Maxwell3D::DrawManager::DrawTexture(Maxwell3D& maxwell3d) {
    draw_texture_state.dst_x0 = f32(maxwell3d.regs.draw_texture.dst_x0) / 4096.f;
    draw_texture_state.dst_y0 = f32(maxwell3d.regs.draw_texture.dst_y0) / 4096.f;
    const auto dst_width = f32(maxwell3d.regs.draw_texture.dst_width) / 4096.f;
    const auto dst_height = f32(maxwell3d.regs.draw_texture.dst_height) / 4096.f;
    const bool lower_left{maxwell3d.regs.window_origin.mode != Maxwell3D::Regs::WindowOrigin::Mode::UpperLeft};
    if (lower_left) {
        draw_texture_state.dst_y0 = f32(maxwell3d.regs.surface_clip.height) - draw_texture_state.dst_y0;
    }
    draw_texture_state.dst_x1 = draw_texture_state.dst_x0 + dst_width;
    draw_texture_state.dst_y1 = draw_texture_state.dst_y0 + dst_height;
    draw_texture_state.src_x0 = f32(maxwell3d.regs.draw_texture.src_x0) / 4096.f;
    draw_texture_state.src_y0 = f32(maxwell3d.regs.draw_texture.src_y0) / 4096.f;
    draw_texture_state.src_x1 = (f32(maxwell3d.regs.draw_texture.dx_du) / 4294967296.f) * dst_width + draw_texture_state.src_x0;
    draw_texture_state.src_y1 = (f32(maxwell3d.regs.draw_texture.dy_dv) / 4294967296.f) * dst_height + draw_texture_state.src_y0;
    draw_texture_state.src_sampler = maxwell3d.regs.draw_texture.src_sampler;
    draw_texture_state.src_texture = maxwell3d.regs.draw_texture.src_texture;
    maxwell3d.rasterizer->DrawTexture();
}

void Maxwell3D::DrawManager::UpdateTopology(Maxwell3D& maxwell3d) {
    switch (maxwell3d.regs.primitive_topology_control) {
    case Maxwell3D::Regs::PrimitiveTopologyControl::UseInBeginMethods:
        break;
    case Maxwell3D::Regs::PrimitiveTopologyControl::UseSeparateState:
        switch (maxwell3d.regs.topology_override) {
        case Maxwell3D::Regs::PrimitiveTopologyOverride::None:
            break;
        case Maxwell3D::Regs::PrimitiveTopologyOverride::Points:
            draw_state.topology = Maxwell3D::Regs::PrimitiveTopology::Points;
            break;
        case Maxwell3D::Regs::PrimitiveTopologyOverride::Lines:
            draw_state.topology = Maxwell3D::Regs::PrimitiveTopology::Lines;
            break;
        case Maxwell3D::Regs::PrimitiveTopologyOverride::LineStrip:
            draw_state.topology = Maxwell3D::Regs::PrimitiveTopology::LineStrip;
            break;
        default:
            draw_state.topology = Maxwell3D::Regs::PrimitiveTopology(maxwell3d.regs.topology_override);
            break;
        }
        break;
    }
}

void Maxwell3D::DrawManager::ProcessDraw(Maxwell3D& maxwell3d, bool draw_indexed, u32 instance_count) {
    LOG_TRACE(HW_GPU, "called, topology={}, count={}", draw_state.topology, draw_indexed ? draw_state.index_buffer.count : draw_state.vertex_buffer.count);
    UpdateTopology(maxwell3d);
    if (maxwell3d.ShouldExecute()) {
        maxwell3d.rasterizer->Draw(draw_indexed, instance_count);
    } else {
        Core::g_nx2_cond_dropped_draws.fetch_add(1, std::memory_order_relaxed);
        VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::CondDropped);
    }
    // The callers change the draw state after the draw (draw prep sends it again).
    maxwell3d.prep_draw_touched = true;
}

void Maxwell3D::DrawManager::ProcessDrawIndirect(Maxwell3D& maxwell3d) {
    LOG_TRACE(HW_GPU, "called, topology={}, is_indexed={}, includes_count={}, buffer_size={}, max_draw_count={}", draw_state.topology, indirect_state.is_indexed, indirect_state.include_count, indirect_state.buffer_size, indirect_state.max_draw_counts);
    UpdateTopology(maxwell3d);
    if (maxwell3d.ShouldExecute()) {
        maxwell3d.rasterizer->DrawIndirect();
    } else {
        Core::g_nx2_cond_dropped_draws.fetch_add(1, std::memory_order_relaxed);
        VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::CondDropped);
    }
    maxwell3d.prep_draw_touched = true;
}
} // namespace Tegra::Engines
