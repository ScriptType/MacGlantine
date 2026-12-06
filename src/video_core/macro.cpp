// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2020 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdlib>
#include <unordered_set>
#include <cstring>
#include <fstream>
#include <optional>
#include <span>

#include <fstream>
#include <variant>

#ifdef ARCHITECTURE_x86_64
#include "common/x64/xbyak.h"
#include "video_core/macro_turing_jit.h"
#elif defined(ARCHITECTURE_arm64)
#include "video_core/macro_turing_jit_arm64.h"
#include "video_core/nx2_perf_counters.h"
#endif

#include "common/assert.h"
#include "common/scope_exit.h"
#include "common/fs/fs.h"
#include "common/fs/path_util.h"
#include "common/settings.h"
#include "common/container_hash.h"
#include "video_core/draw_prep.h"
#include "video_core/engines/maxwell_3d.h"
#include "video_core/engines/maxwell_3d.h"
#include "video_core/dirty_flags.h"
#include "video_core/memory_manager.h"
#include "video_core/rasterizer_interface.h"
#include "video_core/macro.h"

#include "common/assert.h"
#include "common/bit_field.h"
#include "common/logging.h"
#include "video_core/engines/maxwell_3d.h"
#include "video_core/nx2_perf_counters.h"
#include "video_core/nx2_profile.h"

namespace Tegra {

using Maxwell3D = Engines::Maxwell3D;

namespace {

bool IsTopologySafe(Maxwell3D::Regs::PrimitiveTopology topology) {
    switch (topology) {
    case Maxwell3D::Regs::PrimitiveTopology::Points:
    case Maxwell3D::Regs::PrimitiveTopology::Lines:
    case Maxwell3D::Regs::PrimitiveTopology::LineLoop:
    case Maxwell3D::Regs::PrimitiveTopology::LineStrip:
    case Maxwell3D::Regs::PrimitiveTopology::Triangles:
    case Maxwell3D::Regs::PrimitiveTopology::TriangleStrip:
    case Maxwell3D::Regs::PrimitiveTopology::TriangleFan:
    case Maxwell3D::Regs::PrimitiveTopology::LinesAdjacency:
    case Maxwell3D::Regs::PrimitiveTopology::LineStripAdjacency:
    case Maxwell3D::Regs::PrimitiveTopology::TrianglesAdjacency:
    case Maxwell3D::Regs::PrimitiveTopology::TriangleStripAdjacency:
    case Maxwell3D::Regs::PrimitiveTopology::Patches:
        return true;
    case Maxwell3D::Regs::PrimitiveTopology::Quads:
    case Maxwell3D::Regs::PrimitiveTopology::QuadStrip:
    case Maxwell3D::Regs::PrimitiveTopology::Polygon:
    default:
        return false;
    }
}

} // Anonymous namespace

void HLE_DrawArraysIndirect::Execute(Core::System& system, Engines::Maxwell3D& maxwell3d, std::span<const u32> parameters, [[maybe_unused]] u32 method) {
    auto topology = static_cast<Maxwell3D::Regs::PrimitiveTopology>(parameters[0]);
    if (!maxwell3d.AnyParametersDirty() || !IsTopologySafe(topology)) {
        Fallback(system, maxwell3d, parameters);
        return;
    }

    auto& params = maxwell3d.draw_manager.indirect_state;
    params.is_byte_count = false;
    params.is_indexed = false;
    params.include_count = false;
    params.count_start_address = 0;
    params.indirect_start_address = maxwell3d.GetMacroAddress(1);
    params.buffer_size = 4 * sizeof(u32);
    params.max_draw_counts = 1;
    params.stride = 0;

    if (extended) {
        maxwell3d.engine_state = Maxwell3D::EngineHint::OnHLEMacro;
        maxwell3d.SetHLEReplacementAttributeType(0, 0x640, Maxwell3D::HLEReplacementAttributeType::BaseInstance);
    }

    maxwell3d.draw_manager.DrawArrayIndirect(maxwell3d, topology);

    if (extended) {
        maxwell3d.engine_state = Maxwell3D::EngineHint::None;
        maxwell3d.replace_table.clear();
    }
}
void HLE_DrawArraysIndirect::Fallback(Core::System& system, Engines::Maxwell3D& maxwell3d, std::span<const u32> parameters) {
    SCOPE_EXIT {
        if (extended) {
            maxwell3d.engine_state = Maxwell3D::EngineHint::None;
            maxwell3d.replace_table.clear();
        }
    };
    maxwell3d.RefreshParameters();
    const u32 instance_count = (maxwell3d.GetRegisterValue(0xD1B) & parameters[2]);
    auto topology = Maxwell3D::Regs::PrimitiveTopology(parameters[0]);
    const u32 vertex_first = parameters[3];
    const u32 vertex_count = parameters[1];
    if (!IsTopologySafe(topology) && size_t(maxwell3d.GetMaxCurrentVertices()) < size_t(vertex_first) + size_t(vertex_count)) {
        ASSERT(false && "Faulty draw!");
        return;
    }
    const u32 base_instance = parameters[4];
    if (extended) {
        maxwell3d.regs.global_base_instance_index = base_instance;
        maxwell3d.engine_state = Maxwell3D::EngineHint::OnHLEMacro;
        maxwell3d.SetHLEReplacementAttributeType(0, 0x640, Maxwell3D::HLEReplacementAttributeType::BaseInstance);
    }
    maxwell3d.draw_manager.DrawArray(maxwell3d, topology, vertex_first, vertex_count, base_instance, instance_count);
    if (extended) {
        maxwell3d.regs.global_base_instance_index = 0;
        maxwell3d.engine_state = Maxwell3D::EngineHint::None;
        maxwell3d.replace_table.clear();
    }
}

void HLE_DrawIndexedIndirect::Execute(Core::System& system, Engines::Maxwell3D& maxwell3d, std::span<const u32> parameters, [[maybe_unused]] u32 method) {
    auto topology = static_cast<Maxwell3D::Regs::PrimitiveTopology>(parameters[0]);
    if (!maxwell3d.AnyParametersDirty() || !IsTopologySafe(topology)) {
        Fallback(system, maxwell3d, parameters);
        return;
    }

    const u32 estimate = u32(maxwell3d.EstimateIndexBufferSize());
    const u32 element_base = parameters[4];
    const u32 base_instance = parameters[5];
    maxwell3d.regs.vertex_id_base = element_base;
    maxwell3d.regs.global_base_vertex_index = element_base;
    maxwell3d.regs.global_base_instance_index = base_instance;
    maxwell3d.dirty.flags[VideoCommon::Dirty::IndexBuffer] = true;
    if (extended) {
        maxwell3d.engine_state = Maxwell3D::EngineHint::OnHLEMacro;
        maxwell3d.SetHLEReplacementAttributeType(0, 0x640, Maxwell3D::HLEReplacementAttributeType::BaseVertex);
        maxwell3d.SetHLEReplacementAttributeType(0, 0x644, Maxwell3D::HLEReplacementAttributeType::BaseInstance);
    }
    auto& params = maxwell3d.draw_manager.indirect_state;
    params.is_byte_count = false;
    params.is_indexed = true;
    params.include_count = false;
    params.count_start_address = 0;
    params.indirect_start_address = maxwell3d.GetMacroAddress(1);
    params.buffer_size = 5 * sizeof(u32);
    params.max_draw_counts = 1;
    params.stride = 0;
    maxwell3d.dirty.flags[VideoCommon::Dirty::IndexBuffer] = true;
    maxwell3d.draw_manager.DrawIndexedIndirect(maxwell3d, topology, 0, estimate);
    maxwell3d.regs.vertex_id_base = 0x0;
    maxwell3d.regs.global_base_vertex_index = 0x0;
    maxwell3d.regs.global_base_instance_index = 0x0;
    if (extended) {
        maxwell3d.engine_state = Maxwell3D::EngineHint::None;
        maxwell3d.replace_table.clear();
    }
}
void HLE_DrawIndexedIndirect::Fallback(Core::System& system, Engines::Maxwell3D& maxwell3d, std::span<const u32> parameters) {
    maxwell3d.RefreshParameters();
    const u32 instance_count = (maxwell3d.GetRegisterValue(0xD1B) & parameters[2]);
    const u32 element_base = parameters[4];
    const u32 base_instance = parameters[5];
    maxwell3d.regs.vertex_id_base = element_base;
    maxwell3d.regs.global_base_vertex_index = element_base;
    maxwell3d.regs.global_base_instance_index = base_instance;
    maxwell3d.dirty.flags[VideoCommon::Dirty::IndexBuffer] = true;
    if (extended) {
        maxwell3d.engine_state = Maxwell3D::EngineHint::OnHLEMacro;
        maxwell3d.SetHLEReplacementAttributeType(0, 0x640, Maxwell3D::HLEReplacementAttributeType::BaseVertex);
        maxwell3d.SetHLEReplacementAttributeType(0, 0x644, Maxwell3D::HLEReplacementAttributeType::BaseInstance);
    }
    maxwell3d.draw_manager.DrawIndex(maxwell3d, Tegra::Maxwell3D::Regs::PrimitiveTopology(parameters[0]), parameters[3], parameters[1], element_base, base_instance, instance_count);
    maxwell3d.regs.vertex_id_base = 0x0;
    maxwell3d.regs.global_base_vertex_index = 0x0;
    maxwell3d.regs.global_base_instance_index = 0x0;
    if (extended) {
        maxwell3d.engine_state = Maxwell3D::EngineHint::None;
        maxwell3d.replace_table.clear();
    }
}
void HLE_MultiLayerClear::Execute(Core::System& system, Engines::Maxwell3D& maxwell3d, std::span<const u32> parameters, [[maybe_unused]] u32 method) {
    maxwell3d.RefreshParameters();
    ASSERT(parameters.size() == 1);

    const Maxwell3D::Regs::ClearSurface clear_params{parameters[0]};
    const u32 rt_index = clear_params.RT;
    const u32 num_layers = maxwell3d.regs.rt[rt_index].depth;
    ASSERT(clear_params.layer == 0);

    maxwell3d.regs.clear_surface.raw = clear_params.raw;
    maxwell3d.draw_manager.Clear(maxwell3d, num_layers);
}
void HLE_MultiDrawIndexedIndirectCount::Execute(Core::System& system, Engines::Maxwell3D& maxwell3d, std::span<const u32> parameters, [[maybe_unused]] u32 method) {
    const auto topology = Maxwell3D::Regs::PrimitiveTopology(parameters[2]);
    if (IsTopologySafe(topology)) {
        const u32 start_indirect = parameters[0];
        const u32 end_indirect = parameters[1];
        if (start_indirect >= end_indirect) {
            // Nothing to do.
            return;
        }
        const u32 padding = parameters[3]; // padding is in words
        // size of each indirect segment
        const u32 indirect_words = 5 + padding;
        const u32 stride = indirect_words * sizeof(u32);
        const std::size_t draw_count = end_indirect - start_indirect;
        const u32 estimate = u32(maxwell3d.EstimateIndexBufferSize());
        maxwell3d.dirty.flags[VideoCommon::Dirty::IndexBuffer] = true;
        auto& params = maxwell3d.draw_manager.indirect_state;
        params.is_byte_count = false;
        params.is_indexed = true;
        params.include_count = true;
        params.count_start_address = maxwell3d.GetMacroAddress(4);
        params.indirect_start_address = maxwell3d.GetMacroAddress(5);
        params.buffer_size = stride * draw_count;
        params.max_draw_counts = draw_count;
        params.stride = stride;
        maxwell3d.dirty.flags[VideoCommon::Dirty::IndexBuffer] = true;
        maxwell3d.engine_state = Maxwell3D::EngineHint::OnHLEMacro;
        maxwell3d.SetHLEReplacementAttributeType(0, 0x640, Maxwell3D::HLEReplacementAttributeType::BaseVertex);
        maxwell3d.SetHLEReplacementAttributeType(0, 0x644, Maxwell3D::HLEReplacementAttributeType::BaseInstance);
        maxwell3d.SetHLEReplacementAttributeType(0, 0x648, Maxwell3D::HLEReplacementAttributeType::DrawID);
        maxwell3d.draw_manager.DrawIndexedIndirect(maxwell3d, topology, 0, estimate);
        maxwell3d.engine_state = Maxwell3D::EngineHint::None;
        maxwell3d.replace_table.clear();
    } else {
        Fallback(system, maxwell3d, parameters);
    }
}
void HLE_MultiDrawIndexedIndirectCount::Fallback(Core::System& system, Engines::Maxwell3D& maxwell3d, std::span<const u32> parameters) {
    SCOPE_EXIT {
        // Clean everything.
        maxwell3d.regs.vertex_id_base = 0x0;
        maxwell3d.engine_state = Maxwell3D::EngineHint::None;
        maxwell3d.replace_table.clear();
    };
    maxwell3d.RefreshParameters();
    const u32 start_indirect = parameters[0];
    const u32 end_indirect = parameters[1];
    if (start_indirect >= end_indirect) {
        // Nothing to do.
        return;
    }
    const auto topology = Maxwell3D::Regs::PrimitiveTopology(parameters[2]);
    const u32 padding = parameters[3];
    const std::size_t max_draws = parameters[4];
    const u32 indirect_words = 5 + padding;
    const std::size_t first_draw = start_indirect;
    const std::size_t effective_draws = end_indirect - start_indirect;
    const std::size_t last_draw = start_indirect + (std::min)(effective_draws, max_draws);
    for (std::size_t index = first_draw; index < last_draw; index++) {
        const std::size_t base = index * indirect_words + 5;
        const u32 base_vertex = parameters[base + 3];
        const u32 base_instance = parameters[base + 4];
        maxwell3d.regs.vertex_id_base = base_vertex;
        maxwell3d.engine_state = Maxwell3D::EngineHint::OnHLEMacro;
        maxwell3d.SetHLEReplacementAttributeType(0, 0x640, Maxwell3D::HLEReplacementAttributeType::BaseVertex);
        maxwell3d.SetHLEReplacementAttributeType(0, 0x644, Maxwell3D::HLEReplacementAttributeType::BaseInstance);
        maxwell3d.CallMethod(system, 0x8e3, 0x648, true);
        maxwell3d.CallMethod(system, 0x8e4, u32(index), true);
        maxwell3d.dirty.flags[VideoCommon::Dirty::IndexBuffer] = true;
        maxwell3d.draw_manager.DrawIndex(maxwell3d, topology, parameters[base + 2], parameters[base], base_vertex, base_instance, parameters[base + 1]);
    }
}
void HLE_DrawIndirectByteCount::Execute(Core::System& system, Engines::Maxwell3D& maxwell3d, std::span<const u32> parameters, [[maybe_unused]] u32 method) {
    const bool force = maxwell3d.Rasterizer().HasDrawTransformFeedback();
    if (force) {
        auto topology = Maxwell3D::Regs::PrimitiveTopology(parameters[0] & 0xFFFFU);
        auto& params = maxwell3d.draw_manager.indirect_state;
        params.is_byte_count = true;
        params.is_indexed = false;
        params.include_count = false;
        params.count_start_address = 0;
        params.indirect_start_address = maxwell3d.GetMacroAddress(2);
        params.buffer_size = 4;
        params.max_draw_counts = 1;
        params.stride = parameters[1];
        maxwell3d.regs.draw.begin = parameters[0];
        maxwell3d.regs.draw_auto_stride = parameters[1];
        maxwell3d.regs.draw_auto_byte_count = parameters[2];
        maxwell3d.draw_manager.DrawArrayIndirect(maxwell3d, topology);
    } else {
        Fallback(system, maxwell3d, parameters);
    }
}
void HLE_DrawIndirectByteCount::Fallback(Core::System& system, Engines::Maxwell3D& maxwell3d, std::span<const u32> parameters) {
    maxwell3d.RefreshParameters();
    maxwell3d.regs.draw.begin = parameters[0];
    maxwell3d.regs.draw_auto_stride = parameters[1];
    maxwell3d.regs.draw_auto_byte_count = parameters[2];
    maxwell3d.draw_manager.DrawArray(maxwell3d, maxwell3d.regs.draw.topology, 0, maxwell3d.regs.draw_auto_byte_count / maxwell3d.regs.draw_auto_stride, 0, 1);
}
void HLE_C713C83D8F63CCF3::Execute(Core::System& system, Engines::Maxwell3D& maxwell3d, std::span<const u32> parameters, [[maybe_unused]] u32 method) {
    maxwell3d.RefreshParameters();
    const u32 offset = (parameters[0] & 0x3FFFFFFF) << 2;
    const u32 address = maxwell3d.regs.shadow_scratch[24];
    auto& const_buffer = maxwell3d.regs.const_buffer;
    const_buffer.size = 0x7000;
    const_buffer.address_high = (address >> 24) & 0xFF;
    const_buffer.address_low = address << 8;
    const_buffer.offset = offset;
}
void HLE_D7333D26E0A93EDE::Execute(Core::System& system, Engines::Maxwell3D& maxwell3d, std::span<const u32> parameters, [[maybe_unused]] u32 method) {
    maxwell3d.RefreshParameters();
    const size_t index = parameters[0];
    const u32 address = maxwell3d.regs.shadow_scratch[42 + index];
    const u32 size = maxwell3d.regs.shadow_scratch[47 + index];
    auto& const_buffer = maxwell3d.regs.const_buffer;
    const_buffer.size = size;
    const_buffer.address_high = (address >> 24) & 0xFF;
    const_buffer.address_low = address << 8;
}
void HLE_BindShader::Execute(Core::System& system, Engines::Maxwell3D& maxwell3d, std::span<const u32> parameters, [[maybe_unused]] u32 method) {
    maxwell3d.RefreshParameters();
    auto& regs = maxwell3d.regs;
    const u32 index = parameters[0];
    if ((parameters[1] - regs.shadow_scratch[28 + index]) == 0) {
        return;
    }

    regs.pipelines[index & 0xF].offset = parameters[2];
    maxwell3d.dirty.flags[VideoCommon::Dirty::Shaders] = true;
    regs.shadow_scratch[28 + index] = parameters[1];
    regs.shadow_scratch[34 + index] = parameters[2];

    const u32 address = parameters[4];
    auto& const_buffer = regs.const_buffer;
    const_buffer.size = 0x10000;
    const_buffer.address_high = (address >> 24) & 0xFF;
    const_buffer.address_low = address << 8;

    const size_t bind_group_id = parameters[3] & 0x7F;
    auto& bind_group = regs.bind_groups[bind_group_id];
    bind_group.raw_config = 0x11;
    maxwell3d.ProcessCBBind(bind_group_id);
}
void HLE_SetRasterBoundingBox::Execute(Core::System& system, Engines::Maxwell3D& maxwell3d, std::span<const u32> parameters, [[maybe_unused]] u32 method) {
    maxwell3d.RefreshParameters();
    const u32 raster_mode = parameters[0];
    auto& regs = maxwell3d.regs;
    const u32 raster_enabled = maxwell3d.regs.conservative_raster_enable;
    const u32 scratch_data = maxwell3d.regs.shadow_scratch[52];
    regs.raster_bounding_box.raw = raster_mode & 0xFFFFF00F;
    regs.raster_bounding_box.pad.Assign(scratch_data & raster_enabled);
}
void HLE_ClearConstBuffer::Execute(Core::System& system, Engines::Maxwell3D& maxwell3d, std::span<const u32> parameters, [[maybe_unused]] u32 method) {
    static constexpr std::array<u32, 0x7000> zeroes{}; //must be bigger than either 7000 or 5F00
    maxwell3d.RefreshParameters();
    auto& regs = maxwell3d.regs;
    regs.const_buffer.size = u32(base_size);
    regs.const_buffer.address_high = parameters[0];
    regs.const_buffer.address_low = parameters[1];
    regs.const_buffer.offset = 0;
    maxwell3d.ProcessCBMultiData(zeroes.data(), parameters[2] * 4);
}
void HLE_ClearMemory::Execute(Core::System& system, Engines::Maxwell3D& maxwell3d, std::span<const u32> parameters, [[maybe_unused]] u32 method) {
    maxwell3d.RefreshParameters();
    const u32 needed_memory = parameters[2] / sizeof(u32);
    if (needed_memory > zero_memory.size()) {
        zero_memory.resize(needed_memory, 0);
    }
    auto& regs = maxwell3d.regs;
    regs.upload.line_length_in = parameters[2];
    regs.upload.line_count = 1;
    regs.upload.dest.address_high = parameters[0];
    regs.upload.dest.address_low = parameters[1];
    maxwell3d.CallMethod(system, size_t(MAXWELL3D_REG_INDEX(launch_dma)), 0x1011, true);
    maxwell3d.CallMultiMethod(system, size_t(MAXWELL3D_REG_INDEX(inline_data)), zero_memory.data(), needed_memory, needed_memory);
}
void HLE_TransformFeedbackSetup::Execute(Core::System& system, Engines::Maxwell3D& maxwell3d, std::span<const u32> parameters, [[maybe_unused]] u32 method) {
    maxwell3d.RefreshParameters();
    auto& regs = maxwell3d.regs;
    regs.transform_feedback_enabled = 1;
    regs.transform_feedback.buffers[0].start_offset = 0;
    regs.transform_feedback.buffers[1].start_offset = 0;
    regs.transform_feedback.buffers[2].start_offset = 0;
    regs.transform_feedback.buffers[3].start_offset = 0;
    regs.upload.line_length_in = 4;
    regs.upload.line_count = 1;
    regs.upload.dest.address_high = parameters[0];
    regs.upload.dest.address_low = parameters[1];
    maxwell3d.CallMethod(system, size_t(MAXWELL3D_REG_INDEX(launch_dma)), 0x1011, true);
    maxwell3d.CallMethod(system, size_t(MAXWELL3D_REG_INDEX(inline_data)), regs.transform_feedback.controls[0].stride, true);
    maxwell3d.Rasterizer().RegisterTransformFeedback(regs.upload.dest.Address());
}

#define HLE_MACRO_LIST \
    HLE_MACRO_ELEM(0x0D61FC9FAAC9FCADULL, HLE_DrawArraysIndirect, (false)) \
    HLE_MACRO_ELEM(0x8A4D173EB99A8603ULL, HLE_DrawArraysIndirect, (true)) \
    HLE_MACRO_ELEM(0x771BB18C62444DA0ULL, HLE_DrawIndexedIndirect, (false)) \
    HLE_MACRO_ELEM(0x0217920100488FF7ULL, HLE_DrawIndexedIndirect, (true)) \
    HLE_MACRO_ELEM(0x3F5E74B9C9A50164ULL, HLE_MultiDrawIndexedIndirectCount, ()) \
    HLE_MACRO_ELEM(0xEAD26C3E2109B06BULL, HLE_MultiLayerClear, ()) \
    HLE_MACRO_ELEM(0xC713C83D8F63CCF3ULL, HLE_C713C83D8F63CCF3, ()) \
    HLE_MACRO_ELEM(0xD7333D26E0A93EDEULL, HLE_D7333D26E0A93EDE, ()) \
    HLE_MACRO_ELEM(0xEB29B2A09AA06D38ULL, HLE_BindShader, ()) \
    HLE_MACRO_ELEM(0xDB1341DBEB4C8AF7ULL, HLE_SetRasterBoundingBox, ()) \
    HLE_MACRO_ELEM(0x6C97861D891EDf7EULL, HLE_ClearConstBuffer, (0x5F00)) \
    HLE_MACRO_ELEM(0xD246FDDF3A6173D7ULL, HLE_ClearConstBuffer, (0x7000)) \
    HLE_MACRO_ELEM(0xEE4D0004BEC8ECF4ULL, HLE_ClearMemory, ()) \
    HLE_MACRO_ELEM(0xFC0CF27F5FFAA661ULL, HLE_TransformFeedbackSetup, ()) \
    HLE_MACRO_ELEM(0xB5F74EDB717278ECULL, HLE_DrawIndirectByteCount, ()) \

// Allocates and returns a cached macro if the hash matches a known function.
[[nodiscard]] inline AnyCachedMacro GetHLEProgram(u64 hash) noexcept {
    // Compiler will make you a GREAT job at making an ad-hoc hash table :)
    switch (hash) {
#define HLE_MACRO_ELEM(HASH, TY, VAL) case HASH: return TY VAL;
    HLE_MACRO_LIST
#undef HLE_MACRO_ELEM
    default: return std::monostate{};
    }
}

void MacroInterpreterImpl::Execute(Core::System& system, Engines::Maxwell3D& maxwell3d, std::span<const u32> params, u32 method) {
    Reset();

    registers[1] = params[0];
    parameters.resize(params.size());
    std::memcpy(parameters.data(), params.data(), params.size() * sizeof(u32));

    // Execute the code until we hit an exit condition.
    bool keep_executing = true;
    while (keep_executing) {
        keep_executing = Step(system, maxwell3d, false);
    }

    // Assert the the macro used all the input parameters
    ASSERT(next_parameter_index == parameters.size());
}

/// Resets the execution engine state, zeroing registers, etc.
void MacroInterpreterImpl::Reset() {
    registers = {};
    pc = 0;
    delayed_pc = {};
    method_address.raw = 0;
    // Vector must hold its last indices otherwise chaos will ensue
    // The next parameter index starts at 1, because $r1 already has the value of the first
    // parameter.
    next_parameter_index = 1;
    carry_flag = false;
}

/// @brief Executes a single macro instruction located at the current program counter. Returns whether
/// the interpreter should keep running.
/// @param is_delay_slot Whether the current step is being executed due to a delay slot in a previous instruction.
bool MacroInterpreterImpl::Step(Core::System& system, Engines::Maxwell3D& maxwell3d, bool is_delay_slot) {
    u32 base_address = pc;

    Macro::Opcode opcode = GetOpcode();
    pc += 4;

    // Update the program counter if we were delayed
    if (delayed_pc) {
        ASSERT(is_delay_slot);
        pc = *delayed_pc;
        delayed_pc = {};
    }

    switch (opcode.operation) {
    case Macro::Operation::ALU: {
        u32 result = GetALUResult(opcode.alu_operation, GetRegister(opcode.src_a), GetRegister(opcode.src_b));
        ProcessResult(system, maxwell3d, opcode.result_operation, opcode.dst, result);
        break;
    }
    case Macro::Operation::AddImmediate: {
        ProcessResult(system, maxwell3d, opcode.result_operation, opcode.dst, GetRegister(opcode.src_a) + opcode.immediate);
        break;
    }
    case Macro::Operation::ExtractInsert: {
        u32 dst = GetRegister(opcode.src_a);
        u32 src = GetRegister(opcode.src_b);

        src = (src >> opcode.bf_src_bit) & opcode.GetBitfieldMask();
        dst &= ~(opcode.GetBitfieldMask() << opcode.bf_dst_bit);
        dst |= src << opcode.bf_dst_bit;
        ProcessResult(system, maxwell3d, opcode.result_operation, opcode.dst, dst);
        break;
    }
    case Macro::Operation::ExtractShiftLeftImmediate: {
        u32 dst = GetRegister(opcode.src_a);
        u32 src = GetRegister(opcode.src_b);

        u32 result = ((src >> dst) & opcode.GetBitfieldMask()) << opcode.bf_dst_bit;

        ProcessResult(system, maxwell3d, opcode.result_operation, opcode.dst, result);
        break;
    }
    case Macro::Operation::ExtractShiftLeftRegister: {
        u32 dst = GetRegister(opcode.src_a);
        u32 src = GetRegister(opcode.src_b);

        u32 result = ((src >> opcode.bf_src_bit) & opcode.GetBitfieldMask()) << dst;

        ProcessResult(system, maxwell3d, opcode.result_operation, opcode.dst, result);
        break;
    }
    case Macro::Operation::Read: {
        u32 result = Read(maxwell3d, GetRegister(opcode.src_a) + opcode.immediate);
        ProcessResult(system, maxwell3d, opcode.result_operation, opcode.dst, result);
        break;
    }
    case Macro::Operation::Branch: {
        ASSERT_MSG(!is_delay_slot, "Executing a branch in a delay slot is not valid");
        u32 value = GetRegister(opcode.src_a);
        bool taken = EvaluateBranchCondition(opcode.branch_condition, value);
        if (taken) {
            // Ignore the delay slot if the branch has the annul bit.
            if (opcode.branch_annul) {
                pc = base_address + opcode.GetBranchTarget();
                return true;
            }

            delayed_pc = base_address + opcode.GetBranchTarget();
            // Execute one more instruction due to the delay slot.
            return Step(system, maxwell3d, true);
        }
        break;
    }
    default:
        UNIMPLEMENTED_MSG("Unimplemented macro operation {}", opcode.operation.Value());
        break;
    }

    // An instruction with the Exit flag will not actually
    // cause an exit if it's executed inside a delay slot.
    if (opcode.is_exit && !is_delay_slot) {
        // Exit has a delay slot, execute the next instruction
        Step(system, maxwell3d, true);
        return false;
    }
    return true;
}

/// Calculates the result of an ALU operation. src_a OP src_b;
u32 MacroInterpreterImpl::GetALUResult(Macro::ALUOperation operation, u32 src_a, u32 src_b) {
    switch (operation) {
    case Macro::ALUOperation::Add: {
        const u64 result{static_cast<u64>(src_a) + src_b};
        carry_flag = result > 0xffffffff;
        return static_cast<u32>(result);
    }
    case Macro::ALUOperation::AddWithCarry: {
        const u64 result{static_cast<u64>(src_a) + src_b + (carry_flag ? 1ULL : 0ULL)};
        carry_flag = result > 0xffffffff;
        return static_cast<u32>(result);
    }
    case Macro::ALUOperation::Subtract: {
        const u64 result{static_cast<u64>(src_a) - src_b};
        carry_flag = result < 0x100000000;
        return static_cast<u32>(result);
    }
    case Macro::ALUOperation::SubtractWithBorrow: {
        const u64 result{static_cast<u64>(src_a) - src_b - (carry_flag ? 0ULL : 1ULL)};
        carry_flag = result < 0x100000000;
        return static_cast<u32>(result);
    }
    case Macro::ALUOperation::Xor:
        return src_a ^ src_b;
    case Macro::ALUOperation::Or:
        return src_a | src_b;
    case Macro::ALUOperation::And:
        return src_a & src_b;
    case Macro::ALUOperation::AndNot:
        return src_a & ~src_b;
    case Macro::ALUOperation::Nand:
        return ~(src_a & src_b);

    default:
        UNIMPLEMENTED_MSG("Unimplemented ALU operation {}", operation);
        return 0;
    }
}

/// Performs the result operation on the input result and stores it in the specified register (if necessary).
void MacroInterpreterImpl::ProcessResult(Core::System& system, Engines::Maxwell3D& maxwell3d, Macro::ResultOperation operation, u32 reg, u32 result) {
    switch (operation) {
    case Macro::ResultOperation::IgnoreAndFetch:
        // Fetch parameter and ignore result.
        SetRegister(reg, FetchParameter());
        break;
    case Macro::ResultOperation::Move:
        // Move result.
        SetRegister(reg, result);
        break;
    case Macro::ResultOperation::MoveAndSetMethod:
        // Move result and use as Method Address.
        SetRegister(reg, result);
        SetMethodAddress(result);
        break;
    case Macro::ResultOperation::FetchAndSend:
        // Fetch parameter and send result.
        SetRegister(reg, FetchParameter());
        Send(system, maxwell3d, result);
        break;
    case Macro::ResultOperation::MoveAndSend:
        // Move and send result.
        SetRegister(reg, result);
        Send(system, maxwell3d, result);
        break;
    case Macro::ResultOperation::FetchAndSetMethod:
        // Fetch parameter and use result as Method Address.
        SetRegister(reg, FetchParameter());
        SetMethodAddress(result);
        break;
    case Macro::ResultOperation::MoveAndSetMethodFetchAndSend:
        // Move result and use as Method Address, then fetch and send parameter.
        SetRegister(reg, result);
        SetMethodAddress(result);
        Send(system, maxwell3d, FetchParameter());
        break;
    case Macro::ResultOperation::MoveAndSetMethodSend:
        // Move result and use as Method Address, then send bits 12:17 of result.
        SetRegister(reg, result);
        SetMethodAddress(result);
        Send(system, maxwell3d, (result >> 12) & 0b111111);
        break;
    default:
        UNIMPLEMENTED_MSG("Unimplemented result operation {}", operation);
        break;
    }
}

/// Evaluates the branch condition and returns whether the branch should be taken or not.
bool MacroInterpreterImpl::EvaluateBranchCondition(Macro::BranchCondition cond, u32 value) const {
    switch (cond) {
    case Macro::BranchCondition::Zero:
        return value == 0;
    case Macro::BranchCondition::NotZero:
        return value != 0;
    }
    UNREACHABLE();
}

/// Reads an opcode at the current program counter location.
Macro::Opcode MacroInterpreterImpl::GetOpcode() const {
    ASSERT((pc % sizeof(u32)) == 0);
    ASSERT(pc < code.size() * sizeof(u32));
    return {code[pc / sizeof(u32)]};
}

/// Returns the specified register's value. Register 0 is hardcoded to always return 0.
u32 MacroInterpreterImpl::GetRegister(u32 register_id) const {
    return registers[register_id];
}

/// Sets the register to the input value.
void MacroInterpreterImpl::SetRegister(u32 register_id, u32 value) {
    // Register 0 is hardwired as the zero register.
    // Ensure no writes to it actually occur.
    if (register_id == 0)
        return;
    registers[register_id] = value;
}

/// Calls a GPU Engine method with the input parameter.
void MacroInterpreterImpl::Send(Core::System& system, Engines::Maxwell3D& maxwell3d, u32 value) {
    maxwell3d.CallMethod(system, method_address.address, value, true);
    // Increment the method address by the method increment.
    method_address.address.Assign(method_address.address.Value() + method_address.increment.Value());
}

/// Reads a GPU register located at the method address.
u32 MacroInterpreterImpl::Read(Engines::Maxwell3D& maxwell3d, u32 method) const {
    return maxwell3d.GetRegisterValue(method);
}

/// Returns the next parameter in the parameter queue.
u32 MacroInterpreterImpl::FetchParameter() {
    ASSERT(next_parameter_index < parameters.size());
    return parameters[next_parameter_index++];
}

#ifdef ARCHITECTURE_x86_64
namespace {
constexpr Xbyak::Reg64 STATE = Xbyak::util::rbx;
constexpr Xbyak::Reg32 RESULT = Xbyak::util::r10d;
constexpr Xbyak::Reg64 MAX_PARAMETER = Xbyak::util::r11;
constexpr Xbyak::Reg64 PARAMETERS = Xbyak::util::r12;
constexpr Xbyak::Reg32 METHOD_ADDRESS = Xbyak::util::r14d;
constexpr Xbyak::Reg64 BRANCH_HOLDER = Xbyak::util::r15;

constexpr std::bitset<32> PERSISTENT_REGISTERS = Common::X64::BuildRegSet({
    STATE,
    RESULT,
    MAX_PARAMETER,
    PARAMETERS,
    METHOD_ADDRESS,
    BRANCH_HOLDER,
});

// Arbitrarily chosen based on current booting games.
constexpr size_t MAX_CODE_SIZE = 0x10000;

std::bitset<32> PersistentCallerSavedRegs() {
    return PERSISTENT_REGISTERS & Common::X64::ABI_ALL_CALLER_SAVED;
}

/// @brief Must enforce W^X constraints, as we yet don't havea  global "NO_EXECUTE" support flag
/// the speed loss is minimal, and in fact may be negligible, however for your peace of mind
/// I simply included known OSes whom had W^X issues
#if defined(__OpenBSD__) || defined(__NetBSD__) || defined(__DragonFly__)
static const auto default_cg_mode = Xbyak::DontSetProtectRWE;
#else
static const auto default_cg_mode = nullptr; //Allow RWE
#endif

struct MacroJITx64Impl final : public Xbyak::CodeGenerator, public DynamicCachedMacro {
    explicit MacroJITx64Impl(Core::System& system, std::span<const u32> code_)
        : Xbyak::CodeGenerator(MAX_CODE_SIZE, default_cg_mode)
        , code{code_}
    {
        Compile(system);
    }

    void Execute(Core::System& system, Engines::Maxwell3D& maxwell3d, std::span<const u32> parameters, u32 method) override;

    void Compile_ALU(Core::System& system, Macro::Opcode opcode);
    void Compile_AddImmediate(Core::System& system, Macro::Opcode opcode);
    void Compile_ExtractInsert(Core::System& system, Macro::Opcode opcode);
    void Compile_ExtractShiftLeftImmediate(Core::System& system, Macro::Opcode opcode);
    void Compile_ExtractShiftLeftRegister(Core::System& system, Macro::Opcode opcode);
    void Compile_Read(Core::System& system, Macro::Opcode opcode);
    void Compile_Branch(Macro::Opcode opcode);

    void Optimizer_ScanFlags();
    void Compile(Core::System& system);
    bool Compile_NextInstruction(Core::System& system);
    Xbyak::Reg32 Compile_FetchParameter();
    Xbyak::Reg32 Compile_GetRegister(u32 index, Xbyak::Reg32 dst);
    void Compile_ProcessResult(Core::System& system, Macro::ResultOperation operation, u32 reg);
    void Compile_Send(Core::System& system, Xbyak::Reg32 value);
    Macro::Opcode GetOpCode() const;

    struct JITState {
        Engines::Maxwell3D* maxwell3d = nullptr;
        Core::System* system = nullptr;
        std::array<u32, Macro::NUM_MACRO_REGISTERS> registers{};
        u32 carry_flag{};
    };
    static_assert(offsetof(JITState, maxwell3d) == 0, "Maxwell3D is not at 0x0");
    using ProgramType = void (*)(JITState*, const u32*, const u32*);

    struct OptimizerState {
        bool can_skip_carry{};
        bool has_delayed_pc{};
        bool zero_reg_skip{};
        bool skip_dummy_addimmediate{};
        bool optimize_for_method_move{};
        bool enable_asserts{};
    };
    OptimizerState optimizer{};
    std::optional<Macro::Opcode> next_opcode{};
    ProgramType program{nullptr};
    std::array<Xbyak::Label, MAX_CODE_SIZE> labels;
    std::array<Xbyak::Label, MAX_CODE_SIZE> delay_skip;
    Xbyak::Label end_of_code{};
    bool is_delay_slot{};
    u32 pc{};
    std::span<const u32> code;
};

void MacroJITx64Impl::Execute(Core::System& system, Engines::Maxwell3D& maxwell3d, std::span<const u32> parameters, u32 method) {
    ASSERT_OR_EXECUTE(program != nullptr, { return; });
    JITState state{};
    state.maxwell3d = &maxwell3d;
    state.system = &system;
    state.registers = {};
    program(&state, parameters.data(), parameters.data() + parameters.size());
}

void MacroJITx64Impl::Compile_ALU(Core::System& system, Macro::Opcode opcode) {
    const bool is_a_zero = opcode.src_a == 0;
    const bool is_b_zero = opcode.src_b == 0;
    const bool valid_operation = !is_a_zero && !is_b_zero;
    [[maybe_unused]] const bool is_move_operation = !is_a_zero && is_b_zero;
    const bool has_zero_register = is_a_zero || is_b_zero;
    const bool no_zero_reg_skip = opcode.alu_operation == Macro::ALUOperation::AddWithCarry ||
                                  opcode.alu_operation == Macro::ALUOperation::SubtractWithBorrow;

    Xbyak::Reg32 src_a;
    Xbyak::Reg32 src_b;

    if (!optimizer.zero_reg_skip || no_zero_reg_skip) {
        src_a = Compile_GetRegister(opcode.src_a, RESULT);
        src_b = Compile_GetRegister(opcode.src_b, eax);
    } else {
        if (!is_a_zero) {
            src_a = Compile_GetRegister(opcode.src_a, RESULT);
        }
        if (!is_b_zero) {
            src_b = Compile_GetRegister(opcode.src_b, eax);
        }
    }

    bool has_emitted = false;

    switch (opcode.alu_operation) {
    case Macro::ALUOperation::Add:
        if (optimizer.zero_reg_skip) {
            if (valid_operation) {
                add(src_a, src_b);
            }
        } else {
            add(src_a, src_b);
        }

        if (!optimizer.can_skip_carry) {
            setc(byte[STATE + offsetof(JITState, carry_flag)]);
        }
        break;
    case Macro::ALUOperation::AddWithCarry:
        bt(dword[STATE + offsetof(JITState, carry_flag)], 0);
        adc(src_a, src_b);
        setc(byte[STATE + offsetof(JITState, carry_flag)]);
        break;
    case Macro::ALUOperation::Subtract:
        if (optimizer.zero_reg_skip) {
            if (valid_operation) {
                sub(src_a, src_b);
                has_emitted = true;
            }
        } else {
            sub(src_a, src_b);
            has_emitted = true;
        }
        if (!optimizer.can_skip_carry && has_emitted) {
            setc(byte[STATE + offsetof(JITState, carry_flag)]);
        }
        break;
    case Macro::ALUOperation::SubtractWithBorrow:
        bt(dword[STATE + offsetof(JITState, carry_flag)], 0);
        sbb(src_a, src_b);
        setc(byte[STATE + offsetof(JITState, carry_flag)]);
        break;
    case Macro::ALUOperation::Xor:
        if (optimizer.zero_reg_skip) {
            if (valid_operation) {
                xor_(src_a, src_b);
            }
        } else {
            xor_(src_a, src_b);
        }
        break;
    case Macro::ALUOperation::Or:
        if (optimizer.zero_reg_skip) {
            if (valid_operation) {
                or_(src_a, src_b);
            }
        } else {
            or_(src_a, src_b);
        }
        break;
    case Macro::ALUOperation::And:
        if (optimizer.zero_reg_skip) {
            if (!has_zero_register) {
                and_(src_a, src_b);
            }
        } else {
            and_(src_a, src_b);
        }
        break;
    case Macro::ALUOperation::AndNot:
        if (optimizer.zero_reg_skip) {
            if (!is_a_zero) {
                not_(src_b);
                and_(src_a, src_b);
            }
        } else {
            not_(src_b);
            and_(src_a, src_b);
        }
        break;
    case Macro::ALUOperation::Nand:
        if (optimizer.zero_reg_skip) {
            if (!is_a_zero) {
                and_(src_a, src_b);
                not_(src_a);
            }
        } else {
            and_(src_a, src_b);
            not_(src_a);
        }
        break;
    default:
        UNIMPLEMENTED_MSG("Unimplemented ALU operation {}", opcode.alu_operation.Value());
        break;
    }
    Compile_ProcessResult(system, opcode.result_operation, opcode.dst);
}

void MacroJITx64Impl::Compile_AddImmediate(Core::System& system, Macro::Opcode opcode) {
    if (optimizer.skip_dummy_addimmediate) {
        // Games tend to use this as an exit instruction placeholder. It's to encode an instruction
        // without doing anything. In our case we can just not emit anything.
        if (opcode.result_operation == Macro::ResultOperation::Move && opcode.dst == 0) {
            return;
        }
    }
    // Check for redundant moves
    if (optimizer.optimize_for_method_move &&
        opcode.result_operation == Macro::ResultOperation::MoveAndSetMethod) {
        if (next_opcode.has_value()) {
            const auto next = *next_opcode;
            if (next.result_operation == Macro::ResultOperation::MoveAndSetMethod &&
                opcode.dst == next.dst) {
                return;
            }
        }
    }
    if (optimizer.zero_reg_skip && opcode.src_a == 0) {
        if (opcode.immediate == 0) {
            xor_(RESULT, RESULT);
        } else {
            mov(RESULT, opcode.immediate);
        }
    } else {
        auto result = Compile_GetRegister(opcode.src_a, RESULT);
        if (opcode.immediate > 2) {
            add(result, opcode.immediate);
        } else if (opcode.immediate == 1) {
            inc(result);
        } else if (opcode.immediate < 0) {
            sub(result, opcode.immediate * -1);
        }
    }
    Compile_ProcessResult(system, opcode.result_operation, opcode.dst);
}

void MacroJITx64Impl::Compile_ExtractInsert(Core::System& system, Macro::Opcode opcode) {
    auto dst = Compile_GetRegister(opcode.src_a, RESULT);
    auto src = Compile_GetRegister(opcode.src_b, eax);

    const u32 mask = ~(opcode.GetBitfieldMask() << opcode.bf_dst_bit);
    and_(dst, mask);
    shr(src, opcode.bf_src_bit);
    and_(src, opcode.GetBitfieldMask());
    shl(src, opcode.bf_dst_bit);
    or_(dst, src);

    Compile_ProcessResult(system, opcode.result_operation, opcode.dst);
}

void MacroJITx64Impl::Compile_ExtractShiftLeftImmediate(Core::System& system, Macro::Opcode opcode) {
    const auto dst = Compile_GetRegister(opcode.src_a, ecx);
    const auto src = Compile_GetRegister(opcode.src_b, RESULT);

    shr(src, dst.cvt8());
    and_(src, opcode.GetBitfieldMask());
    shl(src, opcode.bf_dst_bit);

    Compile_ProcessResult(system, opcode.result_operation, opcode.dst);
}

void MacroJITx64Impl::Compile_ExtractShiftLeftRegister(Core::System& system, Macro::Opcode opcode) {
    const auto dst = Compile_GetRegister(opcode.src_a, ecx);
    const auto src = Compile_GetRegister(opcode.src_b, RESULT);

    shr(src, opcode.bf_src_bit);
    and_(src, opcode.GetBitfieldMask());
    shl(src, dst.cvt8());

    Compile_ProcessResult(system, opcode.result_operation, opcode.dst);
}

void MacroJITx64Impl::Compile_Read(Core::System& system, Macro::Opcode opcode) {
    if (optimizer.zero_reg_skip && opcode.src_a == 0) {
        if (opcode.immediate == 0) {
            xor_(RESULT, RESULT);
        } else {
            mov(RESULT, opcode.immediate);
        }
    } else {
        auto result = Compile_GetRegister(opcode.src_a, RESULT);
        if (opcode.immediate > 2) {
            add(result, opcode.immediate);
        } else if (opcode.immediate == 1) {
            inc(result);
        } else if (opcode.immediate < 0) {
            sub(result, opcode.immediate * -1);
        }
    }

    // Equivalent to Engines::Maxwell3D::GetRegisterValue:
    if (optimizer.enable_asserts) {
        Xbyak::Label pass_range_check;
        cmp(RESULT, static_cast<u32>(Engines::Maxwell3D::Regs::NUM_REGS));
        jb(pass_range_check);
        int3();
        L(pass_range_check);
    }
    mov(rax, qword[STATE + offsetof(JITState, maxwell3d)]);
    mov(RESULT, dword[rax + offsetof(Engines::Maxwell3D, regs) + offsetof(Engines::Maxwell3D::Regs, reg_array) + RESULT.cvt64() * sizeof(u32)]);
    Compile_ProcessResult(system, opcode.result_operation, opcode.dst);
}

static void MacroJIT_SendThunk(Core::System* system, Engines::Maxwell3D* maxwell3d, Macro::MethodAddress method_address, u32 value) {
    maxwell3d->CallMethod(*system, method_address.address, value, true);
}

void MacroJITx64Impl::Compile_Send(Core::System& system, Xbyak::Reg32 value) {
    Common::X64::ABI_PushRegistersAndAdjustStack(*this, PersistentCallerSavedRegs(), 0);
    mov(Common::X64::ABI_PARAM1, qword[STATE + offsetof(JITState, system)]);
    mov(Common::X64::ABI_PARAM2, qword[STATE + offsetof(JITState, maxwell3d)]);
    mov(Common::X64::ABI_PARAM3.cvt32(), METHOD_ADDRESS);
    mov(Common::X64::ABI_PARAM4.cvt32(), value);
    Common::X64::CallFarFunction(*this, &MacroJIT_SendThunk);
    Common::X64::ABI_PopRegistersAndAdjustStack(*this, PersistentCallerSavedRegs(), 0);

    Xbyak::Label dont_process{};
    // Get increment
    test(METHOD_ADDRESS, 0x3f000);
    // If zero, method address doesn't update
    je(dont_process);

    mov(ecx, METHOD_ADDRESS);
    and_(METHOD_ADDRESS, 0xfff);
    shr(ecx, 12);
    and_(ecx, 0x3f);
    lea(eax, ptr[rcx + METHOD_ADDRESS.cvt64()]);
    sal(ecx, 12);
    or_(eax, ecx);

    mov(METHOD_ADDRESS, eax);

    L(dont_process);
}

void MacroJITx64Impl::Compile_Branch(Macro::Opcode opcode) {
    ASSERT(!is_delay_slot && "Executing a branch in a delay slot is not valid");
    const s32 jump_address = s32(pc) + s32(opcode.GetBranchTarget() / sizeof(s32));

    Xbyak::Label end;
    auto value = Compile_GetRegister(opcode.src_a, eax);
    cmp(value, 0); // test(value, value);
    if (optimizer.has_delayed_pc) {
        switch (opcode.branch_condition) {
        case Macro::BranchCondition::Zero:
            jne(end, T_NEAR);
            break;
        case Macro::BranchCondition::NotZero:
            je(end, T_NEAR);
            break;
        }

        if (opcode.branch_annul) {
            xor_(BRANCH_HOLDER, BRANCH_HOLDER);
            jmp(labels[jump_address], T_NEAR);
        } else {
            Xbyak::Label handle_post_exit{};
            Xbyak::Label skip{};
            jmp(skip, T_NEAR);

            L(handle_post_exit);
            xor_(BRANCH_HOLDER, BRANCH_HOLDER);
            jmp(labels[jump_address], T_NEAR);

            L(skip);
            mov(BRANCH_HOLDER, handle_post_exit);
            jmp(delay_skip[pc], T_NEAR);
        }
    } else {
        switch (opcode.branch_condition) {
        case Macro::BranchCondition::Zero:
            je(labels[jump_address], T_NEAR);
            break;
        case Macro::BranchCondition::NotZero:
            jne(labels[jump_address], T_NEAR);
            break;
        }
    }

    L(end);
}

void MacroJITx64Impl::Optimizer_ScanFlags() {
    optimizer.can_skip_carry = true;
    optimizer.has_delayed_pc = false;
    for (auto raw_op : code) {
        Macro::Opcode op{};
        op.raw = raw_op;

        if (op.operation == Macro::Operation::ALU) {
            // Scan for any ALU operations which actually use the carry flag, if they don't exist in
            // our current code we can skip emitting the carry flag handling operations
            if (op.alu_operation == Macro::ALUOperation::AddWithCarry ||
                op.alu_operation == Macro::ALUOperation::SubtractWithBorrow) {
                optimizer.can_skip_carry = false;
            }
        }

        if (op.operation == Macro::Operation::Branch) {
            if (!op.branch_annul) {
                optimizer.has_delayed_pc = true;
            }
        }
    }
}

void MacroJITx64Impl::Compile(Core::System& system) {
    // Matching PROTECT_RE needed for W^X systems
    setProtectMode(Xbyak::CodeArray::ProtectMode::PROTECT_RW);
    labels.fill(Xbyak::Label());

    Common::X64::ABI_PushRegistersAndAdjustStack(*this, Common::X64::ABI_ALL_CALLEE_SAVED, 8);
    // JIT state
    mov(STATE, Common::X64::ABI_PARAM1);
    mov(PARAMETERS, Common::X64::ABI_PARAM2);
    mov(MAX_PARAMETER, Common::X64::ABI_PARAM3);
    xor_(RESULT, RESULT);
    xor_(METHOD_ADDRESS, METHOD_ADDRESS);
    xor_(BRANCH_HOLDER, BRANCH_HOLDER);

    mov(dword[STATE + offsetof(JITState, registers) + 4], Compile_FetchParameter());

    // Track get register for zero registers and mark it as no-op
    optimizer.zero_reg_skip = true;

    // AddImmediate tends to be used as a NOP instruction, if we detect this we can
    // completely skip the entire code path and no emit anything
    optimizer.skip_dummy_addimmediate = true;

    // SMO tends to emit a lot of unnecessary method moves, we can mitigate this by only emitting
    // one if our register isn't "dirty"
    optimizer.optimize_for_method_move = true;

    // Enable run-time assertions in JITted code
    optimizer.enable_asserts = false;

    // Check to see if we can skip emitting certain instructions
    Optimizer_ScanFlags();

    const u32 op_count = static_cast<u32>(code.size());
    for (u32 i = 0; i < op_count; i++) {
        if (i < op_count - 1) {
            pc = i + 1;
            next_opcode = GetOpCode();
        } else {
            next_opcode = {};
        }
        pc = i;
        Compile_NextInstruction(system);
    }

    L(end_of_code);

    Common::X64::ABI_PopRegistersAndAdjustStack(*this, Common::X64::ABI_ALL_CALLEE_SAVED, 8);
    ret();
    ready();
    setProtectMode(Xbyak::CodeArray::ProtectMode::PROTECT_RE);
    program = getCode<ProgramType>();
}

bool MacroJITx64Impl::Compile_NextInstruction(Core::System& system) {
    const auto opcode = GetOpCode();
    if (labels[pc].getAddress()) {
        return false;
    }

    L(labels[pc]);

    switch (opcode.operation) {
    case Macro::Operation::ALU:
        Compile_ALU(system, opcode);
        break;
    case Macro::Operation::AddImmediate:
        Compile_AddImmediate(system, opcode);
        break;
    case Macro::Operation::ExtractInsert:
        Compile_ExtractInsert(system, opcode);
        break;
    case Macro::Operation::ExtractShiftLeftImmediate:
        Compile_ExtractShiftLeftImmediate(system, opcode);
        break;
    case Macro::Operation::ExtractShiftLeftRegister:
        Compile_ExtractShiftLeftRegister(system, opcode);
        break;
    case Macro::Operation::Read:
        Compile_Read(system, opcode);
        break;
    case Macro::Operation::Branch:
        Compile_Branch(opcode);
        break;
    default:
        UNIMPLEMENTED_MSG("Unimplemented opcode {}", opcode.operation.Value());
        break;
    }

    if (optimizer.has_delayed_pc) {
        if (opcode.is_exit) {
            mov(rax, end_of_code);
            test(BRANCH_HOLDER, BRANCH_HOLDER);
            cmove(BRANCH_HOLDER, rax);
            // Jump to next instruction to skip delay slot check
            je(labels[pc + 1], T_NEAR);
        } else {
            // TODO(ogniK): Optimize delay slot branching
            Xbyak::Label no_delay_slot{};
            test(BRANCH_HOLDER, BRANCH_HOLDER);
            je(no_delay_slot, T_NEAR);
            mov(rax, BRANCH_HOLDER);
            xor_(BRANCH_HOLDER, BRANCH_HOLDER);
            jmp(rax);
            L(no_delay_slot);
        }
        L(delay_skip[pc]);
        if (opcode.is_exit) {
            return false;
        }
    } else {
        test(BRANCH_HOLDER, BRANCH_HOLDER);
        jne(end_of_code, T_NEAR);
        if (opcode.is_exit) {
            inc(BRANCH_HOLDER);
            return false;
        }
    }
    return true;
}

static void MacroJIT_ErrorThunk(uintptr_t parameter, uintptr_t max_parameter) {
    LOG_CRITICAL(HW_GPU, "Macro JIT: invalid parameter access {:#x} ({:#x} is the last parameter)", parameter, max_parameter - sizeof(u32));
}

Xbyak::Reg32 MacroJITx64Impl::Compile_FetchParameter() {
    Xbyak::Label parameter_ok{};
    cmp(PARAMETERS, MAX_PARAMETER);
    jb(parameter_ok, T_NEAR);
    Common::X64::ABI_PushRegistersAndAdjustStack(*this, PersistentCallerSavedRegs(), 0);
    mov(Common::X64::ABI_PARAM1, PARAMETERS);
    mov(Common::X64::ABI_PARAM2, MAX_PARAMETER);
    Common::X64::CallFarFunction(*this, &MacroJIT_ErrorThunk);
    Common::X64::ABI_PopRegistersAndAdjustStack(*this, PersistentCallerSavedRegs(), 0);
    L(parameter_ok);
    mov(eax, dword[PARAMETERS]);
    add(PARAMETERS, sizeof(u32));
    return eax;
}

Xbyak::Reg32 MacroJITx64Impl::Compile_GetRegister(u32 index, Xbyak::Reg32 dst) {
    if (index == 0) {
        // Register 0 is always zero
        xor_(dst, dst);
    } else {
        mov(dst, dword[STATE + offsetof(JITState, registers) + index * sizeof(u32)]);
    }

    return dst;
}

void MacroJITx64Impl::Compile_ProcessResult(Core::System& system, Macro::ResultOperation operation, u32 reg) {
    const auto SetRegister = [this](u32 reg_index, const Xbyak::Reg32& result) {
        // Register 0 is supposed to always return 0. NOP is implemented as a store to the zero
        // register.
        if (reg_index == 0) {
            return;
        }
        mov(dword[STATE + offsetof(JITState, registers) + reg_index * sizeof(u32)], result);
    };
    const auto SetMethodAddress = [this](const Xbyak::Reg32& reg32) { mov(METHOD_ADDRESS, reg32); };

    switch (operation) {
    case Macro::ResultOperation::IgnoreAndFetch:
        SetRegister(reg, Compile_FetchParameter());
        break;
    case Macro::ResultOperation::Move:
        SetRegister(reg, RESULT);
        break;
    case Macro::ResultOperation::MoveAndSetMethod:
        SetRegister(reg, RESULT);
        SetMethodAddress(RESULT);
        break;
    case Macro::ResultOperation::FetchAndSend:
        // Fetch parameter and send result.
        SetRegister(reg, Compile_FetchParameter());
        Compile_Send(system, RESULT);
        break;
    case Macro::ResultOperation::MoveAndSend:
        // Move and send result.
        SetRegister(reg, RESULT);
        Compile_Send(system, RESULT);
        break;
    case Macro::ResultOperation::FetchAndSetMethod:
        // Fetch parameter and use result as Method Address.
        SetRegister(reg, Compile_FetchParameter());
        SetMethodAddress(RESULT);
        break;
    case Macro::ResultOperation::MoveAndSetMethodFetchAndSend:
        // Move result and use as Method Address, then fetch and send parameter.
        SetRegister(reg, RESULT);
        SetMethodAddress(RESULT);
        Compile_Send(system, Compile_FetchParameter());
        break;
    case Macro::ResultOperation::MoveAndSetMethodSend:
        // Move result and use as Method Address, then send bits 12:17 of result.
        SetRegister(reg, RESULT);
        SetMethodAddress(RESULT);
        shr(RESULT, 12);
        and_(RESULT, 0b111111);
        Compile_Send(system, RESULT);
        break;
    default:
        UNIMPLEMENTED_MSG("Unimplemented macro operation {}", operation);
        break;
    }
}

Macro::Opcode MacroJITx64Impl::GetOpCode() const {
    ASSERT(pc < code.size());
    return {code[pc]};
}
} // Anonymous namespace
#endif

static void Dump(u64 hash, std::span<const u32> code, bool decompiled = false) {
    const auto dump_dir{Common::FS::GetEdenPath(Common::FS::EdenPath::DumpDir)};
    if (!Common::FS::CreateDir(dump_dir)) {
        LOG_ERROR(Common_Filesystem, "Failed to create dump directory");
        return;
    }
    const char* const variant_suffix = decompiled ? "jit" : "raw";
    const auto name{dump_dir / fmt::format("{:016x}_{:016x}_{}.macro",
                                           Settings::GetCurrentProgramID(), hash, variant_suffix)};

    std::fstream macro_file(name, std::ios::out | std::ios::binary);
    if (!macro_file) {
        LOG_ERROR(Common_Filesystem, "Unable to open or create file at {}", Common::FS::PathToUTF8String(name));
        return;
    }
    macro_file.write(reinterpret_cast<const char*>(code.data()), code.size_bytes());
}

YUZU_NO_INLINE void MacroEngine::ReadNativeMemory(Engines::Maxwell3D& maxwell3d, u32 method,
                                                u32 address, u32 value) {
    constexpr u32 MemAddressA = 0x154, MemAddressB = 0x155, DataRamAddress = 0x156;
    constexpr u32 DmaReadFifoed = 0x158;
    auto& fifo = native_fifo;
    const GPUVAddr source = (GPUVAddr{maxwell3d.GetRegisterValue(MemAddressA) & 0x1ffffff} << 32) |
                            maxwell3d.GetRegisterValue(MemAddressB);
    auto& memory = maxwell3d.GetMemoryManager();
    const u32 ram = maxwell3d.GetRegisterValue(DataRamAddress);
    // The words may have just been written by the GPU (e.g. indirect draw arguments
    // from a culling dispatch) and still be only in host buffers: flush them first,
    // or the macro draws with an older frame's arguments (objects pop in and out).
    const size_t read_bytes = size_t{std::min<u32>(value, 0x1000)} * 4;
    if (VideoCommon::Nx2Profile::Enabled()) {
        VideoCommon::Nx2Profile::Add(VideoCommon::Nx2Profile::Counter::DmaReadBytes, read_bytes);
        // Noted as runs of consecutive device pages (one lock each; usually one run).
        u64 first = 0;
        u64 last = 0;
        bool run = false;
        for (GPUVAddr page = source & ~GPUVAddr{0xfff}; page < source + read_bytes; page += 0x1000) {
            if (const auto device = memory.GpuToCpuAddress(page)) {
                const u64 device_page = *device >> 12;
                if (run && device_page == last + 1) {
                    last = device_page;
                    continue;
                }
                if (run) {
                    VideoCommon::Nx2Profile::NoteDmaReadPages(first, last);
                }
                first = last = device_page;
                run = true;
            }
        }
        if (run) {
            VideoCommon::Nx2Profile::NoteDmaReadPages(first, last);
        }
    }
    // Report values (OoT's occlusion counts) reach guest memory only when their fence is
    // released: without a wait the macro reads an older frame's value whenever the host GPU lags.
    // Draw prep: drained to the queued writers over it; queued stores are overlaid.
    const bool overlay =
        maxwell3d.prep != nullptr &&
        maxwell3d.prep->FrontRead(VideoCommon::PrepRead::Mme, source, read_bytes, true);
    maxwell3d.WaitQueryWritesForRead(method, source, std::min<u32>(value, 0x1000));
    const VideoCommon::PrepCallerScope caller{VideoCommon::PrepCaller::Mme};
    if (memory.IsMemoryDirty(source, read_bytes, VideoCommon::CacheType::BufferCache)) {
        memory.FlushRegion(source, read_bytes, VideoCommon::CacheType::BufferCache);
        static u64 flushes{};
        if (++flushes % 2000 == 1) {
            LOG_INFO(HW_GPU, "Native MME DMA read flushed GPU-written memory ({} times)", flushes);
        }
    }
    static u32 dma_logs{};
    if (dma_logs < 400) {
        ++dma_logs;
        std::array<u32, 8> words{};
        for (u32 i = 0; i < std::min<u32>(value, 8); ++i) words[i] = memory.Read<u32>(source + u64{i} * 4);
        LOG_INFO(HW_GPU, "Native MME DMA read{} start={:#x} source={:#x} count={} words={:08x}",
                 address == DmaReadFifoed ? " fifoed" : "", method, source, value, fmt::join(words, ","));
    }
    const u32 word_count = std::min<u32>(value, 0x1000);
    std::array<u32, 0x1000> dma_words;
    memory.ReadWordsUnsafe(source, dma_words.data(), word_count);
    if (overlay) {
        maxwell3d.prep->Overlay(source, dma_words.data(), u64{word_count} * sizeof(u32));
    }
    if (address == DmaReadFifoed && !native_fifo_pending.empty()) {
        // A compiled call's FIFO is still its parameters: copy them to append.
        fifo.assign(native_fifo_pending.begin(), native_fifo_pending.end());
        native_fifo_pending = {};
    }
    for (u32 i = 0; i < word_count; ++i) {
        const u32 word = dma_words[i];
        if (address == DmaReadFifoed) {
            fifo.push_back(word);
        } else if (ram + i < native_interpreter.active_dram->size()) {
            if (static const bool mme_dump = std::getenv("EDEN_NX2_MME_DUMP") != nullptr;
                mme_dump && ram + i == 0x27 && (*native_interpreter.active_dram)[0x27] != word) {
                LOG_INFO(HW_GPU, "MME data RAM[0x27] {:#x} -> {:#x} by 3D engine {} (DMA from {:#x})",
                         (*native_interpreter.active_dram)[0x27], word, fmt::ptr(&maxwell3d), source);
            }
            (*native_interpreter.active_dram)[ram + i] = word;
        }
    }
}

MacroEngine::Options::Options() {
    const auto set = [](const char* name) { return std::getenv(name) != nullptr; };
    frame_capture = set("EDEN_NATIVE_FRAME_CAPTURE");
    log_calls = set("EDEN_NX2_MME_LOG");
    record = set("EDEN_NX2_MME_RECORD");
    memo_stats = set("EDEN_NX2_MME_MEMO_STATS");
    render_enable_log = set("EDEN_NX2_RENDER_ENABLE_LOG");
    skip_verify = set("EDEN_NX2_SKIP_VERIFY");
    diagnostics = set("EDEN_NATIVE_DRAW_DIAGNOSTICS");
    const char* verify = std::getenv("EDEN_NX2_MACRO_JIT_VERIFY");
    jit_verify = verify != nullptr ? static_cast<u32>(std::strtoul(verify, nullptr, 10)) : 0;
    debug_calls = frame_capture || log_calls || record;
    state_writes = !VideoCommon::Nx2Profile::Enabled() && !render_enable_log;
    perf_counters = VideoCommon::Nx2Perf::enabled;
}

namespace {

/// OoT's native occlusion test macro (at 0x142), as uploaded (TU104 MME, 3 words an
/// instruction, 9 instructions; no branches, so it runs the same anywhere). With p0 (mode),
/// p1/p2 (report slot address high/low) it writes SET_MME_MEM_ADDRESS_A/B = p1/p2, reads 6 words
/// from there (MME_DMA_READ_FIFOED: A = u64 at +0, the timestamp, B = u64 at +16) and ends with
/// render_enable.mode = p0 ^ (A != B). Nothing else: no data RAM, no draws.
constexpr std::array<u32, 27> OcclusionTestCode{
    0x00940003, 0x18c00455, 0x31c10300, 0x8a600003, 0x18c01856, 0x318c0300, 0x00000007,
    0x18c00400, 0x359c1f00, 0x00000003, 0x1d000000, 0x31c08300, 0x00000003, 0x18c00000,
    0x3bcc0300, 0x00000003, 0xa003c000, 0x3810bf00, 0x00000003, 0x18c00000, 0x0010bb00,
    0x0018155b, 0x18c00000, 0x72213c29, 0x00200003, 0x18c00000, 0x302c0300,
};
/// Where OoT uploads it (counted as a fallback when the code is found nowhere).
constexpr u32 OcclusionTestUsualStart = 0x142;

} // Anonymous namespace

bool MacroEngine::TryOcclusionTestHle(Core::System& system, Engines::Maxwell3D& maxwell3d,
                                      u32 start, std::span<const u32> parameters) {
    namespace Perf = VideoCommon::Nx2Perf;
    if (hle_occl_generation != native_code_generation) [[unlikely]] {
        hle_occl_generation = native_code_generation;
        hle_occl_start = ~u32{0};
        constexpr size_t words = OcclusionTestCode.size();
        for (size_t pc = 0; pc * 3 + words <= native_code.size(); ++pc) {
            if (native_code[pc * 3] == OcclusionTestCode[0] &&
                std::equal(OcclusionTestCode.begin(), OcclusionTestCode.end(),
                           native_code.begin() + pc * 3)) {
                hle_occl_start = static_cast<u32>(pc);
                break;
            }
        }
    }
    if (start != hle_occl_start) {
        if (hle_occl_start == ~u32{0} && start == OcclusionTestUsualStart) [[unlikely]] {
            Perf::Add(Perf::Counter::HleOcclFallback);
            Perf::Add(Perf::Counter::HleOcclFbOther);
        }
        return false;
    }
    const auto fall_back = [](Perf::Counter reason) {
        Perf::Add(Perf::Counter::HleOcclFallback);
        Perf::Add(reason);
        return false;
    };
    // Exactly the macro's 3 parameters (more would be read as the DMA words), a mode it maps to
    // IfEqual/IfNotEqual, and a slot address the DMA read uses as is.
    if (parameters.size() != 3 || parameters[0] > 1 || parameters[1] > 0x1ffffff) {
        return fall_back(Perf::Counter::HleOcclFbOther);
    }
    // Shadow RAM tracking (with or without the filter: ProcessShadowRam treats them alike)
    // stores each register write in the shadow RAM: the writes below go through CallMethod as
    // the macro's do, and WriteOcclusionTestRenderEnable stores the mode it leaves. Replay
    // writes the shadow values instead of the macro's (the DMA read's addresses too), and with
    // render_enable overridden the mode register (which nothing then evaluates) must hold the
    // compare's result, which only the read gives: those run the macro.
    using Regs = Engines::Maxwell3D::Regs;
    switch (maxwell3d.shadow_state.shadow_ram_control) {
    case Regs::ShadowRamControl::Passthrough:
        break;
    case Regs::ShadowRamControl::Track:
        Perf::Add(Perf::Counter::HleOcclTrack);
        break;
    case Regs::ShadowRamControl::TrackWithFilter:
        Perf::Add(Perf::Counter::HleOcclTrackFilter);
        break;
    case Regs::ShadowRamControl::Replay:
        return fall_back(Perf::Counter::HleOcclFbReplay);
    default:
        return fall_back(Perf::Counter::HleOcclFbOther);
    }
    if (maxwell3d.regs.render_enable_override != Regs::RenderEnable::Override::UseRenderEnable) {
        return fall_back(Perf::Counter::HleOcclFbOverride);
    }
    Perf::Add(Perf::Counter::HleOcclCalls);
    const u32 mode = parameters[0];
    const u32 high = parameters[1];
    const u32 low = parameters[2];
    const auto write = [&](u32 method, u32 value) {
        VideoCommon::Nx2Profile::Scope method_scope{VideoCommon::Nx2Profile::Zone::Method};
        maxwell3d.CallMethod(system, method, value, true);
    };
    // The macro's register writes: SET_MME_MEM_ADDRESS_A/B, MME_DMA_READ_FIFOED (6 words; only
    // the register, the read is the macro engine's: no read, no wait), then render_enable.mode
    // as the compare it amounts to, mode 0 drawing when A != B, 1 when A == B (Maxwell3D keeps
    // the condition apart from the render_enable registers).
    write(0x154, high);
    write(0x155, low);
    write(0x158, 6);
    {
        VideoCommon::Nx2Profile::Scope method_scope{VideoCommon::Nx2Profile::Zone::Method};
        maxwell3d.WriteOcclusionTestRenderEnable(system, (GPUVAddr{high} << 32) | low, mode == 1);
    }
    return true;
}

bool MacroEngine::PrepareJit() {
#ifdef ARCHITECTURE_arm64
    if (!native_jit) {
        native_jit = std::make_shared<TuringMacroJit>();
    }
    jit_ready = native_jit->Prepare(native_code, native_code_generation);
    if (!jit_ready && native_jit->LastCompileFull()) [[unlikely]] {
        static std::atomic<bool> logged{};
        if (!logged.exchange(true, std::memory_order_relaxed)) {
            LOG_ERROR(HW_GPU, "Native macro JIT: the code of {} words does not fit its buffer, "
                              "interpreting this upload",
                      native_code.size());
        }
    }
#else
    jit_ready = false;
#endif
    jit_generation = native_code_generation;
    return jit_ready;
}

#ifdef ARCHITECTURE_arm64
namespace {

/// Adds the JIT's and the memo's counts to the perf counters (perf mode only).
void FlushMacroCounters(MacroEngine& engine) {
    using VideoCommon::Nx2Perf::Add;
    using VideoCommon::Nx2Perf::Counter;
    auto& counters = engine.jit_counters;
    Add(Counter::MacroJitCalls, std::exchange(counters.calls, 0));
    Add(Counter::MacroJitWrites, std::exchange(counters.writes, 0));
    Add(Counter::MacroJitSkipped, std::exchange(counters.skipped, 0));
    Add(Counter::MacroJitVerified, std::exchange(counters.verified, 0));
    Add(Counter::MacroJitMismatches, std::exchange(counters.mismatches, 0));
    if (engine.native_jit) {
        const u64 compiles = engine.native_jit->Compiles();
        Add(Counter::MacroJitCompiles, compiles - std::exchange(counters.compiles, compiles));
        const u64 us = engine.native_jit->CompileMicroseconds();
        Add(Counter::MacroJitCompileUs, us - std::exchange(counters.compile_us, us));
    }
    const auto& memo = engine.native_memo.GetStatistics();
    Add(Counter::MacroMemoHits, memo.hits - std::exchange(counters.memo_hits, memo.hits));
    const u64 misses = memo.misses + memo.guard_failures;
    Add(Counter::MacroMemoMisses, misses - std::exchange(counters.memo_misses, misses));
}

/// What EDEN_NX2_MACRO_JIT_VERIFY compares of one call.
struct MacroJitVerifyScratch {
    TuringMacroInterpreter::DataRam data_ram_before;
    TuringMacroInterpreter::DataRam data_ram;
    std::vector<u32> fifo;
    std::vector<std::pair<u32, u32>> reads;
    std::vector<std::pair<u32, u32>> jit_writes;
    std::vector<std::pair<u32, u32>> interpreter_writes;
};

/// A compiled call that failed (off the call path: fmt is large).
[[gnu::cold, gnu::noinline]] void ReportJitFailure(MacroEngine& engine, const char* kind,
                                                   u32 method, const TuringMacroJit::Result& result,
                                                   size_t parameters) {
    engine.native_execution_failed = true;
    LOG_ERROR(HW_GPU, "Native {} MME (JIT) failed: start={:#x}, consumed={}/{}, error={}", kind,
              method, result.consumed, parameters, result.error);
}

/// EDEN_NX2_MACRO_JIT_VERIFY=<n>: runs a call compiled and also interpreted, from the data RAM
/// and FIFO the call started with and with the register values the JIT read, and compares the
/// method writes, data RAM, FIFO use and result (3D calls with an MME_DMA_READ into the data RAM
/// are not: the interpreter cannot redo it). The JIT drops no writes itself here (all are
/// recorded). `kind` names the engine in the log.
template <typename Read, typename Write>
[[gnu::noinline]] void VerifyNativeJit(MacroEngine& engine, u32 method,
                                       std::span<const u32> parameters, std::vector<u32>& fifo,
                                       Read& read, Write& write, bool dma_reads, const char* kind) {
    constexpr u32 DmaRead = 0x157;
    auto& counters = engine.jit_counters;
    auto& data_ram = *engine.native_interpreter.active_dram;
    static thread_local const auto scratch = std::make_unique<MacroJitVerifyScratch>();
    auto& v = *scratch;
    v.data_ram_before = data_ram;
    v.reads.clear();
    v.jit_writes.clear();
    bool read_data_ram = false;
    const auto result = engine.native_jit->Execute(
        method, parameters, fifo, std::span<u32>{data_ram},
        [&](u32 address) {
            const u32 value = read(address);
            v.reads.emplace_back(address, value);
            return value;
        },
        [&](u32 address, u32 value) {
            v.jit_writes.emplace_back(address, value);
            read_data_ram |= dma_reads && address == DmaRead;
            return write(address, value);
        });
    if (!result.success) {
        ReportJitFailure(engine, kind, method, result, parameters.size());
    }
    if (read_data_ram) {
        ++counters.total_unverifiable;
        return;
    }
    // The FIFO with what MME_DMA_READ_FIFOED appended (the parameters when nothing was): the
    // interpreter reads it in order.
    if (fifo.empty()) {
        v.fifo.assign(parameters.begin(), parameters.end());
    } else {
        v.fifo.assign(fifo.begin(), fifo.end());
    }
    v.data_ram = v.data_ram_before;
    v.interpreter_writes.clear();
    size_t next_read = 0;
    bool reads_match = true;
    auto& interpreter = engine.native_interpreter;
    interpreter.active_dram = &v.data_ram;
    const auto expected = interpreter.Execute(
        engine.native_code, method, v.fifo,
        [&](u32 address) {
            if (next_read < v.reads.size() && v.reads[next_read].first == address) {
                return v.reads[next_read++].second;
            }
            reads_match = false;
            return 0U;
        },
        [&](u32 address, u32 value) {
            v.interpreter_writes.emplace_back(address, value);
            return address < 0xe00;
        });
    interpreter.active_dram = &data_ram;
    const bool same = expected.success == result.success &&
                      expected.consumed == result.consumed && expected.error == result.error &&
                      reads_match && next_read == v.reads.size() &&
                      v.interpreter_writes == v.jit_writes && v.data_ram == data_ram;
    ++counters.verified;
    ++counters.total_verified;
    if (!same) {
        ++counters.mismatches;
        if (counters.total_mismatches++ < 32) {
            const auto first_write = std::ranges::mismatch(v.interpreter_writes, v.jit_writes);
            const auto first_word = std::ranges::mismatch(v.data_ram, data_ram);
            LOG_ERROR(HW_GPU,
                      "Macro JIT verify ({}): start={:#x} parameters={:08x}: interpreter {} ({}, "
                      "consumed {}, {} writes, {}/{} reads{}) vs JIT {} ({}, consumed {}, {} "
                      "writes, {} reads); first different write #{}, data RAM word {:#x}",
                      kind, method, fmt::join(parameters, ","), expected.success, expected.error,
                      expected.consumed, v.interpreter_writes.size(), next_read, v.reads.size(),
                      reads_match ? "" : ", a different register read",
                      result.success, result.error, result.consumed, v.jit_writes.size(),
                      v.reads.size(), first_write.in1 - v.interpreter_writes.begin(),
                      first_word.in1 - v.data_ram.begin());
        }
    }
    if ((counters.total_verified & 0xffff) == 1) {
        LOG_INFO(HW_GPU,
                 "Macro JIT verify ({}): {} calls compared, {} differed ({} with a data RAM DMA "
                 "read not compared); {} compiles",
                 kind, counters.total_verified, counters.total_mismatches,
                 counters.total_unverifiable, engine.native_jit->Compiles());
    }
}

/// Runs a native macro call compiled: its FIFO is `parameters` until an MME_DMA_READ_FIFOED
/// fills `fifo` (TuringMacroJit::Execute). Every EDEN_NX2_MACRO_JIT_VERIFY-th call goes to
/// VerifyNativeJit instead. `skip`: writes the compiled code may drop itself.
template <typename Read, typename Write>
void RunNativeJit(MacroEngine& engine, u32 method, std::span<const u32> parameters,
                  std::vector<u32>& fifo, Read& read, Write& write, bool dma_reads,
                  const char* kind, TuringMacroJit::SkipTables* skip = nullptr) {
    auto& counters = engine.jit_counters;
    if (const u32 verify_every = engine.options.jit_verify;
        verify_every != 0 && ++counters.verify_countdown >= verify_every) [[unlikely]] {
        counters.verify_countdown = 0;
        VerifyNativeJit(engine, method, parameters, fifo, read, write, dma_reads, kind);
        return;
    }
    const auto result =
        engine.native_jit->Execute(method, parameters, fifo,
                                   std::span<u32>{*engine.native_interpreter.active_dram}, read,
                                   write, skip);
    if (!result.success) [[unlikely]] {
        ReportJitFailure(engine, kind, method, result, parameters.size());
    }
}

/// Runs a native 3D macro call compiled (instead of the memo and the interpreter). Writes that
/// change nothing are dropped before CallMethod, as a memo replay drops them (most by the
/// compiled code itself), and other state register writes are stored without it
/// (Maxwell3D::MacroStateWrite). `parameters` (ProcessMacro's copy) is the call's FIFO: copied
/// into native_fifo only when an MME_DMA_READ_FIFOED appends (ReadNativeMemory).
template <typename Emit>
void ExecuteNativeJit(MacroEngine& engine, Core::System& system, Engines::Maxwell3D& maxwell3d,
                      u32 method, std::span<const u32> parameters, Emit& emit) {
    using MacroSkip = Engines::Maxwell3D::MacroSkip;
    using MacroWrite = Engines::Maxwell3D::MacroWrite;
    using Maxwell3D = Engines::Maxwell3D;
    constexpr u32 ShadowRamControl = MAXWELL3D_REG_INDEX(shadow_ram_control);
    auto& counters = engine.jit_counters;
    auto& fifo = engine.native_fifo;
    MacroSkip skip = maxwell3d.MacroWriteSkipMode();
    const bool state_writes = engine.options.state_writes;
    const bool skip_verify = engine.options.skip_verify;
    const auto read = [&](u32 address) {
        return address < Maxwell3D::Regs::NUM_REGS ? maxwell3d.GetRegisterValue(address) : 0U;
    };
    // Inlined into the JIT's emit thunk (called for every write the compiled code keeps).
    const auto write = [&](u32 address, u32 value) __attribute__((always_inline)) {
        ++counters.writes;
        if (skip != MacroSkip::None && state_writes) {
            const MacroWrite done =
                skip_verify ? maxwell3d.VerifyMacroStateWrite(system, address, value, skip)
                            : maxwell3d.MacroStateWrite(address, value, skip);
            if (done == MacroWrite::Skipped) {
                ++counters.skipped;
                return true;
            }
            if (done == MacroWrite::Stored) {
                return true;
            }
        } else if (skip != MacroSkip::None) {
            const std::array<u32, 2> pair{address, value};
            if (maxwell3d.NextChangingMacroWrite(pair, 0, skip) != 0) {
                if (skip_verify) {
                    maxwell3d.VerifySkippedMacroWrites(system, pair, 0, 2);
                }
                ++counters.skipped;
                return true;
            }
        }
        const bool emitted = emit(address, value);
        if (address == ShadowRamControl) {
            skip = maxwell3d.MacroWriteSkipMode();
        }
        return emitted;
    };
    ++counters.calls;
    if (engine.options.perf_counters && (counters.calls & 0xff) == 0) {
        FlushMacroCounters(engine);
    }
    fifo.clear();
    engine.native_fifo_pending = parameters;
    // Cleared on every exit (also by an exception): `parameters` dies with the caller's frame.
    struct PendingReset {
        std::span<const u32>& pending;
        ~PendingReset() {
            pending = {};
        }
    } pending_reset{engine.native_fifo_pending};
    if (!state_writes) {
        RunNativeJit(engine, method, parameters, fifo, read, write, true, "3D");
        return;
    }
    static_assert(sizeof(MacroSkip) == 1 && static_cast<u8>(MacroSkip::None) == 0 &&
                  static_cast<u8>(MacroSkip::Plain) == 1 && static_cast<u8>(MacroSkip::Track) == 2 &&
                  static_cast<u8>(MacroSkip::Replay) == 3);
    static_assert(Maxwell3D::Regs::NUM_REGS == TuringMacroJit::SkipRegisters);
    struct SkipVerify {
        Core::System& system;
        Maxwell3D& maxwell3d;
    } verify{system, maxwell3d};
    TuringMacroJit::SkipTables tables{
        .mode = reinterpret_cast<const u8*>(&skip),
        .state_methods = maxwell3d.macro_state_methods.data(),
        .registers = maxwell3d.regs.reg_array.data(),
        .shadow = maxwell3d.shadow_state.reg_array.data(),
        .user = &verify,
        // EDEN_NX2_SKIP_VERIFY: CallMethod for each write dropped, which must change nothing.
        .skipped = skip_verify ? +[](void* user, u32 address, u32 value) {
                                     auto& v = *static_cast<SkipVerify*>(user);
                                     const std::array<u32, 2> pair{address, value};
                                     v.maxwell3d.VerifySkippedMacroWrites(v.system, pair, 0, 2);
                                 }
                               : nullptr,
        .dropped = 0,
    };
    RunNativeJit(engine, method, parameters, fifo, read, write, true, "3D", &tables);
    counters.writes += tables.dropped;
    counters.skipped += tables.dropped;
}

} // Anonymous namespace
#endif

bool MacroEngine::ExecuteComputeJit(u32 start, std::vector<u32>& parameters,
                                    const JitCallbacks& callbacks) {
#ifdef ARCHITECTURE_arm64
    if (jit_generation != native_code_generation) [[unlikely]] {
        PrepareJit();
    }
    if (!jit_ready) {
        return false;
    }
    const auto read = [&](u32 address) { return callbacks.read(callbacks.read_user, address); };
    const auto emit = [&](u32 address, u32 value) {
        return callbacks.emit(callbacks.emit_user, address, value);
    };
    // Compute emits never append to the FIFO (no MME DMA reads): the parameters stay intact.
    RunNativeJit(*this, start, std::span<const u32>{parameters}, parameters, read, emit, false,
                 "compute");
    return true;
#else
    return false;
#endif
}

void MacroEngine::Execute(Core::System& system, Engines::Maxwell3D& maxwell3d, u32 method,
                          std::span<const u32> parameters) {
    VideoCommon::Nx2Profile::Scope profile_scope{VideoCommon::Nx2Profile::Zone::Macro};
    if (native_turing) {
        maxwell3d.RefreshParameters();
        // Reused between calls (a macro never calls another: methods >= 0xe00 are refused below);
        // filled only for calls that are interpreted (and compiled calls that append).
        auto& fifo = native_fifo;
        native_interpreter.active_dram = &maxwell3d.GetNativeDataRam();
        // EDEN_NATIVE_FRAME_CAPTURE, EDEN_NX2_MME_LOG, EDEN_NX2_MME_RECORD.
        if (options.debug_calls) [[unlikely]] {
            const auto context = reinterpret_cast<std::uintptr_t>(this);
            if (options.frame_capture) [[unlikely]] {
                static std::unordered_set<std::uintptr_t> captured_contexts;
                if (captured_contexts.insert(context).second) {
                    std::ofstream dump("native-graphics-mme-" + std::to_string(context) + ".bin", std::ios::binary);
                    dump.write(reinterpret_cast<const char*>(native_code.data()), sizeof(native_code));
                }
            }
            // EDEN_NX2_MME_LOG: log every macro call (runs ~750,000 times a second in title 1).
            if (options.log_calls) [[unlikely]] {
                LOG_DEBUG(HW_GPU, "Native MME context={:#x}", context);
                LOG_DEBUG(HW_GPU, "Native MME start={:#x}, parameters={}, data={:08x}", method, parameters.size(), fmt::join(parameters, ","));
            }
            // EDEN_NX2_MME_RECORD=<file>: write the first 200000 calls (u32 start, u32 count, the
            // parameters) and then the macro code to <file>.code, to check interpreter changes
            // offline against the previous interpreter. EDEN_NX2_MME_RECORD_SKIP=<n>: skip the first
            // n calls (title 1 makes ~1,000,000 a second in 3D scenes).
            if (options.record) [[unlikely]] {
                static const char* const record_path = std::getenv("EDEN_NX2_MME_RECORD");
                static std::ofstream record{record_path, std::ios::binary};
                static u32 recorded{};
                static u64 to_skip = [] {
                    const char* value = std::getenv("EDEN_NX2_MME_RECORD_SKIP");
                    return value != nullptr ? std::strtoull(value, nullptr, 10) : 0ULL;
                }();
                if (to_skip > 0) {
                    --to_skip;
                } else if (recorded < 200000) {
                    const u32 count = static_cast<u32>(parameters.size());
                    record.write(reinterpret_cast<const char*>(&method), sizeof(method));
                    record.write(reinterpret_cast<const char*>(&count), sizeof(count));
                    record.write(reinterpret_cast<const char*>(parameters.data()), parameters.size_bytes());
                    if (++recorded == 200000) {
                        record.flush();
                        std::ofstream code{std::string{record_path} + ".code", std::ios::binary};
                        code.write(reinterpret_cast<const char*>(native_code.data()), sizeof(native_code));
                        LOG_INFO(HW_GPU, "Recorded 200000 macro calls to {}", record_path);
                    }
                }
            }
        }
        // The occlusion test macro runs as the GPU-side compare it amounts to (its MME DMA read
        // would wait for the report values).
        if ((method == hle_occl_start || method == OcclusionTestUsualStart ||
             hle_occl_generation != native_code_generation) &&
            TryOcclusionTestHle(system, maxwell3d, method, parameters)) {
            return;
        }
        // A method write of the macro (also what a remembered call replays).
        bool read_memory = false;
        const auto emit = [&](u32 address, u32 value) {
                if (address >= 0xe00) return false;
                if (address == 0x556 && options.render_enable_log) [[unlikely]] {
                    // render_enable.mode: 0 False, 1 True, 2 Conditional, 3 IfEqual,
                    // 4 IfNotEqual. EDEN_NX2_RENDER_ENABLE_LOG: log a histogram every 20000
                    // macro writes (pop-in diagnostics; same-value writes a replay skips not
                    // counted; the occlusion test HLE writes it without this).
                    static std::array<u64, 6> modes{};
                    static u64 enable_writes{};
                    ++modes[(std::min)(value, 5U)];
                    if (++enable_writes % 20000 == 0) {
                        LOG_INFO(HW_GPU,
                                 "Native MME render enable modes: false {} true {} conditional {} "
                                 "if-equal {} if-not-equal {} other {}",
                                 modes[0], modes[1], modes[2], modes[3], modes[4], modes[5]);
                    }
                }
                {
                    VideoCommon::Nx2Profile::Scope method_scope{VideoCommon::Nx2Profile::Zone::Method};
                    maxwell3d.CallMethod(system, address, value, true);
                }
                // Turing MME memory reads (methods 0x550 SET_MME_MEM_ADDRESS_A/B, 0x558 data RAM
                // address, 0x55c MME_DMA_READ into data RAM, 0x560 MME_DMA_READ_FIFOED into
                // the load FIFO, which the macro then reads after a load barrier).
                constexpr u32 DmaRead = 0x157, DmaReadFifoed = 0x158;
                if (address == DmaRead || address == DmaReadFifoed) {
                    read_memory = true;
                    ReadNativeMemory(maxwell3d, method, address, value);
                }
                return true;
            };
#ifdef ARCHITECTURE_x86_64
        // Macro code runs compiled to x86-64 (macro_turing_jit.h) instead of through the memo
        // and the interpreter.
        if (!native_jit) {
            native_jit = std::make_shared<TuringMacroJit>();
        }
        native_jit->Prepare(native_code, native_code_generation);
        fifo.assign(parameters.begin(), parameters.end());
        const auto jit_result = native_jit->Execute(
            method, fifo, std::span<u32>{*native_interpreter.active_dram},
            [&](u32 address) {
                return address < Maxwell3D::Regs::NUM_REGS ? maxwell3d.GetRegisterValue(address) : 0U;
            },
            emit);
        if (!jit_result.success) {
            native_execution_failed = true;
            LOG_ERROR(HW_GPU, "Native MME (JIT) failed: start={:#x}, consumed={}/{}, error={}",
                      method, jit_result.consumed, parameters.size(), jit_result.error);
        }
        return;
#elif defined(ARCHITECTURE_arm64)
        // Macro code runs compiled to AArch64 (macro_turing_jit_arm64.h) instead of through the
        // memo and the interpreter; interpreted when there is no executable memory or the code
        // does not fit.
        if (jit_generation != native_code_generation) [[unlikely]] {
            PrepareJit();
        }
        if (jit_ready) [[likely]] {
            ExecuteNativeJit(*this, system, maxwell3d, method, parameters, emit);
            return;
        }
        static bool logged_unavailable{};
        if (!std::exchange(logged_unavailable, true)) {
            LOG_ERROR(HW_GPU, "Macro JIT unavailable (no executable memory, or the macro code "
                              "does not fit): interpreting");
        }
#endif
        // Repeated calls replay their writes (see macro_memo.h).
        ++native_calls;
#ifdef ARCHITECTURE_arm64
        if (VideoCommon::Nx2Perf::enabled && (native_calls & 0xff) == 0) {
            FlushMacroCounters(*this);
        }
#endif
        // EDEN_NX2_MME_MEMO_STATS: log the memo's counters every 2^24 calls.
        if (options.memo_stats && (native_calls & 0xffffff) == 0) [[unlikely]] {
            const auto& stats = native_memo.GetStatistics();
            LOG_INFO(HW_GPU,
                     "Macro memo: {} hits ({} on the last call's slot), {} misses, {} guard "
                     "failures, {} stores ({} in place), {} compactions, {} clears; {} entries, "
                     "{} KiB",
                     stats.hits, stats.slot_hits, stats.misses, stats.guard_failures, stats.stores,
                     stats.overwrites, stats.compactions, stats.clears, native_memo.Size(),
                     native_memo.ArenaWords() * 4 / 1024);
        }
        native_memo.Synchronize(native_code_generation);
        if (decltype(native_memo)::Effects effects;
            native_memo.Find(method, parameters, *native_interpreter.active_dram, effects)) {
            auto& data_ram = *native_interpreter.active_dram;
            for (size_t i = 0; i < effects.data_ram_writes.size(); i += 2) {
                data_ram[effects.data_ram_writes[i]] = effects.data_ram_writes[i + 1];
            }
            // ~60% of replayed writes give a state register the value it holds, which
            // CallMethod drops after its checks: skip those here in one tight loop. How
            // (by shadow RAM mode) changes only with a shadow_ram_control write.
            // EDEN_NX2_SKIP_VERIFY=1: run CallMethod for the skipped writes too and report
            // any that changed state.
            using MacroSkip = Engines::Maxwell3D::MacroSkip;
            constexpr u32 ShadowRamControl = MAXWELL3D_REG_INDEX(shadow_ram_control);
            const auto& writes = effects.writes;
            MacroSkip skip = maxwell3d.MacroWriteSkipMode();
            for (size_t i = 0; i < writes.size(); i += 2) {
                if (skip != MacroSkip::None) {
                    const size_t next = maxwell3d.NextChangingMacroWrite(writes, i, skip);
                    if (options.skip_verify && next != i) [[unlikely]] {
                        maxwell3d.VerifySkippedMacroWrites(system, writes, i, next);
                    }
                    i = next;
                    if (i >= writes.size()) {
                        break;
                    }
                }
                emit(writes[i], writes[i + 1]);
                if (writes[i] == ShadowRamControl) {
                    skip = maxwell3d.MacroWriteSkipMode();
                }
            }
            return;
        }
        native_writes.clear();
        fifo.assign(parameters.begin(), parameters.end());
        const u64 code_generation = native_code_generation;
        const auto result = native_interpreter.Execute(native_code, method, fifo,
            [&](u32 address) { return address < Maxwell3D::Regs::NUM_REGS ? maxwell3d.GetRegisterValue(address) : 0U; },
            [&](u32 address, u32 value) {
                native_writes.emplace_back(address, value);
                return emit(address, value);
            });
        // Remember the call if its effects depend only on its parameters and the data RAM words
        // it read (and the macro code did not change under it).
        if (result.success && !read_memory && !native_interpreter.read_registers &&
            !native_interpreter.reread_data_ram && code_generation == native_code_generation) {
            native_memo.Store(method, parameters, native_interpreter.data_ram_reads,
                              native_interpreter.data_ram_writes, native_writes);
        }
        if (!result.success) {
            native_execution_failed = true;
            if (options.diagnostics) {
                std::ofstream dump("native-mme-" + std::to_string(method) + ".bin", std::ios::binary);
                dump.write(reinterpret_cast<const char*>(native_code.data()), sizeof(native_code));
            }
            LOG_ERROR(HW_GPU, "Native MME failed: start={:#x}, pc={:#x}, consumed={}/{}, error={}",
                      method, result.pc, result.consumed, parameters.size(), result.error);
        }
        return;
    }
    const auto execute_variant = [&system, &maxwell3d, &parameters,
                                  method](AnyCachedMacro& cached) {
        if (std::holds_alternative<MacroInterpreterImpl>(cached) ||
            std::holds_alternative<std::unique_ptr<DynamicCachedMacro>>(cached) ||
            Settings::values.disable_macro_hle) {
            maxwell3d.RefreshParameters();
        }

        if (auto program = std::get_if<HLE_DrawArraysIndirect>(&cached))
            return program->Execute(system, maxwell3d, parameters, method);
        if (auto program = std::get_if<HLE_DrawIndexedIndirect>(&cached))
            return program->Execute(system, maxwell3d, parameters, method);
        if (auto program = std::get_if<HLE_MultiDrawIndexedIndirectCount>(&cached))
            return program->Execute(system, maxwell3d, parameters, method);
        if (auto program = std::get_if<HLE_MultiLayerClear>(&cached))
            return program->Execute(system, maxwell3d, parameters, method);
        if (auto program = std::get_if<HLE_C713C83D8F63CCF3>(&cached))
            return program->Execute(system, maxwell3d, parameters, method);
        if (auto program = std::get_if<HLE_D7333D26E0A93EDE>(&cached))
            return program->Execute(system, maxwell3d, parameters, method);
        if (auto program = std::get_if<HLE_BindShader>(&cached))
            return program->Execute(system, maxwell3d, parameters, method);
        if (auto program = std::get_if<HLE_SetRasterBoundingBox>(&cached))
            return program->Execute(system, maxwell3d, parameters, method);
        if (auto program = std::get_if<HLE_ClearConstBuffer>(&cached))
            return program->Execute(system, maxwell3d, parameters, method);
        if (auto program = std::get_if<HLE_ClearMemory>(&cached))
            return program->Execute(system, maxwell3d, parameters, method);
        if (auto program = std::get_if<HLE_TransformFeedbackSetup>(&cached))
            return program->Execute(system, maxwell3d, parameters, method);
        if (auto program = std::get_if<HLE_DrawIndirectByteCount>(&cached))
            return program->Execute(system, maxwell3d, parameters, method);
        if (auto program = std::get_if<MacroInterpreterImpl>(&cached))
            return program->Execute(system, maxwell3d, parameters, method);
        if (auto program = std::get_if<std::unique_ptr<DynamicCachedMacro>>(&cached))
            return program->get()->Execute(system, maxwell3d, parameters, method);

        UNREACHABLE();
    };
    if (auto const it = macro_cache.find(method); it != macro_cache.end()) {
        execute_variant(it->second.program);
        return;
    }

    // Macro not compiled, check if it's uploaded and if so, compile it
    std::span<const u32> code;
    auto macro_code = uploaded_macro_code.find(method);
    if (macro_code == uploaded_macro_code.end()) {
        std::optional<u32> mid_method;
        for (const auto& [method_base, uploaded_code] : uploaded_macro_code) {
            if (method >= method_base && (method - method_base) < uploaded_code.size()) {
                mid_method = method_base;
                break;
            }
        }
        if (!mid_method) {
            ASSERT_MSG(false, "Macro 0x{0:x} was not uploaded", method);
            return;
        }

        const auto source = uploaded_macro_code.find(*mid_method);
        ASSERT(source != uploaded_macro_code.end());
        const auto rebased_method = method - *mid_method;
        std::vector<u32> rebased_code(source->second.begin() + rebased_method,
                                      source->second.end());
        const auto [it, inserted] = uploaded_macro_code.emplace(method, std::move(rebased_code));
        ASSERT(inserted);
        code = it->second;
    } else {
        code = macro_code->second;
    }

    auto& ci = macro_cache[method];
    ci.hash = Common::HashRange(code.begin(), code.end());
    if (!Settings::values.disable_macro_hle) {
        ci.program = GetHLEProgram(ci.hash);
    }
    if (std::holds_alternative<std::monostate>(ci.program)) {
        ci.program = Compile(system, maxwell3d, code);
    }

    execute_variant(ci.program);
    if (Settings::values.dump_macros) {
        Dump(ci.hash, code, !std::holds_alternative<std::monostate>(ci.program));
    }
}

AnyCachedMacro MacroEngine::Compile(Core::System& system, Engines::Maxwell3D& maxwell3d, std::span<const u32> code) {
#ifdef ARCHITECTURE_x86_64
    if (!is_interpreted)
        return std::make_unique<MacroJITx64Impl>(system, code);
#endif
    return MacroInterpreterImpl(code);
}

} // namespace Tegra
