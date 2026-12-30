// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2018 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <atomic>
#include <string_view>
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdlib>
#include <bit>
#include <cstring>
#include <limits>
#include <optional>
#include <boost/container/small_vector.hpp>
#include <fmt/ranges.h>
#include "common/assert.h"
#include "video_core/nx2_held_done.h"
#include "common/bit_util.h"
#include "common/scope_exit.h"
#include "common/settings.h"
#include "core/core.h"
#include "core/core_timing.h"
#include "video_core/dirty_flags.h"
#include "video_core/draw_prep.h"
#include "video_core/gpu_split.h"
#include "video_core/engines/maxwell_3d.h"
#include "video_core/native_indirect_dimensions.h"
#include "video_core/nx2_upcensus.h"
#include "video_core/native_indirect_draw.h"
#include "video_core/nx2_book_door.h"
#include "video_core/nx2_book_dropped.h"
#include "video_core/nx2_coh_book_feed.h"
#include "shader_recompiler/exception.h"
#include "video_core/engines/maxwell_3d.h"
#include "video_core/gpu.h"
#include "video_core/memory_manager.h"
#include "video_core/nx2_bind_diag.h"
#include "video_core/nx2_perf_counters.h"
#include "video_core/nx2_prov.h"
#include "video_core/rasterizer_interface.h"
#include "video_core/textures/texture.h"
#ifdef ARCHITECTURE_x86_64
#include "video_core/macro_turing_jit.h"
#endif

namespace Tegra::Engines {

/// First register id that is actually a Macro call.
constexpr u32 MacroRegistersStart = 0xE00;

/// The DrawArrays macro whose two parameters the GPU wrote draws from a capture of them
/// (Maxwell3D::TryNativeArrayDraw) instead of waiting for them.
/// EDEN_NX2_NATIVE_ARRAY_DRAW=pre|direct|verify (diagnostics): `pre` first flushes and reads the
/// parameters as the macro would (the old wait), then takes the same path; `direct` is `pre` with the host draw made from those CPU-read words
/// instead of the command; `verify` is `pre` that compares all 8 command words with them once
/// the copy is done, without waiting.
const NativeArrayDrawSwitch& NativeArrayDraw() {
    static const NativeArrayDrawSwitch value = [] {
        const char* const env = std::getenv("EDEN_NX2_NATIVE_ARRAY_DRAW");
        const std::string_view name = env != nullptr ? env : "";
        const bool verify = name == "verify";
        const bool direct = name == "direct";
        const bool pre = verify || direct || name == "pre";
        return NativeArrayDrawSwitch{pre, direct, verify};
    }();
    return value;
}

Maxwell3D::Maxwell3D(MemoryManager& memory_manager_)
    : draw_manager()
    , memory_manager{memory_manager_}
#ifdef ARCHITECTURE_x86_64
    , macro_engine(bool(Settings::values.disable_macro_jit))
#else
    , macro_engine(true)
#endif
    , upload_state{memory_manager, regs.upload}
{
    dirty.flags.flip();
    InitializeRegisterDefaults();
    execution_mask.reset();
    for (size_t i = 0; i < execution_mask.size(); i++)
        execution_mask[i] = IsMethodExecutable(u32(i));
    for (u32 method = 0; method < Regs::NUM_REGS; ++method) {
        macro_state_methods[method] = !execution_mask[method] && method != 0x157 &&
                                      method != 0x158 && NativeDrawRegisterBit(method) == 0;
    }
}

Maxwell3D::~Maxwell3D() = default;

void Maxwell3D::BindRasterizer(VideoCore::RasterizerInterface* rasterizer_) {
    rasterizer = rasterizer_;
    upload_state.BindRasterizer(rasterizer_);
}

void Maxwell3D::InitializeRegisterDefaults() {
    // Initializes registers to their default values - what games expect them to be at boot. This is
    // for certain registers that may not be explicitly set by games.

    // Reset all registers to zero
    std::memset(&regs, 0, sizeof(regs));

    // Depth range near/far is not always set, but is expected to be the default 0.0f, 1.0f. This is
    // needed for ARMS.
    for (auto& viewport : regs.viewports) {
        viewport.depth_range_near = 0.0f;
        viewport.depth_range_far = 1.0f;
    }
    for (auto& viewport : regs.viewport_transform) {
        viewport.swizzle.x.Assign(Regs::ViewportSwizzle::PositiveX);
        viewport.swizzle.y.Assign(Regs::ViewportSwizzle::PositiveY);
        viewport.swizzle.z.Assign(Regs::ViewportSwizzle::PositiveZ);
        viewport.swizzle.w.Assign(Regs::ViewportSwizzle::PositiveW);
    }

    // Doom and Bomberman seems to use the uninitialized registers and just enable blend
    // so initialize blend registers with sane values
    regs.blend.color_op = Regs::Blend::Equation::Add_D3D;
    regs.blend.color_source = Regs::Blend::Factor::One_D3D;
    regs.blend.color_dest = Regs::Blend::Factor::Zero_D3D;
    regs.blend.alpha_op = Regs::Blend::Equation::Add_D3D;
    regs.blend.alpha_source = Regs::Blend::Factor::One_D3D;
    regs.blend.alpha_dest = Regs::Blend::Factor::Zero_D3D;
    for (auto& blend : regs.blend_per_target) {
        blend.color_op = Regs::Blend::Equation::Add_D3D;
        blend.color_source = Regs::Blend::Factor::One_D3D;
        blend.color_dest = Regs::Blend::Factor::Zero_D3D;
        blend.alpha_op = Regs::Blend::Equation::Add_D3D;
        blend.alpha_source = Regs::Blend::Factor::One_D3D;
        blend.alpha_dest = Regs::Blend::Factor::Zero_D3D;
    }
    regs.stencil_front_op.fail = Regs::StencilOp::Op::Keep_D3D;
    regs.stencil_front_op.zfail = Regs::StencilOp::Op::Keep_D3D;
    regs.stencil_front_op.zpass = Regs::StencilOp::Op::Keep_D3D;
    regs.stencil_front_op.func = Regs::ComparisonOp::Always_GL;
    regs.stencil_front_func_mask = 0xFFFFFFFF;
    regs.stencil_front_mask = 0xFFFFFFFF;
    regs.stencil_two_side_enable = 1;
    regs.stencil_back_op.fail = Regs::StencilOp::Op::Keep_D3D;
    regs.stencil_back_op.zfail = Regs::StencilOp::Op::Keep_D3D;
    regs.stencil_back_op.zpass = Regs::StencilOp::Op::Keep_D3D;
    regs.stencil_back_op.func = Regs::ComparisonOp::Always_GL;
    regs.stencil_back_func_mask = 0xFFFFFFFF;
    regs.stencil_back_mask = 0xFFFFFFFF;

    regs.depth_test_func = Regs::ComparisonOp::Always_GL;
    regs.gl_front_face = Regs::FrontFace::CounterClockWise;
    regs.gl_cull_face = Regs::CullFace::Back;

    // TODO(Rodrigo): Most games do not set a point size. I think this is a case of a
    // register carrying a default value. Assume it's OpenGL's default (1).
    regs.point_size = 1.0f;

    // TODO(bunnei): Some games do not initialize the color masks (e.g. Sonic Mania). Assuming a
    // default of enabled fixes rendering here.
    for (auto& color_mask : regs.color_mask) {
        color_mask.R.Assign(1);
        color_mask.G.Assign(1);
        color_mask.B.Assign(1);
        color_mask.A.Assign(1);
    }

    for (auto& format : regs.vertex_attrib_format) {
        format.constant.Assign(1);
    }

    // NVN games expect these values to be enabled at boot
    regs.rasterize_enable = 1;
    regs.color_target_mrt_enable = 1;
    regs.framebuffer_srgb = 1;
    regs.line_width_aliased = 1.0f;
    regs.line_width_smooth = 1.0f;
    regs.gl_front_face = Maxwell3D::Regs::FrontFace::ClockWise;
    regs.polygon_mode_back = Maxwell3D::Regs::PolygonMode::Fill;
    regs.polygon_mode_front = Maxwell3D::Regs::PolygonMode::Fill;

    shadow_state = regs;
}

constexpr bool Maxwell3D::IsMethodExecutable(u32 method) {
    if (method >= MacroRegistersStart) {
        return true;
    }
    switch (method) {
    case MAXWELL3D_REG_INDEX(draw.end):
    case MAXWELL3D_REG_INDEX(draw.begin):
    case MAXWELL3D_REG_INDEX(vertex_buffer.first):
    case MAXWELL3D_REG_INDEX(vertex_buffer.count):
    case MAXWELL3D_REG_INDEX(index_buffer.first):
    case MAXWELL3D_REG_INDEX(index_buffer.count):
    case MAXWELL3D_REG_INDEX(draw_inline_index):
    case MAXWELL3D_REG_INDEX(index_buffer32_subsequent):
    case MAXWELL3D_REG_INDEX(index_buffer16_subsequent):
    case MAXWELL3D_REG_INDEX(index_buffer8_subsequent):
    case MAXWELL3D_REG_INDEX(index_buffer32_first):
    case MAXWELL3D_REG_INDEX(index_buffer16_first):
    case MAXWELL3D_REG_INDEX(index_buffer8_first):
    case MAXWELL3D_REG_INDEX(inline_index_2x16.even):
    case MAXWELL3D_REG_INDEX(inline_index_4x8.index0):
    case MAXWELL3D_REG_INDEX(vertex_array_instance_first):
    case MAXWELL3D_REG_INDEX(vertex_array_instance_subsequent):
    case MAXWELL3D_REG_INDEX(draw_texture.src_y0):
    case RootTables::SelectMethod:
    case RootTables::LoadMethod:
    case MAXWELL3D_REG_INDEX(wait_for_idle):
    case MAXWELL3D_REG_INDEX(shadow_ram_control):
    case MAXWELL3D_REG_INDEX(load_mme.instruction_ptr):
    case MAXWELL3D_REG_INDEX(load_mme.instruction):
    case MAXWELL3D_REG_INDEX(load_mme.start_address):
    case MAXWELL3D_REG_INDEX(falcon[4]):
    case MAXWELL3D_REG_INDEX(const_buffer.buffer):
    case MAXWELL3D_REG_INDEX(const_buffer.buffer) + 1:
    case MAXWELL3D_REG_INDEX(const_buffer.buffer) + 2:
    case MAXWELL3D_REG_INDEX(const_buffer.buffer) + 3:
    case MAXWELL3D_REG_INDEX(const_buffer.buffer) + 4:
    case MAXWELL3D_REG_INDEX(const_buffer.buffer) + 5:
    case MAXWELL3D_REG_INDEX(const_buffer.buffer) + 6:
    case MAXWELL3D_REG_INDEX(const_buffer.buffer) + 7:
    case MAXWELL3D_REG_INDEX(const_buffer.buffer) + 8:
    case MAXWELL3D_REG_INDEX(const_buffer.buffer) + 9:
    case MAXWELL3D_REG_INDEX(const_buffer.buffer) + 10:
    case MAXWELL3D_REG_INDEX(const_buffer.buffer) + 11:
    case MAXWELL3D_REG_INDEX(const_buffer.buffer) + 12:
    case MAXWELL3D_REG_INDEX(const_buffer.buffer) + 13:
    case MAXWELL3D_REG_INDEX(const_buffer.buffer) + 14:
    case MAXWELL3D_REG_INDEX(const_buffer.buffer) + 15:
    case MAXWELL3D_REG_INDEX(bind_groups[0].raw_config):
    case MAXWELL3D_REG_INDEX(bind_groups[1].raw_config):
    case MAXWELL3D_REG_INDEX(bind_groups[2].raw_config):
    case MAXWELL3D_REG_INDEX(bind_groups[3].raw_config):
    case MAXWELL3D_REG_INDEX(bind_groups[4].raw_config):
    case MAXWELL3D_REG_INDEX(topology_override):
    case MAXWELL3D_REG_INDEX(clear_surface):
    case MAXWELL3D_REG_INDEX(report_semaphore.query):
    case MAXWELL3D_REG_INDEX(render_enable.mode):
    case MAXWELL3D_REG_INDEX(clear_report_value):
    case MAXWELL3D_REG_INDEX(sync_info):
    case MAXWELL3D_REG_INDEX(launch_dma):
    case MAXWELL3D_REG_INDEX(inline_data):
    case MAXWELL3D_REG_INDEX(fragment_barrier):
    case MAXWELL3D_REG_INDEX(invalidate_texture_data_cache):
    case MAXWELL3D_REG_INDEX(tiled_cache_barrier):
        return true;
    default:
        return false;
    }
}

namespace {
/// Provenance mac record body of a macro call about to run (its draws carry the record's seq).
std::string ProvMacroBody(Maxwell3D& maxwell3d, u32 method, std::span<const u32> parameters,
                          std::span<const std::pair<GPUVAddr, size_t>> segments, bool dirty) {
    const auto positions = maxwell3d.GetNativeMacroPositions();
    const u32 index = ((method - MacroRegistersStart) >> 1) % static_cast<u32>(positions.size());
    std::string segs = "[";
    for (const auto& [va, words] : segments) {
        segs += fmt::format(R"({}["{:x}",{}])", segs.size() > 1 ? "," : "", va, words);
    }
    segs += ']';
    const auto& origin = VideoCommon::Prov::CurrentOrigin();
    return fmt::format(R"("m":{},"start":{},"n":{},"ph":"{:x}","segs":{},"dirty":{},"sub":{},)"
                       R"("pbe":{})",
                       index, positions[index], parameters.size(),
                       VideoCommon::Prov::Hash(parameters.data(), parameters.size_bytes()), segs,
                       dirty ? 1 : 0, origin.sub, origin.pbe);
}

u64 ProvMacro(Maxwell3D& maxwell3d, u32 method, std::span<const u32> parameters,
              std::span<const std::pair<GPUVAddr, size_t>> segments, bool dirty,
              std::string_view mode) {
    return VideoCommon::Prov::Write(
        "mac", ProvMacroBody(maxwell3d, method, parameters, segments, dirty) +
                   fmt::format(R"(,"mode":"{}","where":"back")", mode));
}

std::string_view ProvMacroMode(const MacroEngine& engine) {
    if (!engine.native_turing) {
        return "legacy";
    }
#ifdef ARCHITECTURE_arm64
    return "jit";
#else
    return "memo";
#endif
}
} // Anonymous namespace

void Maxwell3D::ProcessMacro(Core::System& system, u32 method, const u32* base_start, u32 amount, bool is_last_call) {
    if (executing_macro == 0) {
        // A macro call must begin by writing the macro method's register, not its argument.
        ASSERT((method % 2) == 0 && "Can't start macro execution by writing to the ARGS register");
        executing_macro = method;
    }

    // Nearly every call arrives whole in one method run (title 1 makes ~1,000,000 a second):
    // copy it to the stack instead of growing the parameter vector. Still a copy: the command
    // list is often guest memory read in place, which the guest may reuse while the macro runs
    // (and the macro memo stores the parameters after it ran). It is the only one: a compiled
    // call runs from it (MacroEngine::native_fifo_pending). Only accurate GPU mode rewrites the
    // parameters in place (RefreshParameters, from macro_segments), so it keeps the vector.
    if (is_last_call && macro_params.empty() && amount <= 64 && !Settings::IsGPULevelHigh()) {
        std::array<u32, 64> parameters;
        std::copy_n(base_start, amount, parameters.begin());
        ConsumeSink(system);
        const bool prov = VideoCommon::Prov::On();
        if (prov) {
            // The segments and their dirtiness only describe the call to the provenance log.
            macro_segments.emplace_back(current_dma_segment, amount);
            current_macro_dirty |= current_dirty;
            VideoCommon::Prov::CurrentOrigin().mac =
                ProvMacro(*this, executing_macro, std::span<const u32>{parameters.data(), amount},
                          macro_segments, current_macro_dirty,
                          ProvMacroMode(GetNativeMacroEngine()));
        }
        current_dirty = false;
        CallMacroMethod(system, executing_macro, std::span<const u32>{parameters.data(), amount});
        if (prov) {
            VideoCommon::Prov::CurrentOrigin().mac = 0;
        }
        macro_segments.clear();
        current_macro_dirty = false;
        return;
    }
    macro_segments.emplace_back(current_dma_segment, amount);
    current_macro_dirty |= current_dirty;
    current_dirty = false;
    macro_params.insert(macro_params.end(), base_start, base_start + amount);

    // Call the macro when there are no more parameters in the command buffer
    if (is_last_call) {
        ConsumeSink(system);
        const bool prov = VideoCommon::Prov::On();
        if (prov) {
            VideoCommon::Prov::CurrentOrigin().mac =
                ProvMacro(*this, executing_macro, macro_params, macro_segments, current_macro_dirty,
                          ProvMacroMode(GetNativeMacroEngine()));
        }
        CallMacroMethod(system, executing_macro, macro_params);
        if (prov) {
            VideoCommon::Prov::CurrentOrigin().mac = 0;
        }
        macro_params.clear();
        macro_segments.clear();
        current_macro_dirty = false;
    }
}

void Maxwell3D::RefreshParametersImpl() {
    if (!Settings::IsGPULevelHigh()) {
        return;
    }
    size_t current_index = 0;
    for (auto& segment : macro_segments) {
        if (segment.first == 0) {
            current_index += segment.second;
            continue;
        }
        if (prep != nullptr && VideoCommon::GpuSplit::Get().Active()) [[unlikely]] {
            // Draw prep worker: a ledger-checked read (the caches flushed are the back's).
            prep->FrontReadFlushed(VideoCommon::PrepRead::Mem, segment.first,
                                   &macro_params[current_index], sizeof(u32) * segment.second);
        } else {
            memory_manager.ReadBlock(segment.first, &macro_params[current_index],
                                     sizeof(u32) * segment.second);
        }
        current_index += segment.second;
    }
}

u32 Maxwell3D::GetMaxCurrentVertices() {
    u32 num_vertices = 0;
    for (size_t index = 0; index < Regs::NumVertexArrays; ++index) {
        const auto& array = regs.vertex_streams[index];
        if (array.enable == 0) {
            continue;
        }
        const auto& attribute = regs.vertex_attrib_format[index];
        if (attribute.constant) {
            num_vertices = (std::max)(num_vertices, 1U);
            continue;
        }
        const auto& limit = regs.vertex_stream_limits[index];
        const GPUVAddr gpu_addr_begin = array.Address();
        const GPUVAddr gpu_addr_end = limit.Address() + 1;
        const u64 stream_size = GetNativeMacroEngine().native_turing
                                    ? regs.NativeVertexStreamSize(index)
                                    : gpu_addr_end - gpu_addr_begin;
        const u32 address_size = static_cast<u32>((std::min<u64>)(stream_size, (std::numeric_limits<u32>::max)()));
        num_vertices = (std::max)(
            num_vertices, address_size / (std::max)(attribute.SizeInBytes(), array.stride.Value()));
        break;
    }
    return num_vertices;
}

size_t Maxwell3D::EstimateIndexBufferSize() {
    GPUVAddr start_address = regs.index_buffer.StartAddress();
    GPUVAddr end_address = regs.index_buffer.EndAddress();
    auto const byte_size = regs.index_buffer.FormatSizeInBytes();
    auto const max_size = 1ull << (byte_size * CHAR_BIT);
    auto const upper_cap = GetMaxCurrentVertices() * 4 * byte_size;
    auto const lower_cap = std::min<size_t>(size_t(end_address - start_address), upper_cap);
    return std::min<size_t>(memory_manager.GetMemoryLayoutSize(start_address, byte_size * max_size) / byte_size, lower_cap);
}

void Maxwell3D::NoteReplayOcclWrite(u32 method) const {
    // Whether a replay can show the occlusion test HLE's register state (its macro's 0x154/0x155
    // writes, and render_enable.mode, which holds 1 where the host GPU decided).
    if (method != MAXWELL3D_REG_INDEX(render_enable.mode)) {
        return;
    }
    static std::atomic<bool> warned{};
    if (hle_condition_on_host_seen && !warned.exchange(true, std::memory_order_relaxed)) {
        LOG_WARNING(HW_GPU,
                    "render_enable.mode replayed from shadow RAM after occlusion test HLE writes "
                    "the host GPU decided: the replay may draw (True) where the guest's compare "
                    "failed (once)");
    }
}

void Maxwell3D::ConsumeSinkImpl(Core::System& system) {
    const auto control = shadow_state.shadow_ram_control;
    // Sunk methods are state writes only (not in execution_mask): skip unchanged values, as
    // CallMethod does.
    const auto process = [&](u32 method, u32 raw, u32 value) {
#ifdef ARCHITECTURE_x86_64
        if (TuringMacroJit::RtAnomaly::Configured()) {
            TuringMacroJit::RtAnomaly::Check(method, value);
        }
#endif
        if (regs.reg_array[method] != value ||
            (native_draw_register_mask & NativeDrawRegisterBit(method))) {
            ProcessDirtyRegisters(method, value);
        }
    };
    if (control == Regs::ShadowRamControl::Track || control == Regs::ShadowRamControl::TrackWithFilter) {
        for (auto [method, value] : method_sink) {
            OverwriteNativeDrawRegister(method, true);
            shadow_state.reg_array[method] = value;
            process(method, value, value);
        }
    } else if (control == Regs::ShadowRamControl::Replay) {
        for (auto [method, value] : method_sink)
            process(method, value, ProcessShadowRam(method, value));
    } else {
        for (auto [method, value] : method_sink)
            process(method, value, value);
    }
    method_sink.clear();
}

void Maxwell3D::ProcessMethodCall(u32 method, u32 argument, u32 nonshadow_argument, bool is_last_call) {
    // Waiting instances (DrawManager::HasDeferredDraw) are drawn before these take effect only
    // because executable methods are never dropped as same-value writes.
    static_assert(IsMethodExecutable(MAXWELL3D_REG_INDEX(wait_for_idle)) &&
                  IsMethodExecutable(MAXWELL3D_REG_INDEX(fragment_barrier)) &&
                  IsMethodExecutable(MAXWELL3D_REG_INDEX(tiled_cache_barrier)) &&
                  IsMethodExecutable(MAXWELL3D_REG_INDEX(invalidate_texture_data_cache)) &&
                  IsMethodExecutable(MAXWELL3D_REG_INDEX(sync_info)));
    if (GetNativeMacroEngine().native_turing && method == MAXWELL3D_REG_INDEX(clear_surface)) {
        LOG_DEBUG(HW_GPU, "Native GPU surface clear: value={:#x}", argument);
    }
    switch (method) {
    case RootTables::SelectMethod:
        UpCensus::Add(UpCensus::C::RootTableSelects);
        return root_tables.Select(argument);
    case RootTables::LoadMethod:
        UpCensus::Add(UpCensus::C::RootTableLoads);
        return root_tables.Load(argument);
    case MAXWELL3D_REG_INDEX(wait_for_idle):
        return rasterizer->WaitForIdle();
    case MAXWELL3D_REG_INDEX(shadow_ram_control):
        shadow_state.shadow_ram_control = static_cast<Regs::ShadowRamControl>(nonshadow_argument);
        return;
    case MAXWELL3D_REG_INDEX(load_mme.instruction_ptr):
        return GetNativeMacroEngine().ClearCode(regs.load_mme.instruction_ptr);
    case MAXWELL3D_REG_INDEX(load_mme.instruction):
        return GetNativeMacroEngine().AddCode(regs.load_mme.instruction_ptr, argument);
    case MAXWELL3D_REG_INDEX(load_mme.start_address):
        return ProcessMacroBind(argument);
    case MAXWELL3D_REG_INDEX(falcon[4]):
        return ProcessFirmwareCall4();
    case MAXWELL3D_REG_INDEX(const_buffer.buffer):
    case MAXWELL3D_REG_INDEX(const_buffer.buffer) + 1:
    case MAXWELL3D_REG_INDEX(const_buffer.buffer) + 2:
    case MAXWELL3D_REG_INDEX(const_buffer.buffer) + 3:
    case MAXWELL3D_REG_INDEX(const_buffer.buffer) + 4:
    case MAXWELL3D_REG_INDEX(const_buffer.buffer) + 5:
    case MAXWELL3D_REG_INDEX(const_buffer.buffer) + 6:
    case MAXWELL3D_REG_INDEX(const_buffer.buffer) + 7:
    case MAXWELL3D_REG_INDEX(const_buffer.buffer) + 8:
    case MAXWELL3D_REG_INDEX(const_buffer.buffer) + 9:
    case MAXWELL3D_REG_INDEX(const_buffer.buffer) + 10:
    case MAXWELL3D_REG_INDEX(const_buffer.buffer) + 11:
    case MAXWELL3D_REG_INDEX(const_buffer.buffer) + 12:
    case MAXWELL3D_REG_INDEX(const_buffer.buffer) + 13:
    case MAXWELL3D_REG_INDEX(const_buffer.buffer) + 14:
    case MAXWELL3D_REG_INDEX(const_buffer.buffer) + 15:
        return ProcessCBData(argument);
    case MAXWELL3D_REG_INDEX(bind_groups[0].raw_config):
        return ProcessCBBind(0);
    case MAXWELL3D_REG_INDEX(bind_groups[1].raw_config):
        return ProcessCBBind(1);
    case MAXWELL3D_REG_INDEX(bind_groups[2].raw_config):
        return ProcessCBBind(2);
    case MAXWELL3D_REG_INDEX(bind_groups[3].raw_config):
        return ProcessCBBind(3);
    case MAXWELL3D_REG_INDEX(bind_groups[4].raw_config):
        return ProcessCBBind(4);
    case MAXWELL3D_REG_INDEX(report_semaphore.query):
        return ProcessQueryGet();
    case MAXWELL3D_REG_INDEX(render_enable.mode):
        return ProcessQueryCondition();
    case MAXWELL3D_REG_INDEX(clear_report_value):
        return ProcessCounterReset();
    case MAXWELL3D_REG_INDEX(sync_info):
        return ProcessSyncPoint();
    case MAXWELL3D_REG_INDEX(launch_dma):
        return upload_state.ProcessExec(regs.launch_dma.memory_layout.Value() == Regs::LaunchDMA::Layout::Pitch);
    case MAXWELL3D_REG_INDEX(inline_data):
        upload_state.ProcessData(argument, is_last_call);
        return;
    case MAXWELL3D_REG_INDEX(fragment_barrier):
        return rasterizer->FragmentBarrier();
    case MAXWELL3D_REG_INDEX(invalidate_texture_data_cache):
        rasterizer->InvalidateGPUCache();
        return rasterizer->WaitForIdle();
    case MAXWELL3D_REG_INDEX(tiled_cache_barrier):
        return rasterizer->TiledCacheBarrier();
    default:
        draw_manager.ProcessMethodCall(*this, method, argument);
        break;
    }
}

bool Maxwell3D::MaterializeNativeIndirectDimensions() {
    if (!native_indirect_dimensions) return true;
    std::array<u32, 3> dimensions;
    if (!rasterizer->ReadNativeIndirectDimensions(native_indirect_dimensions, dimensions)) {
        GetNativeMacroEngine().native_execution_failed = true;
        return false;
    }
    std::copy(dimensions.begin(), dimensions.end(), native_data_ram.begin() + 0x20);
    native_indirect_dimensions.reset();
    static u32 logged{};
    if (logged++ < 8) LOG_INFO(HW_GPU, "Native indirect dimensions materialized by graphics");
    return true;
}

void Maxwell3D::PruneNativeIndirectDraws() {
    std::erase_if(native_indirect_draws, [this](const auto& pending) {
        if (pending.register_mask || pending.shadow_mask || pending.manager_pending)
            return false;
        native_draw_pending_words -= pending.words;
        return true;
    });
}

void Maxwell3D::OverwriteNativeDrawRegisterSlow(u32 bit, bool shadow) {
    auto& mask = shadow ? native_draw_shadow_mask : native_draw_register_mask;
    mask &= ~bit;
    if (bit == 1) {
        // firstIndex is unconditionally overwritten, so only one batch owns it.
        for (auto it = native_indirect_draws.rbegin(); it != native_indirect_draws.rend(); ++it) {
            auto& pending_mask = shadow ? it->shadow_mask : it->register_mask;
            if (!(pending_mask & bit))
                continue;
            pending_mask &= ~bit;
            if (!it->register_mask && !it->shadow_mask && !it->manager_pending) {
                native_draw_pending_words -= it->words;
                native_indirect_draws.erase(std::prev(it.base()));
            }
            break;
        }
        return;
    }
    for (auto& pending : native_indirect_draws) {
        (shadow ? pending.shadow_mask : pending.register_mask) &= ~bit;
    }
    PruneNativeIndirectDraws();
}

void Maxwell3D::PrepareNativeDrawBegin(bool first_instance) {
    if (!native_draw_manager_pending)
        return;
    if (!first_instance) {
        MaterializeNativeIndirectDraw(0x586);
        return;
    }
    // A fresh BEGIN resets the instance loop. Its END replaces the remaining draw state.
    for (auto& pending : native_indirect_draws)
        pending.manager_pending = false;
    native_draw_manager_pending = false;
    PruneNativeIndirectDraws();
}

void Maxwell3D::PrepareNativeDrawEnd() {
    // A native array draw's vertex first and count matter only to an END that reads them.
    const auto& draw = draw_manager.draw_state;
    const u32 unread = draw.draw_indexed || draw.draw_mode == DrawManager::DrawMode::InlineIndex
                           ? NativeArrayDrawRegisterMask
                           : 0;
    if (!native_draw_hle_active &&
        (native_draw_manager_pending || (native_draw_register_mask & ~unread))) {
        MaterializeNativeIndirectDraw(0x585);
    }
}

void Maxwell3D::PrepareNativeInstanceContinuation() {
    if (native_draw_manager_pending)
        MaterializeNativeIndirectDraw();
}

void Maxwell3D::MaterializeNativeIndirectDraw(u32 observer, bool wait) {
    if (native_indirect_draws.empty())
        return;
    static u32 logs{};
    if (wait && logs++ < 16) {
        LOG_INFO(HW_GPU,
                 "Native indirect graphics materialize observer={:#x} registers={:#x} shadow={:#x} "
                 "manager={} batches={}",
                 observer, native_draw_register_mask, native_draw_shadow_mask,
                 native_draw_manager_pending, native_indirect_draws.size());
    }
    // An array draw's command words, kept by the read for its apply.
    std::array<u32, 4> array_words{};
    RetireNativeIndirectPrefix(
        native_indirect_draws,
        [&](const auto& pending, std::span<u32> words) {
            if (!wait) {
                if (!rasterizer->TryReadNativeIndirectParameters(pending.snapshot, words))
                    return false;
            } else if (!rasterizer->ReadNativeIndirectParameters(pending.snapshot, words)) {
                if (!pending.array || !rasterizer->IsNullNativeToken(pending.snapshot)) {
                    GetNativeMacroEngine().native_execution_failed = true;
                    throw Shader::RuntimeError(
                        "Native indirect draw state could not be materialized");
                }
                // No snapshot (draw prep's null token): its draw was dropped, its vertex first
                // and count read 0.
                static u32 zero_logs{};
                if (++zero_logs <= 8 || std::has_single_bit(zero_logs)) {
                    LOG_WARNING(HW_GPU,
                                "Native array draw without a snapshot: its vertex first and count "
                                "retire as 0 ({} times)",
                                zero_logs);
                }
                std::ranges::fill(words, 0U);
            }
            if (pending.array)
                std::copy_n(words.begin(), array_words.size(), array_words.begin());
            return true;
        },
        [&](const auto& pending, const NativeMultiDrawFinalState& result) {
            native_draw_pending_words -= pending.words;
            const auto write = [&](u32 method, u32 value) {
                const u32 bit = NativeDrawRegisterBit(method);
                if (pending.register_mask & bit) {
                    regs.reg_array[method] = value;
                    NotePrepReg(method);
                    for (const auto& table : dirty.tables)
                        dirty.flags[table[method]] = true;
                }
                if (pending.shadow_mask & bit)
                    shadow_state.reg_array[method] = value;
            };
            if (pending.array) {
                // VkDrawIndirectCommand: the vertex count and first vertex.
                write(0x35e, array_words[0]);
                write(0x35d, array_words[2]);
                return;
            }
            write(0x5f7, result.first_index);
            if (!result.last_draw)
                return;
            const auto& record = *result.last_draw;
            write(0x5f8, record[0]);
            write(0x586, pending.topology | (record[1] > 1 ? 1U << 26 : 0));
            write(0x585, 0);
            if (pending.manager_pending) {
                prep_draw_touched = true;
                auto& state = draw_manager.draw_state;
                state.topology = static_cast<Regs::PrimitiveTopology>(pending.topology);
                state.index_buffer = pending.index_buffer;
                state.index_buffer.first = record[2];
                state.index_buffer.count = record[0];
                state.base_index = record[3];
                state.base_instance = record[4];
                state.draw_indexed = false;
                state.instance_count = 0;
                state.draw_mode = record[1] > 1 ? DrawManager::DrawMode::Instance
                                                : DrawManager::DrawMode::General;
                draw_manager.instance_index = record[1] - 1;
            }
        });
    native_draw_register_mask = native_draw_shadow_mask = 0;
    native_draw_manager_pending = false;
    for (const auto& pending : native_indirect_draws) {
        native_draw_register_mask |= pending.register_mask;
        native_draw_shadow_mask |= pending.shadow_mask;
        native_draw_manager_pending |= pending.manager_pending;
    }
}

#ifdef NX2_COH_DIAG
void Maxwell3D::NoteIndirectRead(u32 method, GPUVAddr source, u32 count) {
    namespace Feed = VideoCommon::CohBook::Feed;
    auto& check = VideoCommon::BookDropped::check;
    const auto under_way = check.under_way.load(std::memory_order_acquire);
    if (!under_way || !GetNativeMacroEngine().native_turing) return;
    const auto positions = GetNativeMacroPositions();
    const u32 macro = executing_macro ? executing_macro : method;
    const u32 start = positions[((macro - MacroRegistersStart) >> 1) % positions.size()];
    const auto& code = GetNativeMacroEngine().native_code;
    // Words of a record: {index count, instances, first index, base vertex, base instance}, or {vertex count, first}.
    u32 words = 0;
    if (executing_macro && method == executing_macro + 1) {
        if (count == 5 && macro_params.size() == 1 && IsNativeIndexedDraw(code, start)) words = 5;
        else if (NativeMultiDrawCount(macro_params, count) && IsNativeMultiDraw(code, start)) words = 5;
    } else if (!executing_macro && count == 2 && method % 2 == 0 && IsNativeArrayDraw(code, start)) {
        words = 2;
    }
    if (words == 0) return;
    void* const scheduler = check.scheduler.load(std::memory_order_relaxed);
    const auto open = [&](u64 tick) { return under_way(scheduler, tick); };
    static u64 records{};
    for (u32 at = 0; at < count; at += words) {
        const u64 nr = records++;
        const bool timed = nr % 64 == 1;
        const auto begun = timed ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        const GPUVAddr record = source + at * sizeof(u32);
        const u64 bytes = words * sizeof(u32);
        // First the questions, then the words: a write that ends in between must not look finished.
        bool listed = true;
        u64 who = 0, device_at = 0;
        VideoCommon::BookDropped::Check::Found writing;
        bool mapped = true;
        for (GPUVAddr piece = record; piece < record + bytes;) {
            const GPUVAddr stop = (std::min<GPUVAddr>)(record + bytes, (piece & ~GPUVAddr{0xfff}) + 0x1000);
            const auto device = memory_manager.GpuToCpuAddress(piece);
            if (!device) {
                mapped = false;
                break;
            }
            if (device_at == 0) device_at = *device;
            listed &= Feed::MemoryListed(*device, *device + (stop - piece), &who);
            if (!writing.pending) writing = check.Look(*device, *device + (stop - piece), open);
            if (piece == record && nr % VideoCommon::BookDropped::Check::PlantEvery == 0)
                check.Plant(*device, *device + (stop - piece), open);
            piece = stop;
        }
        if (!mapped) continue;
        std::array<u32, 5> value{};
        if (const u8* const span = memory_manager.GetSpan(record, bytes)) {
            std::memcpy(value.data(), span, bytes);
        } else {
            memory_manager.ReadBlockUnsafe(record, value.data(), bytes);
        }
        check.clean.fetch_add(1, std::memory_order_relaxed);
        const bool draws = value[0] != 0 && (words == 2 || value[1] != 0);
        if (!draws) {
            check.dropped.fetch_add(1, std::memory_order_relaxed);
            check.asked.fetch_add(1, std::memory_order_relaxed);
        }
        if (timed) {
            check.timed.fetch_add(1, std::memory_order_relaxed);
            check.timed_ns.fetch_add(static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - begun).count()),
                                     std::memory_order_relaxed);
        }
        if (listed && !writing.pending) continue;
        (draws ? check.drawn_not_newest : check.not_newest).fetch_add(1, std::memory_order_relaxed);
        if (!draws) {
            if (!listed) check.by_book.fetch_add(1, std::memory_order_relaxed);
            if (writing.pending) check.by_chip.fetch_add(1, std::memory_order_relaxed);
        }
        static u32 printed{};
        if (printed++ < 16) {
            LOG_WARNING(HW_GPU,
                        "coh_op dropped NOT NEWEST: picture {} record {:#x} device {:#x} macro {:#x} words {:#x},{:#x},{:#x} {}; memory a holder={} (else {:#x}); "
                        "the chip still writes={} {:#x}..{:#x} tick {} program {:016x}",
                        VideoCommon::BookDoor::TracePicture(), record, device_at, start, value[0], value[1], value[2], draws ? "drawn" : "dropped", listed, who,
                        writing.pending, writing.begin, writing.end, writing.tick, writing.program);
        }
    }
}
#endif

bool Maxwell3D::TryNativeGpuMacroParameters(Core::System& system, u32 method, GPUVAddr source,
                                            u32 count) {
    if (GetNativeMacroEngine().native_turing && !executing_macro && count == 2 &&
        method % 2 == 0)
        return TryNativeArrayDraw(system, method, source);
    if (!GetNativeMacroEngine().native_turing || !executing_macro ||
        method != executing_macro + 1)
        return false;
    const u32 start = GetNativeMacroPositions()[((executing_macro - MacroRegistersStart) >> 1) %
                                                GetNativeMacroPositions().size()];
    const bool multi = IsNativeMultiDraw(GetNativeMacroEngine().native_code, start);
    if (!multi && !IsNativeIndexedDraw(GetNativeMacroEngine().native_code, start))
        return false;
    const auto reject = [&](size_t reason, const char* description) {
        if (VideoCommon::Prov::On()) {
            const auto& origin = VideoCommon::Prov::CurrentOrigin();
            VideoCommon::Prov::Write(
                "natrej", fmt::format(R"("reason":{},"why":"{}","m":{},"start":{},"multi":{},)"
                                      R"("prefix":{},"words":{},"src":"{:x}","sub":{},"pbe":{})",
                                      reason, description, (executing_macro - MacroRegistersStart) >> 1,
                                      start, multi ? 1 : 0, macro_params.size(), count, source,
                                      origin.sub, origin.pbe));
        }
        static std::array<u32, 8> rejected{};
        if (rejected[reason]++ < 4) {
            LOG_INFO(HW_GPU,
                     "Native indirect graphics fallback: {} prefix={} words={} source={:#x}",
                     description, macro_params.size(), count, source);
        }
        return false;
    };
    if (current_macro_dirty)
        return reject(0, "dirty prefix");
    ConsumeSink(system);
    if (shadow_state.shadow_ram_control == Regs::ShadowRamControl::Replay ||
        regs.transform_feedback_enabled || draw_manager.draw_state.draw_indexed ||
        count > 256 * 1024)
        return reject(1, "shadow/transform-feedback/draw state");
    const std::optional<u32> draw_count = multi ? NativeMultiDrawCount(macro_params, count)
        : (macro_params.size() == 1 && count == 5 ? std::optional<u32>{1} : std::nullopt);
    if (!draw_count) return reject(2, "prefix/count/stride");
    // The native topology word also contains instance flags. Start with the common,
    // directly representable triangle-list form; all other forms retain the interpreter.
    if (macro_params[multi ? 2 : 0] != static_cast<u32>(Regs::PrimitiveTopology::Triangles))
        return reject(3, "topology");
    if (regs.primitive_topology_control == Regs::PrimitiveTopologyControl::UseSeparateState &&
        regs.topology_override != Regs::PrimitiveTopologyOverride::None &&
        regs.topology_override != Regs::PrimitiveTopologyOverride::Triangles)
        return reject(3, "topology override");
    const auto& index = regs.index_buffer;
    static u32 index_logs{};
    if (index_logs++ < 8) {
        LOG_INFO(HW_GPU, "Native indirect graphics index start={:#x} end={:#x} format={}",
                 index.StartAddress(), index.EndAddress(), static_cast<u32>(index.format));
    }
    if (static_cast<u32>(index.format) > static_cast<u32>(Regs::IndexFormat::UnsignedInt))
        return reject(4, "index format");
    // The index range and constant buffer page checks below only read the page tables and the
    // kind map: their answers are kept by mapping generation (read before they are computed).
    // EDEN_NX2_ALIAS_SHADOW=1 recomputes every kept answer and logs any difference.
    static const bool shadow = [] {
        const char* value = std::getenv("EDEN_NX2_ALIAS_SHADOW");
        return value && value[0] == '1';
    }();
    static u64 shadow_checks{};
    static u64 shadow_mismatches{};
    // EDEN_NX2_ALIAS_STATS=1: hits and misses of the proofs below.
    static const bool proof_stats = [] {
        const char* value = std::getenv("EDEN_NX2_ALIAS_STATS");
        return value && value[0] == '1';
    }();
    static std::array<u64, 4> proof_counts{}; // index hit/miss, binding hit/miss
    const auto count_proof = [&](size_t which) {
        if (!proof_stats) return;
        ++proof_counts[which];
        if (((proof_counts[0] + proof_counts[1]) & ((u64{1} << 20) - 1)) == 0 && which < 2) {
            LOG_INFO(HW_GPU, "Native indirect proofs: index hits {} misses {}, binding hits {} misses {}",
                     proof_counts[0], proof_counts[1], proof_counts[2], proof_counts[3]);
        }
    };
    const auto shadow_compare = [&](bool same, const char* what, GPUVAddr address, u64 size) {
        ++shadow_checks;
        if (!same && shadow_mismatches++ < 16) {
            LOG_ERROR(HW_GPU, "Native indirect proof shadow mismatch: {} address={:#x} size={:#x}",
                      what, address, size);
        }
        if ((shadow_checks & ((u64{1} << 20) - 1)) == 0) {
            LOG_INFO(HW_GPU, "Native indirect proof shadow: {} checks {} mismatches", shadow_checks,
                     shadow_mismatches);
        }
    };
    const size_t memory_id = memory_manager.GetID();
    const u64 mapping_generation = memory_manager.MappingGeneration();
    // Zero when the index range is unusable.
    const auto index_mapping = [&](GPUVAddr start, GPUVAddr end) -> u64 {
        u64 bytes{};
        if (end == 0 || end == ~GPUVAddr{0}) {
            // Native NVN may omit the legacy limit. Bind the complete contiguous resource,
            // rather than guessing its size from vertex counts or stale indirect arguments.
            const u64 layout_size = memory_manager.GetMemoryLayoutSize(start);
            const u64 probe_size = std::min<u64>(layout_size, u64{std::numeric_limits<u32>::max()} + 1);
            bytes = memory_manager.MaxContinuousRange(start, probe_size);
        } else if (end > start) {
            bytes = end - start;
        }
        if (!bytes || bytes > std::numeric_limits<u32>::max() ||
            !memory_manager.IsFullyMappedRange(start, bytes) ||
            !memory_manager.IsContinuousRange(start, bytes))
            return 0;
        return bytes;
    };
    struct IndexProof {
        size_t memory_id;
        u64 generation; // 0 when empty
        GPUVAddr start;
        GPUVAddr end;
        u64 byte_size;
    };
    static std::array<IndexProof, 1024> index_proofs{};
    u64 byte_size{};
    {
        const GPUVAddr start = index.StartAddress();
        const GPUVAddr end = index.EndAddress();
        const u64 hash = (start * 0x9E3779B97F4A7C15ULL) ^ (end * 0xC2B2AE3D27D4EB4FULL);
        auto& proof = index_proofs[((hash ^ (hash >> 29)) >> 32) % index_proofs.size()];
        if (proof.generation == mapping_generation && proof.memory_id == memory_id &&
            proof.start == start && proof.end == end) {
            byte_size = proof.byte_size;
            count_proof(0);
            if (shadow) shadow_compare(index_mapping(start, end) == byte_size, "index", start, end);
        } else {
            byte_size = index_mapping(start, end);
            count_proof(1);
            proof = IndexProof{memory_id, mapping_generation, start, end, byte_size};
        }
    }
    if (!byte_size)
        return reject(4, "index mapping");
    byte_size -= byte_size % index.FormatSizeInBytes();
    const u32 index_count = static_cast<u32>(byte_size / index.FormatSizeInBytes());
    if (index_logs <= 8) LOG_INFO(HW_GPU, "Native indirect graphics index binding bytes={:#x}", byte_size);
    const auto& vertex_cbuf = state.shader_stages[0].const_buffers[0];
    if (!index_count || !vertex_cbuf.enabled || vertex_cbuf.address != regs.const_buffer.Address() ||
        vertex_cbuf.size < 0x64c || regs.const_buffer.size < 0x64c ||
        !memory_manager.IsFullyMappedRange(regs.const_buffer.Address() + 0x640, 12))
        return reject(5, "constant buffer binding");
    const auto parameter_address = memory_manager.GpuToCpuAddress(vertex_cbuf.address + 0x640);
    if (!parameter_address || ((vertex_cbuf.address + 0x640) & 0xfff) > 0xff4)
        return reject(5, "constant buffer parameter mapping");
    // Check each mapped physical page: distinct GPU addresses may alias the driver words. Only
    // bank zero at its original base has shader replacements.
    const auto binding_aliases_walked = [&](GPUVAddr base, u32 size) {
        for (u64 offset = 0; offset < size;) {
            const GPUVAddr address = base + offset;
            const u64 bytes = std::min<u64>(size - offset, 0x1000 - (address & 0xfff));
            const auto physical = memory_manager.GpuToCpuAddress(address);
            if (physical && *physical < *parameter_address + 12 &&
                *parameter_address < *physical + bytes) {
                return true;
            }
            offset += bytes;
        }
        return false;
    };
    // The same pages as device ranges (adjacent pages merged), kept by mapping generation.
    struct BindingPages {
        size_t memory_id;
        u64 generation; // 0 when empty
        GPUVAddr address;
        u32 size;
        boost::container::small_vector<std::pair<DAddr, u64>, 4> ranges;
    };
    static std::array<BindingPages, 1024> binding_proofs{};
    const auto binding_pages = [&](GPUVAddr base, u32 size) -> const BindingPages& {
        const u64 hash = (base * 0x9E3779B97F4A7C15ULL) ^ (u64{size} * 0xC2B2AE3D27D4EB4FULL);
        auto& proof = binding_proofs[((hash ^ (hash >> 29)) >> 32) % binding_proofs.size()];
        if (proof.generation == mapping_generation && proof.memory_id == memory_id &&
            proof.address == base && proof.size == size) {
            count_proof(2);
            return proof;
        }
        count_proof(3);
        proof.memory_id = memory_id;
        proof.generation = mapping_generation;
        proof.address = base;
        proof.size = size;
        proof.ranges.clear();
        for (u64 offset = 0; offset < size;) {
            const GPUVAddr address = base + offset;
            const u64 bytes = std::min<u64>(size - offset, 0x1000 - (address & 0xfff));
            if (const auto physical = memory_manager.GpuToCpuAddress(address)) {
                if (!proof.ranges.empty() &&
                    proof.ranges.back().first + proof.ranges.back().second == *physical) {
                    proof.ranges.back().second += bytes;
                } else {
                    proof.ranges.emplace_back(*physical, bytes);
                }
            }
            offset += bytes;
        }
        return proof;
    };
    for (const auto& stage : state.shader_stages) {
        for (size_t bank = 0; bank < stage.const_buffers.size(); ++bank) {
            const auto& binding = stage.const_buffers[bank];
            if (!binding.enabled || !binding.size ||
                (bank == 0 && binding.address == vertex_cbuf.address)) continue;
            if (binding.size > Regs::MaxConstBufferSize) return reject(5, "constant buffer range");
            const auto& pages = binding_pages(binding.address, binding.size);
            const bool aliases = std::ranges::any_of(pages.ranges, [&](const auto& range) {
                return range.first < *parameter_address + 12 &&
                       *parameter_address < range.first + range.second;
            });
            if (shadow) {
                shadow_compare(aliases == binding_aliases_walked(binding.address, binding.size),
                               "constant buffer", binding.address, binding.size);
            }
            if (aliases) return reject(5, "constant buffer parameter alias");
        }
    }
    prep_draw_touched = true;
    const auto old_topology = draw_manager.draw_state.topology;
    draw_manager.draw_state.topology = Regs::PrimitiveTopology::Triangles;
    const bool supported = rasterizer->CanUseNativeDrawIndirect(*draw_count);
    draw_manager.draw_state.topology = old_topology;
    prep_draw_touched = true;
    if (!supported) return reject(6, "shader preflight");
    if (++native_draw_retire_counter >= 64) {
        native_draw_retire_counter = 0;
        MaterializeNativeIndirectDraw(0, false);
    }
    // Bound unresolved history even if the GPU is stalled. Normal retirement never waits.
    if (native_indirect_draws.size() >= 16384 ||
        native_draw_pending_words + count > 2 * 1024 * 1024) MaterializeNativeIndirectDraw();
    const auto snapshot = rasterizer->CaptureNativeIndirectParameters(source, count * sizeof(u32));
    if (!snapshot) return reject(7, "snapshot");
    draw_manager.DrawDeferred(*this);
    // Provenance: the batch's draw (DrawIndexedIndirect below) carries the nat seq as its macro.
    const bool prov = VideoCommon::Prov::On();
    if (prov) {
        const auto& origin = VideoCommon::Prov::CurrentOrigin();
        VideoCommon::Prov::CurrentOrigin().mac = VideoCommon::Prov::Write(
            "nat", fmt::format(R"("m":{},"start":{},"multi":{},"draws":{},"prefix":{},"words":{},)"
                               R"("src":"{:x}","snap":{},"ph":"{:x}","sub":{},"pbe":{})",
                               (executing_macro - MacroRegistersStart) >> 1, start, multi ? 1 : 0,
                               *draw_count, macro_params.size(), count, source, snapshot->id,
                               VideoCommon::Prov::Hash(macro_params.data(),
                                                       macro_params.size() * sizeof(u32)),
                               origin.sub, origin.pbe));
    }
    SCOPE_EXIT {
        if (prov) {
            VideoCommon::Prov::CurrentOrigin().mac = 0;
        }
    };
    const auto saved_draw_state = draw_manager.draw_state;
    const u32 saved_instance_index = draw_manager.instance_index;
    executing_macro = 0;
    macro_params.clear();
    macro_segments.clear();
    current_macro_dirty = current_dirty = false;
    // These values are supplied per draw by the shader replacement builtins.
    CallMethod(system, 0x446, 0, true);
    CallMethod(system, 0x50d, 0, true);
    CallMethod(system, 0x50e, 0, true);
    {
        SCOPE_EXIT {
            prep_draw_touched = true;
            engine_state = EngineHint::None;
            replace_table.clear();
            native_draw_hle_active = false;
            draw_manager.draw_state = saved_draw_state;
            draw_manager.instance_index = saved_instance_index;
        };
        engine_state = multi ? EngineHint::NativeIndirectMulti : EngineHint::NativeIndirectSingle;
        native_draw_hle_active = true;
        SetHLEReplacementAttributeType(0, 0x640, HLEReplacementAttributeType::BaseVertex);
        SetHLEReplacementAttributeType(0, 0x644, HLEReplacementAttributeType::BaseInstance);
        if (multi) SetHLEReplacementAttributeType(0, 0x648, HLEReplacementAttributeType::DrawID);
        draw_manager.indirect_state = {
            .is_byte_count = false,
            .is_indexed = true,
            .include_count = false,
            .count_start_address = 0,
            .indirect_start_address = source,
            .buffer_size = size_t{count} * sizeof(u32),
            .max_draw_counts = *draw_count,
            .stride = 5 * sizeof(u32),
        };
        dirty.flags[VideoCommon::Dirty::IndexBuffer] = true;
        draw_manager.DrawIndexedIndirect(*this, Regs::PrimitiveTopology::Triangles, 0, index_count,
                                         index.StartAddress() + byte_size);
    }
    // Every accepted batch writes firstIndex, even if all instance counts are zero.
    OverwriteNativeDrawRegister(0x5f7, false);
    const bool tracking = shadow_state.shadow_ram_control == Regs::ShadowRamControl::Track ||
                          shadow_state.shadow_ram_control == Regs::ShadowRamControl::TrackWithFilter;
    if (tracking) OverwriteNativeDrawRegister(0x5f7, true);
    native_indirect_draws.push_back({snapshot, index, count, 4, 15, tracking ? 15U : 0U, true});
    native_draw_pending_words += count;
    native_draw_register_mask |= 15;
    if (tracking) native_draw_shadow_mask |= 15;
    native_draw_manager_pending = true;
    CallMethod(system, 0x8e3, 0x640, true);
    CallMethod(system, 0x8e4, 0, true);
    CallMethod(system, 0x8e5, 0, true);
    if (multi) CallMethod(system, 0x8e6, 0, true);
    static u32 logs{};
    if (logs++ < 16) LOG_INFO(HW_GPU, "Native indirect graphics batch kind={} draws={} source={:#x}",
                            multi ? "multi" : "single", *draw_count, source);
    return true;
}

bool Maxwell3D::TryNativeArrayDraw(Core::System& system, u32 method, GPUVAddr source) {
    namespace Perf = VideoCommon::Nx2Perf;
    const auto& config = NativeArrayDraw();
    const auto& positions = GetNativeMacroPositions();
    if (!IsNativeArrayDraw(GetNativeMacroEngine().native_code,
                           positions[((method - MacroRegistersStart) >> 1) % positions.size()]))
        return false;
    ConsumeSink(system);
    if (shadow_state.shadow_ram_control == Regs::ShadowRamControl::Replay)
        return false;
    if (regs.transform_feedback_enabled)
        return false;
    // After an index count write the macro's END draws indexed (DrawEnd).
    if (draw_manager.draw_state.draw_indexed)
        return false;
    // Its BEGIN word 0 is points, unless the separate topology state overrides it.
    auto& draw = draw_manager.draw_state;
    const auto saved_topology = draw.topology;
    draw.topology = Regs::PrimitiveTopology::Points;
    draw_manager.UpdateTopology(*this);
    const auto topology = draw.topology;
    draw.topology = saved_topology;
    switch (topology) {
    case Regs::PrimitiveTopology::Points:
    case Regs::PrimitiveTopology::Lines:
    case Regs::PrimitiveTopology::LineStrip:
    case Regs::PrimitiveTopology::Triangles:
    case Regs::PrimitiveTopology::TriangleStrip:
        break;
    default:
        return false;
    }
    if ((source & 0xfff) > 0x1000 - 2 * sizeof(u32) ||
        !memory_manager.IsFullyMappedRange(source, 2 * sizeof(u32)))
        return false;
    // pre/direct/verify: the macro's own wait first (the parameter flush), then its words.
    std::optional<std::array<u32, 4>> host_words;
    if (config.pre) {
        std::array<u32, 2> guest{};
        memory_manager.FlushRegion(source, sizeof(guest), VideoCommon::CacheType::BufferCache);
        memory_manager.ReadBlockUnsafe(source, guest.data(), sizeof(guest));
        host_words = std::array<u32, 4>{guest[0], 1, guest[1], regs.global_base_instance_index};
    }
    if (config.verify)
        PollNativeArrayVerify();
    // In the macro's order: its parameters as the GPU has them now, BEGIN, the vertex first and
    // count (pending until the capture is read), END. One instance, at DrawEnd's base instance.
    const auto snapshot =
        rasterizer->CaptureNativeArrayDraw(source, 1, regs.global_base_instance_index);
    if (!snapshot)
        return false;
    CallMethod(system, MAXWELL3D_REG_INDEX(draw.begin), 0, true);
    const bool tracking = shadow_state.shadow_ram_control == Regs::ShadowRamControl::Track ||
                          shadow_state.shadow_ram_control == Regs::ShadowRamControl::TrackWithFilter;
    for (const u32 vertex_register : {MAXWELL3D_REG_INDEX(vertex_buffer.first),
                                      MAXWELL3D_REG_INDEX(vertex_buffer.count)}) {
        OverwriteNativeDrawRegister(vertex_register, false);
        if (tracking) OverwriteNativeDrawRegister(vertex_register, true);
    }
    // The draw manager's state is the macro's but for the vertex first and count, which every
    // reader takes from the registers (DrawEnd): no manager state is left pending.
    native_indirect_draws.push_back({snapshot, regs.index_buffer, 4, 0, NativeArrayDrawRegisterMask,
                                     tracking ? NativeArrayDrawRegisterMask : 0U, false, true});
    native_draw_pending_words += 4;
    native_draw_register_mask |= NativeArrayDrawRegisterMask;
    if (tracking) native_draw_shadow_mask |= NativeArrayDrawRegisterMask;
    const u32 end = MAXWELL3D_REG_INDEX(draw.end);
    ProcessDirtyRegisters(end, ProcessShadowRam(end, 0));
    draw.base_instance = regs.global_base_instance_index;
    draw.base_index = regs.global_base_vertex_index;
    draw_manager.indirect_state = {
        .is_byte_count = false,
        .is_indexed = false,
        .include_count = false,
        .count_start_address = 0,
        .indirect_start_address = source,
        .buffer_size = 2 * sizeof(u32),
        .max_draw_counts = 1,
        .stride = 4 * sizeof(u32),
        .host_command = snapshot,
        .host_words = host_words,
    };
    draw_manager.DrawArrayIndirect(*this, draw.topology);
    draw_manager.indirect_state.host_command.reset();
    draw_manager.indirect_state.host_words.reset();
    static u32 logs{};
    if (logs++ < 8) {
        LOG_INFO(HW_GPU, "Native array draw source={:#x} topology={}", source,
                 static_cast<u32>(topology));
    }
    if (config.verify) {
        // Compared later (PollNativeArrayVerify): no flush and no wait after the draw.
        static constexpr size_t MaxPending = 4096;
        if (native_array_verifies.size() >= MaxPending) {
            native_array_verifies.erase(native_array_verifies.begin());
        }
        native_array_verifies.push_back({snapshot, *host_words, source});
    }
    return true;
}

void Maxwell3D::PollNativeArrayVerify() {
    namespace Perf = VideoCommon::Nx2Perf;
    // In capture order; the first copy not done yet stops the poll (a later one is not either).
    size_t done = 0;
    for (; done < native_array_verifies.size(); ++done) {
        const auto& pending = native_array_verifies[done];
        // VkDrawIndirectCommand {count, 1, first, base instance}, then the mesh command
        // {count, 1, 1} and a zero pad word.
        std::array<u32, 8> command{};
        if (!rasterizer->TryReadNativeIndirectParameters(pending.snapshot, command))
            break;
        const auto& expected = pending.expected;
        const bool count_first = command[0] != expected[0] || command[2] != expected[2];
        const bool mesh = command[4] != expected[0];
        const bool ones = command[1] != 1 || command[5] != 1 || command[6] != 1;
        const bool other = command[3] != expected[3] || command[7] != 0;
        static u32 mismatches{};
        if ((count_first || mesh || ones || other) && mismatches++ < 32) {
            LOG_ERROR(HW_GPU,
                      "Native array draw mismatch at {:#x}: command [{:#x}] guest count {:#x} "
                      "first {:#x} base instance {}",
                      pending.source, fmt::join(command, ","), expected[0], expected[2],
                      expected[3]);
        }
    }
    native_array_verifies.erase(native_array_verifies.begin(),
                                native_array_verifies.begin() + static_cast<std::ptrdiff_t>(done));
}

void Maxwell3D::CallMacroMethod(Core::System& system, u32 method, std::span<const u32> parameters) {
    // Reset the current macro.
    executing_macro = 0;

    // Lookup the macro offset
    const u32 entry =
        ((method - MacroRegistersStart) >> 1) % static_cast<u32>(GetNativeMacroPositions().size());

    if (native_indirect_dimensions && parameters.size() == 3 &&
        IsNativeDimensionsSetter(GetNativeMacroEngine().native_code,
                                 GetNativeMacroPositions()[entry])) {
        native_indirect_dimensions.reset();
    }

    if (native_indirect_dimensions &&
        native_dimensions_access.MayAccess(GetNativeMacroEngine().native_code,
                                           GetNativeMacroPositions()[entry],
                                           GetNativeMacroEngine().native_code_generation) &&
        !MaterializeNativeIndirectDimensions()) return;

    // Legacy (HLE) macros write registers and draw state without noting them: draw prep sends
    // all of them with every packet the call makes, and once after it.
    const bool prep_legacy = prep_regs != nullptr && !GetNativeMacroEngine().native_turing;
    if (prep_legacy) [[unlikely]] {
        prep_regs->full = prep_regs->hold = true;
    }
    // Execute the current macro.
    {
        draw_manager.hold_first = true;
        SCOPE_EXIT {
            draw_manager.hold_first = false;
        };
        GetNativeMacroEngine().Execute(system, *this, GetNativeMacroPositions()[entry], parameters);
    }
    if (prep_legacy) [[unlikely]] {
        prep_regs->hold = false;
        prep_regs->full = true;
        prep_draw_touched = true;
    }
    draw_manager.DrawDeferred(*this);
}


Maxwell3D::MacroSkip Maxwell3D::MacroWriteSkipMode() const {
#ifdef ARCHITECTURE_x86_64
    if (TuringMacroJit::RtAnomaly::Configured()) {
        return MacroSkip::None;
    }
#endif
    if (executing_macro != 0) {
        return MacroSkip::None;
    }
    switch (shadow_state.shadow_ram_control) {
    case Regs::ShadowRamControl::Track:
    case Regs::ShadowRamControl::TrackWithFilter:
        return MacroSkip::Track;
    case Regs::ShadowRamControl::Replay:
        return MacroSkip::Replay;
    default:
        return MacroSkip::Plain;
    }
}

size_t Maxwell3D::NextChangingMacroWrite(std::span<const u32> writes, size_t index,
                                         MacroSkip mode) const {
    // What CallMethod does with a write to a state register (not in execution_mask; 0x157/0x158,
    // the MME DMA reads, which the macro engine acts on, are not): ProcessShadowRam, then
    // ProcessDirtyRegisters unless the register keeps its value. Without shadow RAM tracking or
    // replay the shadow RAM is left alone; tracking stores the value in it and drops the native
    // draw shadow bit (OverwriteNativeDrawRegister), replay substitutes the shadow value (and
    // materializes a native draw shadow register). Nothing changes when the register (and when
    // tracking, the shadow RAM) holds the value already and no native draw bit is involved.
    const auto& shadow = shadow_state.reg_array;
    const u32 draw_mask = mode == MacroSkip::Plain
                              ? native_draw_register_mask
                              : native_draw_register_mask | native_draw_shadow_mask;
    const auto skippable = [&](u32 method) {
        return method < Regs::NUM_REGS && !execution_mask[method] && method != 0x157 &&
               method != 0x158 &&
               (draw_mask == 0 || (draw_mask & NativeDrawRegisterBit(method)) == 0);
    };
    switch (mode) {
    case MacroSkip::None:
        return index;
    case MacroSkip::Plain:
        for (; index + 1 < writes.size(); index += 2) {
            const u32 method = writes[index];
            if (!skippable(method) || regs.reg_array[method] != writes[index + 1]) {
                break;
            }
        }
        break;
    case MacroSkip::Track:
        for (; index + 1 < writes.size(); index += 2) {
            const u32 method = writes[index];
            if (!skippable(method) || regs.reg_array[method] != writes[index + 1] ||
                shadow[method] != writes[index + 1]) {
                break;
            }
        }
        break;
    case MacroSkip::Replay:
        for (; index + 1 < writes.size(); index += 2) {
            const u32 method = writes[index];
            if (!skippable(method) || regs.reg_array[method] != shadow[method]) {
                break;
            }
            NoteReplayWrite(method);
        }
        break;
    }
    return index;
}

void Maxwell3D::VerifySkippedMacroWrites(Core::System& system, std::span<const u32> writes,
                                         size_t begin, size_t end) {
    static u64 checked{}, mismatches{};
    for (size_t i = begin; i + 1 < end; i += 2) {
        const u32 method = writes[i], value = writes[i + 1];
        const u32 reg_before = regs.reg_array[method];
        const u32 shadow_before = shadow_state.reg_array[method];
        const auto control_before = shadow_state.shadow_ram_control;
        const u32 masks_before = native_draw_register_mask | (native_draw_shadow_mask << 8);
        const auto dirty_before = dirty.flags;
        CallMethod(system, method, value, true);
        ++checked;
        if (regs.reg_array[method] != reg_before || shadow_state.reg_array[method] != shadow_before ||
            shadow_state.shadow_ram_control != control_before ||
            (native_draw_register_mask | (native_draw_shadow_mask << 8)) != masks_before ||
            dirty.flags != dirty_before) {
            if (mismatches++ < 32) {
                LOG_ERROR(HW_GPU,
                          "Skipped macro write {:#x} = {:#x} changes state (mode {}): register "
                          "{:#x} -> {:#x}, shadow {:#x} -> {:#x}",
                          method, value, static_cast<u32>(control_before), reg_before,
                          regs.reg_array[method], shadow_before, shadow_state.reg_array[method]);
            }
        }
    }
    if (static u64 next_report = 1u << 20; checked >= next_report) {
        next_report += 1u << 20;
        LOG_INFO(HW_GPU, "Skipped macro write checks: {} done, {} changed state", checked,
                 mismatches);
    }
}

Maxwell3D::MacroWrite Maxwell3D::VerifyMacroStateWrite(Core::System& system, u32 method,
                                                       u32 value, MacroSkip mode) {
    static u64 checked{}, mismatches{};
    if (method >= Regs::NUM_REGS) {
        return MacroWrite::CallMethod;
    }
    const u32 reg_before = regs.reg_array[method];
    const u32 shadow_before = shadow_state.reg_array[method];
    const auto dirty_before = dirty.flags;
    const MacroWrite result = MacroStateWrite(method, value, mode);
    if (result == MacroWrite::CallMethod) {
        return result;
    }
    const u32 reg_fast = regs.reg_array[method];
    const u32 shadow_fast = shadow_state.reg_array[method];
    const auto dirty_fast = dirty.flags;
    const u32 masks_fast = native_draw_register_mask | (native_draw_shadow_mask << 8);
    const auto control_fast = shadow_state.shadow_ram_control;
    const bool deferred_fast = draw_manager.HasDeferredDraw();
    regs.reg_array[method] = reg_before;
    NotePrepReg(method);
    shadow_state.reg_array[method] = shadow_before;
    dirty.flags = dirty_before;
    CallMethod(system, method, value, true);
    ++checked;
    if (regs.reg_array[method] != reg_fast || shadow_state.reg_array[method] != shadow_fast ||
        dirty.flags != dirty_fast || shadow_state.shadow_ram_control != control_fast ||
        (native_draw_register_mask | (native_draw_shadow_mask << 8)) != masks_fast ||
        draw_manager.HasDeferredDraw() != deferred_fast) {
        if (mismatches++ < 32) {
            LOG_ERROR(HW_GPU,
                      "Macro state write {:#x} = {:#x} (mode {}, {}): fast register {:#x} shadow "
                      "{:#x}, CallMethod register {:#x} shadow {:#x} (before {:#x} / {:#x})",
                      method, value, static_cast<u32>(mode),
                      result == MacroWrite::Skipped ? "skipped" : "stored", reg_fast, shadow_fast,
                      regs.reg_array[method], shadow_state.reg_array[method], reg_before,
                      shadow_before);
        }
    }
    if (static u64 next_report = 1u << 20; checked >= next_report) {
        next_report += 1u << 20;
        LOG_INFO(HW_GPU, "Macro state write checks: {} done, {} differed from CallMethod", checked,
                 mismatches);
    }
    return result;
}

void Maxwell3D::CallMethod(Core::System& system, u32 method, u32 method_argument, bool is_last_call) {
    // Most 3D writes are state registers (not in execution_mask, not the MME DMA reads, no
    // native draw register: macro_state_methods): written in one inlined call. Everything else,
    // including a macro collecting parameters, goes the way below.
    if (executing_macro == 0 && method < Regs::NUM_REGS && macro_state_methods[method]
#ifdef ARCHITECTURE_x86_64
        && !TuringMacroJit::RtAnomaly::Configured()
#endif
            ) [[likely]] {
        RecordWrite(method, method_argument, 1, is_last_call ? 1 : 2);
        return WriteStateRegister(method, method_argument);
    }
    if (native_indirect_dimensions && method == 0x157) {
        const u32 destination = GetRegisterValue(0x156);
        if (destination <= 0x22 && u64{destination} + method_argument > 0x20 &&
            !MaterializeNativeIndirectDimensions()) return;
    }
    // It is an error to write to a register other than the current macro's ARG register before
    // it has finished execution.
    if (executing_macro != 0 && method != executing_macro + 1) {
        DumpRecentWrites(method);
    }
    if (executing_macro != 0) {
        ASSERT(method == executing_macro + 1);
    }
    RecordWrite(method, method_argument, 1, is_last_call ? 1 : 2);

    // Methods after 0xE00 are special, they're actually triggers for some microcode that was
    // uploaded to the GPU during initialization.
    if (method >= MacroRegistersStart) {
        ProcessMacro(system, method, &method_argument, 1, is_last_call);
        return;
    }

    ASSERT(method < Regs::NUM_REGS && "Invalid Maxwell3D register, increase the size of the Regs structure");
    const u32 argument = ProcessShadowRam(method, method_argument);
#ifdef ARCHITECTURE_x86_64
    if (TuringMacroJit::RtAnomaly::Configured()) {
        TuringMacroJit::RtAnomaly::Check(method, argument);
    }
#endif
    // A state register written with the value it holds changes nothing: no dirty flags (they
    // would make the next draw re-check that state), no method processing. Title 1 makes ~6
    // million 3D register writes a second, ~60% of them same-value, most from macro replays.
    // Methods with side effects (execution_mask: draws, clears, constant buffer data and
    // binds, semaphores, ...) always run.
    if (!execution_mask[method]) {
        // ProcessMethodCall (and the draw manager behind it) acts only on executable methods.
        if (regs.reg_array[method] != argument ||
            (native_draw_register_mask & NativeDrawRegisterBit(method))) {
            ProcessDirtyRegisters(method, argument);
        }
        return;
    }
    ProcessDirtyRegisters(method, argument);
    ProcessMethodCall(method, argument, method_argument, is_last_call);
}

void Maxwell3D::DumpRecentWrites(u32 method) {
    static u32 dumps{};
    if (dumps++ >= 4) {
        return;
    }
    LOG_ERROR(HW_GPU, "Write to {:#x} while macro {:#x} collects parameters ({} so far); last writes:",
              method, executing_macro, macro_params.size());
    if (!record_write_history) {
        LOG_ERROR(HW_GPU, "  (register write history off: EDEN_NX2_3D_HISTORY=1 records it)");
        return;
    }
    for (size_t i = 0; i < recent_writes.size(); ++i) {
        const auto& w = recent_writes[(recent_write_index + i) % recent_writes.size()];
        if (w.amount != 0) {
            LOG_ERROR(HW_GPU, "  method {:#x} arg {:#x} amount {} pending {}", w.method, w.argument,
                      w.amount, w.pending);
        }
    }
}

void Maxwell3D::CallMultiMethod(Core::System& system, u32 method, const u32* base_start, u32 amount, u32 methods_pending) {
    RecordWrite(method, amount ? base_start[0] : 0, amount, methods_pending);
    // Methods after 0xE00 are special, they're actually triggers for some microcode that was
    // uploaded to the GPU during initialization.
    if (method >= MacroRegistersStart) {
        ProcessMacro(system, method, base_start, amount, amount == methods_pending);
        return;
    }
    // As in ProcessDirtyRegisters: the paths below write without it.
    if (draw_manager.HasDeferredDraw() && !DrawManager::IsInstanceLoopMethod(method)) [[unlikely]] {
        draw_manager.DrawDeferred(*this);
    }
    switch (method) {
    case MAXWELL3D_REG_INDEX(const_buffer.buffer):
    case MAXWELL3D_REG_INDEX(const_buffer.buffer) + 1:
    case MAXWELL3D_REG_INDEX(const_buffer.buffer) + 2:
    case MAXWELL3D_REG_INDEX(const_buffer.buffer) + 3:
    case MAXWELL3D_REG_INDEX(const_buffer.buffer) + 4:
    case MAXWELL3D_REG_INDEX(const_buffer.buffer) + 5:
    case MAXWELL3D_REG_INDEX(const_buffer.buffer) + 6:
    case MAXWELL3D_REG_INDEX(const_buffer.buffer) + 7:
    case MAXWELL3D_REG_INDEX(const_buffer.buffer) + 8:
    case MAXWELL3D_REG_INDEX(const_buffer.buffer) + 9:
    case MAXWELL3D_REG_INDEX(const_buffer.buffer) + 10:
    case MAXWELL3D_REG_INDEX(const_buffer.buffer) + 11:
    case MAXWELL3D_REG_INDEX(const_buffer.buffer) + 12:
    case MAXWELL3D_REG_INDEX(const_buffer.buffer) + 13:
    case MAXWELL3D_REG_INDEX(const_buffer.buffer) + 14:
    case MAXWELL3D_REG_INDEX(const_buffer.buffer) + 15:
        ProcessCBMultiData(base_start, amount);
        break;
    case MAXWELL3D_REG_INDEX(inline_data): {
        ASSERT(methods_pending == amount);
        upload_state.ProcessData(base_start, amount);
        return;
    }
    case MAXWELL3D_REG_INDEX(draw_inline_index):
    case MAXWELL3D_REG_INDEX(inline_index_2x16.even):
    case MAXWELL3D_REG_INDEX(inline_index_4x8.index0):
        if (shadow_state.shadow_ram_control != Regs::ShadowRamControl::Replay) {
            ProcessInlineIndexMultiData(method, base_start, amount);
            break;
        }
        [[fallthrough]];
    default:
        for (u32 i = 0; i < amount; i++) {
            CallMethod(system, method, base_start[i], methods_pending - i <= 1);
        }
        break;
    }
}

void Maxwell3D::ProcessMacroUpload(u32 data) {
    GetNativeMacroEngine().AddCode(regs.load_mme.instruction_ptr++, data);
    NotePrepReg(MAXWELL3D_REG_INDEX(load_mme.instruction_ptr));
}

void Maxwell3D::ProcessMacroBind(u32 data) {
    const auto positions = GetNativeMacroPositions();
    const u32 index = regs.load_mme.start_address_ptr++;
    if (index < positions.size()) {
        positions[index] = data;
    }
    NotePrepReg(MAXWELL3D_REG_INDEX(load_mme.start_address_ptr));
}

void Maxwell3D::ProcessFirmwareCall4() {
    LOG_DEBUG(HW_GPU, "(STUBBED) called");

    // Firmware call 4 is a blob that changes some registers depending on its parameters.
    // These registers don't affect emulation and so are stubbed by setting 0xd00 to 1.
    regs.shadow_scratch[0] = 1;
    NotePrepReg(MAXWELL3D_REG_INDEX(shadow_scratch));
}

void Maxwell3D::ProcessQueryGet() {
    VideoCommon::QueryPropertiesFlags flags{};
    if (regs.report_semaphore.query.short_query == 0) {
        flags |= VideoCommon::QueryPropertiesFlags::HasTimeout;
    }
    const GPUVAddr sequence_address{regs.report_semaphore.Address()};
    const VideoCommon::QueryType query_type =
        static_cast<VideoCommon::QueryType>(regs.report_semaphore.query.report.Value());
    const u32 payload = regs.report_semaphore.payload;
    const u32 subreport = regs.report_semaphore.query.sub_report;
    switch (regs.report_semaphore.query.operation) {
    case Regs::ReportSemaphore::Operation::Release:
        if (regs.report_semaphore.query.short_query != 0) {
            flags |= VideoCommon::QueryPropertiesFlags::IsAFence;
        }
        rasterizer->Query(sequence_address, query_type, flags, payload, subreport);
        break;
    case Regs::ReportSemaphore::Operation::ReportOnly:
        rasterizer->Query(sequence_address, query_type, flags, payload, subreport);
        break;
    default: {
        // Acquire (the GPU would wait for the CPU to write the payload), trap, unknown: ignored.
        const u32 operation = static_cast<u32>(regs.report_semaphore.query.operation.Value());
        VideoCommon::Nx2Diag::NoteKey(
            VideoCommon::Nx2Diag::Counter::QueryOpUnimpl, operation,
            [&] {
                return operation == 1   ? std::string{"acquire"}
                       : operation == 3 ? std::string{"trap"}
                                        : fmt::format("op{}", operation);
            },
            [&] {
                return fmt::format("3D report semaphore operation {} at {:#x} ignored", operation,
                                   sequence_address);
            });
        break;
    }
    }
}

VideoCore::QueryReadWait Maxwell3D::WaitQueryWritesFenced(GPUVAddr addr, u64 bytes) {
    if (prep != nullptr) [[unlikely]] {
        return prep->WaitQueryWritesFenced(memory_manager, addr, bytes);
    }
    VideoCore::QueryReadWait wait = rasterizer->WaitQueryWrites(memory_manager, addr, bytes);
    if (wait.unfenced) {
        // The newest report there is in no fence yet (the wait covered at most an older one):
        // make that fence (it is submitted) and wait for it, or the read takes the value before
        // it. Made here or by the split front with the back drained (as DmaPusher's syncs).
        rasterizer->SignalFence([] {});
        wait = rasterizer->WaitQueryWrites(memory_manager, addr, bytes);
        wait.unfenced = true;
    }
    return wait;
}

void Maxwell3D::WaitQueryWritesForRead(u32 macro_start, GPUVAddr source, u32 words) {
    const u64 read_bytes = u64{words} * sizeof(u32);
    const VideoCore::QueryReadWait wait = WaitQueryWritesFenced(source, read_bytes);
    if (!wait.reports) {
        return;
    }
    if (wait.log_id != 0) {
        LogNextRenderEnable(wait.log_id);
    }
    static std::atomic<u32> logs{};
    if (logs.load(std::memory_order_relaxed) >= 8 || logs.fetch_add(1) >= 8) {
        return;
    }
    const VideoCommon::PrepCallerScope caller{VideoCommon::PrepCaller::Mme};
    if (memory_manager.IsMemoryDirty(source, read_bytes, VideoCommon::CacheType::BufferCache)) {
        memory_manager.FlushRegion(source, read_bytes, VideoCommon::CacheType::BufferCache);
    }
    std::array<u32, 6> values{};
    for (u32 i = 0; i < (std::min)(words, u32{6}); ++i) {
        values[i] = memory_manager.Read<u32>(source + u64{i} * sizeof(u32));
    }
    LOG_INFO(HW_GPU,
             "MME DMA read over report values: start={:#x} source={:#x} count={} words={:08x} "
             "fence={} tick={} waited={} (wait log #{})",
             macro_start, source, words, fmt::join(values, ","), wait.fence_seq, wait.fence_tick,
             wait.waited, wait.log_id);
}

void Maxwell3D::WriteOcclusionTestRenderEnable(Core::System& system, GPUVAddr slot,
                                                bool draw_if_equal) {
    using Mode = Regs::RenderEnable::Mode;
    hle_render_condition = RenderCondition{draw_if_equal ? Mode::IfEqual : Mode::IfNotEqual, slot};
    CallMethod(system, MAXWELL3D_REG_INDEX(render_enable.mode), static_cast<u32>(Mode::True), true);
    hle_render_condition.reset();
    hle_condition_on_host_seen |= condition_on_host;
    if (!condition_on_host) {
        // What the macro writes: its compare's result (override is UseRenderEnable here), also
        // into the shadow RAM when tracking (the write above stored True there). Where the host
        // GPU decided, register and shadow RAM hold True, not the result the CPU never sees.
        const Mode result = execute_on ? Mode::True : Mode::False;
        regs.render_enable.mode = result;
        const auto control = shadow_state.shadow_ram_control;
        if (control == Regs::ShadowRamControl::Track ||
            control == Regs::ShadowRamControl::TrackWithFilter) {
            shadow_state.render_enable.mode = result;
        }
    }
}

void Maxwell3D::ProcessQueryCondition() {
    const RenderCondition condition = CurrentRenderCondition();
    if (occl_log_read_id.load(std::memory_order_relaxed) != 0) [[unlikely]] {
        if (const u32 id = occl_log_read_id.exchange(0, std::memory_order_relaxed); id != 0) {
            LOG_INFO(HW_GPU,
                     "Occlusion read wait #{}: next render enable mode={} override={} "
                     "address={:#x}",
                     id, static_cast<u32>(condition.mode),
                     static_cast<u32>(regs.render_enable_override), condition.address);
        }
    }
    if (prep != nullptr) [[unlikely]] {
        // Draw prep: the back evaluates the render enable at its place in the order (its
        // condition reads guest memory then), with the condition taken here (an occlusion test
        // HLE's compare too). The front always sends the draws; as where the host GPU decides,
        // render_enable.mode keeps what was written (the HLE's True), front and mirror alike.
        prep->RenderEnable(static_cast<u32>(condition.mode), condition.address);
        condition_on_host = true;
        execute_on = true;
        return;
    }
    condition_on_host = rasterizer->AccelerateConditionalRendering();
    if (condition_on_host) {
        VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::CondHost);
        execute_on = true;
        return;
    }
    const GPUVAddr condition_address{condition.address};
    switch (regs.render_enable_override) {
    case Regs::RenderEnable::Override::AlwaysRender:
        execute_on = true;
        break;
    case Regs::RenderEnable::Override::NeverRender:
        execute_on = false;
        break;
    case Regs::RenderEnable::Override::UseRenderEnable: {
        // EDEN_NX2_COND=query-true: draw regardless of query-based predicates (the query results
        // the CPU reads here may not be written yet on hosts without GPU-side predication).
        // query-true-ab: in A/B phase 1 only (Nx2Perf::AbOn per evaluation). Every predicate is
        // evaluated here: with draw prep on the back's mirror only (the front sends all draws).
        static const VideoCommon::Nx2Perf::AbMode query_true = [] {
            const char* value = std::getenv("EDEN_NX2_COND");
            const std::string_view text = value != nullptr ? value : "";
            return text == "query-true"      ? VideoCommon::Nx2Perf::AbMode::On
                   : text == "query-true-ab" ? VideoCommon::Nx2Perf::AbMode::Ab
                                             : VideoCommon::Nx2Perf::AbMode::Off;
        }();
        const auto mode = condition.mode;
        const bool query_mode = mode == Regs::RenderEnable::Mode::Conditional ||
                                mode == Regs::RenderEnable::Mode::IfEqual ||
                                mode == Regs::RenderEnable::Mode::IfNotEqual;
        if (query_mode) {
            Core::g_nx2_cond_evals.fetch_add(1, std::memory_order_relaxed);
            VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::CondEval);
        }
        if (query_mode && VideoCommon::Nx2Perf::AbOn(query_true)) {
            execute_on = true;
            break;
        }
        if (query_mode) {
            // The host GPU didn't take the compare: report values still to land reach guest
            // memory at their fences, so wait for them (as an MME DMA read does) and take bytes
            // the GPU wrote out of the caches, or this compares an older frame's values.
            namespace Perf = VideoCommon::Nx2Perf;
            constexpr u64 compare_bytes = sizeof(Regs::ReportSemaphore::Compare);
            using Clock = std::chrono::steady_clock;
            const auto wait_begin = Perf::enabled ? Clock::now() : Clock::time_point{};
            const VideoCore::QueryReadWait wait =
                WaitQueryWritesFenced(condition_address, compare_bytes);
            const VideoCommon::PrepCallerScope caller{VideoCommon::PrepCaller::Cond};
            if (memory_manager.IsMemoryDirty(condition_address, compare_bytes,
                                             VideoCommon::CacheType::BufferCache)) {
#ifdef NX2_COH_DIAG
                Perf::Add(Perf::Counter::CondReadDirty);
#endif
                memory_manager.FlushRegion(condition_address, compare_bytes,
                                           VideoCommon::CacheType::BufferCache);
            }
            if (Perf::enabled && wait.reports) {
                Perf::Add(Perf::Counter::CondCpuFallback);
                Perf::Add(Perf::Counter::CondCpuWaitUs,
                          static_cast<u64>(std::chrono::duration_cast<std::chrono::microseconds>(
                                               std::chrono::steady_clock::now() - wait_begin)
                                               .count()));
            }
        }
        using VideoCommon::CacheType;
        const auto caches = VideoCommon::BookDoor::decide && VideoCommon::GpuSplit::IsBackThread()
                                ? CacheType::All | CacheType::Condition : CacheType::All;
        switch (mode) {
        case Regs::RenderEnable::Mode::True: {
            execute_on = true;
            break;
        }
        case Regs::RenderEnable::Mode::False: {
            execute_on = false;
            break;
        }
        case Regs::RenderEnable::Mode::Conditional: {
            Regs::ReportSemaphore::Compare cmp;
            memory_manager.ReadBlock(condition_address, &cmp, sizeof(cmp), caches);
            execute_on = cmp.initial_sequence != 0U && cmp.initial_mode != 0U;
            break;
        }
        case Regs::RenderEnable::Mode::IfEqual: {
            Regs::ReportSemaphore::Compare cmp;
            memory_manager.ReadBlock(condition_address, &cmp, sizeof(cmp), caches);
            execute_on = cmp.initial_sequence == cmp.current_sequence &&
                         cmp.initial_mode == cmp.current_mode;
            break;
        }
        case Regs::RenderEnable::Mode::IfNotEqual: {
            Regs::ReportSemaphore::Compare cmp;
            memory_manager.ReadBlock(condition_address, &cmp, sizeof(cmp), caches);
            execute_on = cmp.initial_sequence != cmp.current_sequence ||
                         cmp.initial_mode != cmp.current_mode;
            break;
        }
        default: {
            const u32 raw_mode = static_cast<u32>(mode);
            VideoCommon::Nx2Diag::NoteKey(
                VideoCommon::Nx2Diag::Counter::CondModeUnknown, raw_mode,
                [&] { return fmt::format("mode{}", raw_mode); },
                [&] {
                    return fmt::format("render condition mode {} at {:#x}: drawn", raw_mode,
                                       condition_address);
                });
            execute_on = true;
            break;
        }
        }
        if (query_mode && !execute_on) {
            Core::g_nx2_cond_false.fetch_add(1, std::memory_order_relaxed);
        }
        break;
    }
    }
}

void Maxwell3D::ProcessCounterReset() {
    const auto query_type = [clear_report = regs.clear_report_value]() {
        switch (clear_report) {
        case Tegra::Engines::Maxwell3D::Regs::ClearReport::ZPassPixelCount:
            return VideoCommon::QueryType::ZPassPixelCount64;
        case Tegra::Engines::Maxwell3D::Regs::ClearReport::StreamingPrimitivesSucceeded:
            return VideoCommon::QueryType::StreamingPrimitivesSucceeded;
        case Tegra::Engines::Maxwell3D::Regs::ClearReport::PrimitivesGenerated:
            return VideoCommon::QueryType::PrimitivesGenerated;
        case Tegra::Engines::Maxwell3D::Regs::ClearReport::VtgPrimitivesOut:
            return VideoCommon::QueryType::VtgPrimitivesOut;
        default:
            LOG_DEBUG(HW_GPU, "Unimplemented counter reset={}", clear_report);
            return VideoCommon::QueryType::Payload;
        }
    }();
    rasterizer->ResetCounter(query_type);
}

void Maxwell3D::ProcessSyncPoint() {
    if (GetNativeMacroEngine().native_turing) {
        LOG_DEBUG(HW_GPU, "Native 3D syncpoint increment: id={}, raw={:#x}", regs.sync_info.sync_point.Value(), regs.reg_array[MAXWELL3D_REG_INDEX(sync_info)]);
    }
    const u32 sync_point = regs.sync_info.sync_point.Value();
    [[maybe_unused]] const u32 cache_flush = regs.sync_info.clean_l2.Value();
    rasterizer->SignalSyncPoint(sync_point);
}

void Maxwell3D::ProcessCBBind(size_t stage_index) {
    // Bind the buffer currently in CB_ADDRESS to the specified index in the desired shader
    // stage.
    const auto& bind_data = regs.bind_groups[stage_index];
    static std::array<std::array<bool, 32>, 5> seen{};
    if (!seen[stage_index][bind_data.shader_slot]) {
        seen[stage_index][bind_data.shader_slot] = true;
        LOG_INFO(HW_GPU, "Constant buffer bind: stage {} slot {} address {:#x} size {:#x}", stage_index,
                 bind_data.shader_slot.Value(), regs.const_buffer.Address(), regs.const_buffer.size);
    }
    if (bind_data.shader_slot >= Regs::MaxConstBuffers) {
        return; // slot field is 5 bits; the state array holds 18
    }
    auto& buffer = state.shader_stages[stage_index].const_buffers[bind_data.shader_slot];
    buffer.enabled = bind_data.valid.Value() != 0;
    buffer.address = regs.const_buffer.Address();
    buffer.size = regs.const_buffer.size;

    const bool is_enabled = bind_data.valid.Value() != 0;
    if (!is_enabled) {
        rasterizer->DisableGraphicsUniformBuffer(stage_index, bind_data.shader_slot);
        return;
    }
    const GPUVAddr gpu_addr = regs.const_buffer.Address();
    const u32 size = regs.const_buffer.size;
    rasterizer->BindGraphicsUniformBuffer(stage_index, bind_data.shader_slot, gpu_addr, size);
}

void Maxwell3D::ProcessCBMultiData(const u32* start_base, u32 amount) {
    // Write the input value to the current const buffer at the current position.
    const GPUVAddr buffer_address = regs.const_buffer.Address();
    ASSERT(buffer_address != 0);

    // Don't allow writing past the end of the buffer.
    const size_t copy_size = amount * sizeof(u32);
    const size_t room = regs.const_buffer.offset < regs.const_buffer.size
                            ? regs.const_buffer.size - regs.const_buffer.offset
                            : 0;
    const size_t write_size = std::min(copy_size, room / sizeof(u32) * sizeof(u32));
    if (write_size != 0) {
        const GPUVAddr address{buffer_address + regs.const_buffer.offset};
        if (prep != nullptr) [[unlikely]] {
            // An ordered store the back makes (the front writes no guest memory).
            prep->CbData(address, start_base, write_size);
        } else {
            VideoCommon::LandHeldIn(*rasterizer, memory_manager, address, write_size, VideoCommon::GateDiag::Key::HeldWaitTarget);
            memory_manager.WriteBlock(address, start_base, write_size);
        }
    }
    if (write_size != copy_size) [[unlikely]] {
        static std::atomic<bool> warned{};
        if (!warned.exchange(true, std::memory_order_relaxed)) {
            LOG_ERROR(HW_GPU,
                      "Dropping constant buffer words past the end: offset={:#x}, size={:#x}, "
                      "bytes={:#x}, written={:#x}",
                      regs.const_buffer.offset, regs.const_buffer.size, copy_size, write_size);
        }
    }

    // Increment the current buffer position.
    regs.const_buffer.offset += static_cast<u32>(copy_size);
    NotePrepReg(MAXWELL3D_REG_INDEX(const_buffer.offset));
}

void Maxwell3D::ProcessCBData(u32 value) {
    ProcessCBMultiData(&value, 1);
}

void Maxwell3D::ProcessInlineIndexMultiData(u32 method, const u32* start_base, u32 amount) {
    if (amount == 0) {
        return;
    }
    const u32 argument = ProcessShadowRam(method, start_base[amount - 1]);
    ProcessDirtyRegisters(method, argument);
    draw_manager.SetInlineIndexBuffer(*this, method, start_base, amount);
}

Texture::TICEntry Maxwell3D::GetTICEntry(u32 tic_index) const {
    const GPUVAddr tic_address_gpu{regs.tex_header.Address() +
                                   tic_index * sizeof(Texture::TICEntry)};
    Texture::TICEntry tic_entry;
    memory_manager.ReadBlockUnsafe(tic_address_gpu, &tic_entry, sizeof(Texture::TICEntry));
    return tic_entry;
}

Texture::TSCEntry Maxwell3D::GetTSCEntry(u32 tsc_index) const {
    const GPUVAddr tsc_address_gpu{regs.tex_sampler.Address() +
                                   tsc_index * sizeof(Texture::TSCEntry)};
    Texture::TSCEntry tsc_entry;
    memory_manager.ReadBlockUnsafe(tsc_address_gpu, &tsc_entry, sizeof(Texture::TSCEntry));
    return tsc_entry;
}

u32 Maxwell3D::GetRegisterValue(u32 method) const {
    ASSERT(method < Regs::NUM_REGS && "Invalid Maxwell3D register");
    if (native_draw_register_mask & NativeDrawRegisterBit(method)) {
        const_cast<Maxwell3D*>(this)->MaterializeNativeIndirectDraw(method);
    }
    return regs.reg_array[method];
}

void Maxwell3D::SetHLEReplacementAttributeType(u32 bank, u32 offset,
                                               HLEReplacementAttributeType name) {
    const u64 key = (static_cast<u64>(bank) << 32) | offset;
    replace_table.emplace(key, name);
}

} // namespace Tegra::Engines
