// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2018 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <algorithm>
#include <atomic>
#include <bitset>
#include <cstdlib>
#include <fstream>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include "common/assert.h"
#include "common/cityhash.h"
#include "common/logging.h"
#include "common/nx2_direct_hook.h"
#include "common/scope_exit.h"
#include "shader_recompiler/exception.h"
#include "core/core.h"
#include "video_core/draw_prep.h"
#include "video_core/nx2_bind_diag.h"
#include "video_core/nx2_direct.h"
#include "video_core/nx2_inline_stats.h"
#include "video_core/nx2_profile.h"
#include "video_core/nx2.h"
#include "video_core/engines/fermi_2d.h"
#include "video_core/dma_pusher.h"
#include "video_core/engines/kepler_compute.h"
#include "video_core/engines/maxwell_3d.h"
#include "video_core/memory_manager.h"
#include "video_core/native_query_trace.h"
#include "video_core/native_indirect_dimensions.h"
#ifdef ARCHITECTURE_x86_64
#include "video_core/macro_turing_jit.h"
#endif
#include "video_core/rasterizer_interface.h"
#include "video_core/textures/decoders.h"

namespace Tegra::Engines {

KeplerCompute::KeplerCompute(MemoryManager& memory_manager_)
    : memory_manager{memory_manager_}
    , upload_state{memory_manager, regs.upload}
{
    // EDEN_NX2_QMD_TRACE: log the QMD scheduler's loads, dependency counts and launches.
    if (std::getenv("EDEN_NX2_QMD_TRACE")) {
        native_qmd.trace = [this](std::string_view event, u64 address, s32 value) {
            LOG_INFO(HW_GPU, "QMD trace {} {:#x} {} (engine {} as {})", event, address, value,
                     fmt::ptr(this), memory_manager.GetID());
        };
    }
    native_qmd.skipped_release = [](u64 address, std::size_t slot, std::span<const u32, 4> words) {
        // Each format once (the game's QMD thread and the GPU thread both launch QMDs).
        static std::mutex mutex;
        static std::unordered_set<u32> logged;
        {
            std::scoped_lock lock{mutex};
            if (!logged.insert(words[1]).second) {
                return;
            }
        }
        LOG_WARNING(HW_GPU,
                    "Native QMD {:#x} skipped release slot {} with unsupported format, words={:08x}",
                    address, slot, fmt::join(words, ","));
    };
    execution_mask.reset();
    execution_mask[KEPLER_COMPUTE_REG_INDEX(exec_upload)] = true;
    execution_mask[KEPLER_COMPUTE_REG_INDEX(data_upload)] = true;
    execution_mask[KEPLER_COMPUTE_REG_INDEX(launch)] = true;
    // Everything ProcessNativeMethod acts on besides storing the value; the QMD and 0x5a
    // trace range too while native draw diagnostics trace it.
    native_plain_methods.set();
    for (const u32 method : {0x45U, 0x46U, 0x47U, 0x48U, 0xaeU, 0xafU, 0xb0U, 0x107U, 0x6c3U,
                             static_cast<u32>(KEPLER_COMPUTE_REG_INDEX(exec_upload)),
                             static_cast<u32>(KEPLER_COMPUTE_REG_INDEX(data_upload))}) {
        native_plain_methods[method] = false;
    }
    if (std::getenv("EDEN_NATIVE_DRAW_DIAGNOSTICS") != nullptr) {
        native_plain_methods[0x5a] = false;
        for (u32 method = 0xc6; method <= 0x108; ++method) {
            native_plain_methods[method] = false;
        }
    }
}

KeplerCompute::~KeplerCompute() = default;

void KeplerCompute::BindRasterizer(VideoCore::RasterizerInterface* rasterizer_) {
    rasterizer = rasterizer_;
    upload_state.BindRasterizer(rasterizer);
}

bool KeplerCompute::TryNativeGpuMacroParameters(u32 method, GPUVAddr source, u32 count) {
    if (!native_mode || !native_macro ||
        !native_data_ram || !native_indirect_dimensions || count != 3 ||
        method < 0xe00 || (method & 1) || native_executing_macro ||
        !native_parameters.empty() || native_macro_positions.empty()) return false;
    const u32 entry = ((method - 0xe00) / 2) % native_macro_positions.size();
    if (!IsNativeDimensionsSetter(native_macro->native_code, native_macro_positions[entry]))
        return false;
    auto snapshot = rasterizer->CaptureNativeIndirectDimensions(source);
    if (!snapshot) return false;
    *native_indirect_dimensions = std::move(snapshot);
    std::fill_n(native_data_ram->begin() + 0x20, 3, 0);
    current_dirty = false;
    native_executing_macro_logged = method;
    static u32 logged{};
    if (logged++ < 8) LOG_INFO(HW_GPU, "Native indirect dimensions captured at {:#x}", source);
    return true;
}

bool KeplerCompute::MaterializeNativeIndirectDimensions() {
    if (!native_indirect_dimensions || !*native_indirect_dimensions) return true;
    std::array<u32, 3> dimensions;
    if (!rasterizer->ReadNativeIndirectDimensions(*native_indirect_dimensions, dimensions)) {
        native_macro->native_execution_failed = true;
        return false;
    }
    std::copy(dimensions.begin(), dimensions.end(), native_data_ram->begin() + 0x20);
    native_indirect_dimensions->reset();
    static u32 logged{};
    if (logged++ < 8) LOG_INFO(HW_GPU, "Native indirect dimensions materialized by compute");
    return true;
}

namespace {
bool IndirectDimsTraceEnabled() {
    static const bool enabled = [] {
        const char* value = std::getenv("EDEN_NX2_INDIRECT_DIMS_TRACE");
        return value != nullptr && value[0] == '1';
    }();
    return enabled;
}
} // Anonymous namespace

void KeplerCompute::TraceIndirectDimsMaterialize(const char* why, std::optional<u32> start) {
    if (!IndirectDimsTraceEnabled() || !native_macro || !native_indirect_dimensions || !*native_indirect_dimensions) {
        return;
    }
    const std::span<const u32> code{native_macro->native_code};
    const u64 hash = Common::CityHash64(reinterpret_cast<const char*>(code.data()),
                                        code.size_bytes());
    static std::mutex mutex;
    static std::set<std::tuple<std::string, u32, u64>> seen;
    {
        std::scoped_lock lock{mutex};
        if (!seen.emplace(why, start.value_or(~0U), hash).second) {
            return;
        }
    }
    if (!start) {
        LOG_INFO(HW_GPU, "nx2 indirect dims materialized: {} (no macro), program {:#018x}", why,
                 hash);
        return;
    }
    NativeDimensionsAccess access;
    const bool flagged = NativeMacroMayAccessDimensions(code, *start, &access);
    static constexpr std::array kinds{"pc past the code", "data RAM access at an unknown address",
                                      "data RAM access to the dimensions"};
    std::string where = "-";
    if (flagged) {
        const u32 pc = access.pc;
        where = fmt::format("pc {:#x} lane {} ({}", pc, access.lane,
                            kinds[static_cast<size_t>(access.kind)]);
        if (access.kind == NativeDimensionsAccess::Kind::Dimensions) {
            where += fmt::format(" {:#x}", access.address);
        }
        where += ")";
        if (std::size_t{pc} * 3 + 2 < code.size()) {
            where += fmt::format(" words {:08x} {:08x} {:08x}", code[pc * 3], code[pc * 3 + 1],
                                 code[pc * 3 + 2]);
        }
    }
    LOG_INFO(HW_GPU,
             "nx2 indirect dims materialized: {} macro start={:#x} method={:#x} program "
             "{:#018x} known_program={} known_consumer_start={} may_access={} at {} "
             "parameters={}",
             why, *start, native_executing_macro_logged.value_or(0), hash,
             hash == 0xa8ea7b84464e80b4ULL, IsNativeDimensionsConsumer(*start), flagged, where,
             native_parameters.size());
}

bool KeplerCompute::ForwardsNativeDimensions(u32 start, std::string& why) {
    // Refusal reasons are only formatted for EDEN_NX2_INDIRECT_DIMS_TRACE.
    const bool explain = IndirectDimsTraceEnabled();
    if (!native_dims_probe) {
        native_dims_probe = std::make_unique<TuringMacroInterpreter>();
    }
    // A dry run on copies: no method is called, no data RAM word or parameter is consumed.
    TuringMacroInterpreter& probe = *native_dims_probe;
    probe.dram = *native_macro->native_interpreter.active_dram;
    probe.active_dram = &probe.dram;
    std::vector<u32> parameters = native_parameters;
    const char* refusal = nullptr;
    const auto refuse = [&](const char* reason) {
        if (refusal == nullptr) refusal = reason;
        probe.abort_run = true; // no need to run on
    };
    u32 emits = 0;
    bool upload_begun = false;
    std::array<u32, 3> dimension_emit{~0U, ~0U, ~0U};
    std::array<u32, 3> dimension_method{};
    const auto result = probe.Execute<true>(
        native_macro->native_code, start, parameters,
        [&](u32 address) -> u32 {
            // The live run reads the same register values only while no emit has changed them.
            if (emits != 0) {
                refuse("a register read after an emit");
                return 0;
            }
            if (address >= native_registers.size()) {
                return 0;
            }
            if ((address >= 0xd4 && address <= 0xd6 && native_inline_dimensions &&
                 ((native_inline_dimension_mask >> (address - 0xd4)) & 1) != 0) ||
                (address == 0x6d && native_upload_register_dimensions)) {
                refuse("a read of registers holding pending dimensions");
                return 0;
            }
            return native_registers[address];
        },
        [&](u32 method, u32, u32, u32, int dimension) {
            if (method >= 0xe00) {
                return false; // as the live run
            }
            if (method == 0x6c) {
                upload_begun = true;
            }
            if (dimension >= 0) {
                if (dimension_emit[dimension] != ~0U) {
                    refuse("a dimension emitted twice");
                }
                if (method == 0x6d && !upload_begun) {
                    refuse("a dimension uploaded without its upload begun in the macro");
                }
                dimension_emit[dimension] = emits;
                dimension_method[dimension] = method;
            }
            ++emits;
            return true;
        });
    if (refusal != nullptr) {
        why = refusal;
        return false;
    }
    if (!result.success) {
        if (explain) {
            why = result.error == TuringMacroInterpreter::DimsUsedError
                      ? fmt::format("dimensions used (pc {:#x})", result.pc)
                      : fmt::format("dry run failed (pc {:#x}: {})", result.pc, result.error);
        }
        return false;
    }
    if (std::ranges::any_of(dimension_emit, [](u32 index) { return index == ~0U; })) {
        why = "not all three dimensions emitted";
        return false;
    }
    // Three consecutive emits, in order, no other method between them: the live run publishes
    // the whole snapshot at the first (inline registers) or copies all three words at the last
    // (upload), so nothing may launch, read or write in between. A plain write to one of the
    // registers afterwards takes only its word out again (CallMethod).
    const bool consecutive = dimension_emit[1] == dimension_emit[0] + 1 &&
                             dimension_emit[2] == dimension_emit[0] + 2;
    const bool inline_registers = consecutive && dimension_method[0] == 0xd4 &&
                                  dimension_method[1] == 0xd5 && dimension_method[2] == 0xd6;
    const bool upload = consecutive && dimension_method[0] == 0x6d &&
                        dimension_method[1] == 0x6d && dimension_method[2] == 0x6d;
    if (!consecutive) {
        why = "dimensions not emitted consecutively, in order";
        return false;
    }
    if (!inline_registers && !upload) {
        if (explain) {
            why = fmt::format("dimensions emitted to {:#x}/{:#x}/{:#x}", dimension_method[0],
                              dimension_method[1], dimension_method[2]);
        }
        return false;
    }
    return true;
}

bool KeplerCompute::MaterializeNativeInlineDimensions() {
    if (!native_inline_dimensions) return true;
    std::array<u32, 3> dimensions;
    if (!rasterizer->ReadNativeIndirectDimensions(native_inline_dimensions, dimensions)) {
        native_macro->native_execution_failed = true;
        return false;
    }
    // Only the words the snapshot still stands for: the others were written since.
    for (u32 i = 0; i < 3; ++i) {
        if (((native_inline_dimension_mask >> i) & 1) != 0) {
            native_registers[0xd4 + i] = dimensions[i];
            regs.reg_array[0xd4 + i] = dimensions[i];
            NotePrepReg(0xd4 + i);
        }
    }
    native_inline_dimensions.reset();
    native_inline_dimension_mask = 0;
    static u32 logged{};
    if (logged++ < 8) LOG_INFO(HW_GPU, "Native indirect inline registers materialized");
    return true;
}

u32 KeplerCompute::ReadNativeRegister(u32 address) {
    if (address >= native_registers.size()) return 0;
    if (address >= 0xd4 && address <= 0xd6 &&
        ((native_inline_dimension_mask >> (address - 0xd4)) & 1) != 0 &&
        !MaterializeNativeInlineDimensions())
        throw Shader::RuntimeError("Native indirect register read failed");
    if (address == 0x6d && native_upload_register_dimensions) {
        std::array<u32, 3> dimensions;
        if (!rasterizer->ReadNativeIndirectDimensions(native_upload_register_dimensions,
                                                     dimensions)) {
            native_macro->native_execution_failed = true;
            throw Shader::RuntimeError("Native indirect upload register read failed");
        }
        native_registers[address] = dimensions[native_upload_register_dimension];
        regs.reg_array[address] = native_registers[address];
        NotePrepReg(address);
        native_upload_register_dimensions.reset();
    }
    return native_registers[address];
}

void KeplerCompute::FlushUploadWords() {
    VideoCommon::Nx2Inline::SourceScope inline_source{VideoCommon::Nx2Inline::Source::I2mCompute};
    upload_state.FlushPartial();
}

bool KeplerCompute::CopyNativeDimensions(
    const std::shared_ptr<VideoCore::NativeIndirectBuffer>& snapshot, GPUVAddr destination) {
    // The GPU copy goes over the words the macro uploaded there: write those first.
    FlushUploadWords();
    static u32 logged{};
    if (logged++ < 32)
        LOG_INFO(HW_GPU, "Native indirect dimensions copy destination={:#x}", destination);
    // The GPU copy writes one device range: over a page boundary to a non-adjacent page, the
    // words are written inline.
    if (memory_manager.IsContinuousRange(destination, 12) &&
        rasterizer->CopyNativeIndirectDimensions(snapshot, destination)) return true;
    std::array<u32, 3> dimensions;
    if (!rasterizer->ReadNativeIndirectDimensions(snapshot, dimensions)) return false;
    if (!memory_manager.IsFullyMappedRange(destination, sizeof(dimensions))) return false;
    VideoCommon::Nx2Inline::SourceScope inline_source{VideoCommon::Nx2Inline::Source::DimsFallback};
    rasterizer->AccelerateInlineToMemory(
        destination, sizeof(dimensions),
        {reinterpret_cast<const u8*>(dimensions.data()), sizeof(dimensions)});
    return true;
}

bool KeplerCompute::HasKnownNativeDimensionConsumers() {
    if (native_dimension_code_engine != native_macro ||
        native_dimension_code_generation != native_macro->native_code_generation) {
        native_dimension_code_engine = native_macro;
        native_dimension_code_generation = native_macro->native_code_generation;
        // The known hash is of the first 0x3000 words (the RAM size it was taken with); code
        // uploaded past them (OoT's 3D entries at 0x1010+) is not part of the compute program.
        native_dimension_code_known = Common::CityHash64(
            reinterpret_cast<const char*>(native_macro->native_code.data()),
            Tegra::MacroEngine::NativeCodeLegacyWords * sizeof(u32)) == 0xa8ea7b84464e80b4ULL;
    }
    return native_dimension_code_known;
}

u32 KeplerCompute::TraceNativeMacroReadback(u32 method) {
    if (!native_macro || native_macro_positions.empty()) {
        return ~0U;
    }
    const u32 active = native_executing_macro.value_or(method);
    const u32 entry = ((active - 0xe00) / 2) % native_macro_positions.size();
    const u32 start = native_macro_positions[entry];
    if (!native_readback_dumped) {
        native_readback_dumped = true;
        LOG_INFO(HW_GPU, "Compute command readback: start={:#x} prefix parameters={:08x}",
                 start, fmt::join(native_parameters, ","));
        if (const char* prefix = std::getenv("EDEN_NX2_COMMAND_READBACK_DUMP")) {
            const auto name = fmt::format("{}-compute-{:x}", prefix,
                                          reinterpret_cast<std::uintptr_t>(this));
            std::ofstream code{name + ".code", std::ios::binary};
            code.write(reinterpret_cast<const char*>(native_macro->native_code.data()),
                       sizeof(native_macro->native_code));
            std::ofstream positions{name + ".positions", std::ios::binary};
            positions.write(reinterpret_cast<const char*>(native_macro_positions.data()),
                            native_macro_positions.size_bytes());
        }
    }
    return start;
}

void KeplerCompute::ConsumeSinkImpl(Core::System& system) {
    for (auto [method, value] : method_sink) {
        if (method < Regs::NUM_REGS) {
            regs.reg_array[method] = value;
            NotePrepReg(method);
        }
    }
    method_sink.clear();
}

namespace {
/// A read-modify-write release into direct guest memory (direct storage buffers): computed now, on
/// the recording thread, whose read waits for the GPU writes recorded before it, and released on
/// the GPU timeline like a payload. A CPU read-modify-write at fence time could read the word
/// before a queued GPU write and be overwritten by it. False: not direct, the caller goes on.
/// Draw prep: `payload` and `reduction` (SET_REPORT_SEMAPHORE's op) describe `op` to the back,
/// which makes the whole release (true).
template <typename Op>
bool DirectReduction(Tegra::MemoryManager& memory_manager,
                     VideoCore::RasterizerInterface* rasterizer, GPUVAddr address, Op&& op,
                     u32 payload, u32 reduction) {
    if (auto* const prep = rasterizer->AsPrep()) [[unlikely]] {
        // The back reads the old value at its place in the order (the front's read could miss
        // GPU writes still queued), and makes the release, direct or at its fence.
        prep->Reduction(address, payload, reduction);
        return true;
    }
    const auto device = memory_manager.GpuToCpuAddress(address);
    if (!device || !VideoCommon::Nx2Direct::Pages::AnyIn(*device, sizeof(u32)) ||
        VideoCommon::Nx2Direct::Pages::DemotedIn(*device, sizeof(u32))) [[likely]] {
        return false;
    }
    rasterizer->Query(address, VideoCommon::QueryType::Payload,
                      VideoCommon::QueryPropertiesFlags::IsAFence,
                      op(memory_manager.Read<u32>(address)), 0);
    return true;
}
} // Anonymous namespace

// SET_REPORT_SEMAPHORE_A-D (0x6c0-0x6c3): address high/low, payload, then operation in bits 1:0
// (release / acquire / report only / trap), reduction enable bit 3 with the op in bits 11:9, and
// a one-word (no timestamp) structure in bit 28. NVN2 releases queue syncs from compute this way.
void KeplerCompute::ProcessNativeReportSemaphore(u32 argument) {
    const GPUVAddr address = (GPUVAddr{native_registers[0x6c0] & 0x1ffffff} << 32) |
                             native_registers[0x6c1];
    const u32 payload = native_registers[0x6c2];
    const u32 operation = argument & 3;
    const bool one_word = (argument >> 28) & 1;
    static u32 logged{};
    if (logged++ < 32) {
        LOG_INFO(HW_GPU, "Native compute report semaphore {:#x} = {:#x}, control {:#x}", address,
                 payload, argument);
    }
    if (operation != 0 && operation != 2) {
        VideoCommon::Nx2Diag::NoteKey(
            VideoCommon::Nx2Diag::Counter::SemOpUnsupported, operation,
            [&] { return fmt::format("op{}", operation); },
            [&] {
                return fmt::format("native compute report semaphore operation {} at {:#x} "
                                   "ignored", operation, address);
            });
        return;
    }
    if ((argument >> 3) & 1) {
        const u32 reduction = (argument >> 9) & 7;
        const auto reduce = [payload, reduction](u32 old_value) {
            return VideoCommon::Reduce(reduction, old_value, payload);
        };
        if (DirectReduction(memory_manager, rasterizer, address, reduce, payload, reduction)) {
            return;
        }
        if (prep != nullptr) {
            prep->SetFenceFootprint(address, sizeof(u32));
        }
        rasterizer->SignalFence([this, address, reduce] {
            Common::Nx2Direct::DeviceWriteScope guard{
                memory_manager.GpuToCpuAddress(address).value_or(0), sizeof(u32)};
            if (!guard) [[unlikely]] {
                return;
            }
            memory_manager.Write<u32>(address, reduce(memory_manager.Read<u32>(address)));
        });
        return;
    }
    rasterizer->Query(address, VideoCommon::QueryType::Payload,
                      one_word ? VideoCommon::QueryPropertiesFlags::IsAFence
                               : VideoCommon::QueryPropertiesFlags::HasTimeout,
                      payload, 0);
}

bool KeplerCompute::ProcessNativeMethod(Core::System& system, u32 method, u32 argument, bool is_last_call) {
    if (native_context) {
        if (method == 0x45 || method == 0x47) native_compute_uploaded = true;
        native_macro = native_compute_uploaded ? &native_context->compute_engine : &native_context->engine;
        native_macro_positions = native_compute_uploaded ? std::span<u32>{native_context->compute_positions} : std::span<u32>{native_context->positions};
    }
    if (method >= native_registers.size()) {
        LOG_ERROR(HW_GPU, "Native compute method out of range: {:#x}", method);
        return true;
    }
    if (method >= 0xe00) {
        if (!native_executing_macro) {
            if (method & 1) { LOG_ERROR(HW_GPU, "Native compute macro starts on argument method"); return true; }
            native_executing_macro = method;
        }
        native_parameters.push_back(argument);
        if (!is_last_call) return true;
        const u32 entry = ((*native_executing_macro - 0xe00) / 2) % native_macro_positions.size();
        native_executing_macro_logged = native_executing_macro;
        native_executing_macro.reset();
        // The macro's inline upload words (one per emitted 0x6d) become one write per run of
        // them: CallMethod flushes before any other method, CopyNativeDimensions before its
        // copy, and this at the end, before the pushbuffer (other engines, DMA) goes on.
        upload_state.SetDeferPartial(true);
        SCOPE_EXIT {
            FlushUploadWords();
            upload_state.SetDeferPartial(false);
        };
        static const u32 watch = [] {
            const char* value = std::getenv("EDEN_NX2_SEM_WATCH");
            return value ? static_cast<u32>(std::strtoull(value, nullptr, 16)) : 0U;
        }();
        const bool watched = watch != 0 && std::ranges::any_of(native_parameters,
            [](u32 parameter) { return (parameter & ~0xfU) == watch; });
        if (watched) {
            LOG_INFO(HW_GPU, "Semaphore watch: compute macro start={:#x} parameters={:08x}",
                     native_macro_positions[entry], fmt::join(native_parameters, ","));
        }
        // EDEN_NX2_MME_DUMP: write the compute macro code once per engine, and log each macro
        // call with its entry and parameters (diagnostics).
        if (static const bool mme_dump = std::getenv("EDEN_NX2_MME_DUMP") != nullptr; mme_dump) {
            if (!native_mme_dumped && native_macro_positions[entry] == 0xda) {
                native_mme_dumped = true;
                std::ofstream dump(fmt::format("native-compute-mme-{}.bin", fmt::ptr(this)),
                                   std::ios::binary);
                dump.write(reinterpret_cast<const char*>(native_macro->native_code.data()),
                           sizeof(native_macro->native_code));
            }
            LOG_INFO(HW_GPU, "MME call engine {} method {:#x} start={:#x} parameters={:08x}",
                     fmt::ptr(this), *native_executing_macro_logged, native_macro_positions[entry],
                     fmt::join(native_parameters, ","));
        }
        if (native_data_ram) native_macro->native_interpreter.active_dram = native_data_ram;
        const u32 dram0_before = (*native_macro->native_interpreter.active_dram)[0x27];
        const u32 start = native_macro_positions[entry];
        if (native_indirect_dimensions && *native_indirect_dimensions &&
            native_parameters.size() == 3 &&
            IsNativeDimensionsSetter(native_macro->native_code, start)) {
            native_indirect_dimensions->reset();
        }
        const bool has_dimensions = native_indirect_dimensions && *native_indirect_dimensions;
        const bool patch_dimensions = has_dimensions && IsNativeDimensionsConsumer(start) &&
                                      HasKnownNativeDimensionConsumers();
        const bool may_access =
            has_dimensions && !patch_dimensions &&
            native_dimensions_access.MayAccess(native_macro->native_code, start,
                                              native_macro->native_code_generation);
        // A macro that only forwards the dimensions unchanged runs on the GPU snapshot (the dry
        // run in ForwardsNativeDimensions is the proof the known program's PC table gives).
        std::string forward_refusal;
        const bool forward_dimensions =
            may_access && ForwardsNativeDimensions(start, forward_refusal);
        const bool materialize = may_access && !forward_dimensions;
        if (forward_dimensions) {
            VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::DimsForwarded);
        }
        if (materialize) {
            VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::DimsMaterialized);
            TraceIndirectDimsMaterialize(forward_refusal.empty() ? "macro" : forward_refusal.c_str(),
                                         start);
        }
        if (materialize && !MaterializeNativeIndirectDimensions()) {
            native_parameters.clear();
            return true;
        }
        const auto emit = [&](u32 address, u32 value) {
            static u32 diagnostic_writes{};
            static const bool log_emits = std::getenv("EDEN_NX2_SEM_WATCH_EMITS") != nullptr;
            if (watched && log_emits) LOG_INFO(HW_GPU, "Semaphore watch: compute macro emit {:#x} = {:#x}", address, value);
            if (diagnostic_writes++ < 4096) LOG_DEBUG(HW_GPU, "Native compute MME emit method={:#x}, value={:#x}", address, value);
            if (address >= 0xe00) return false;
            if (!patch_dimensions && address == 0xd4 && native_inline_dimensions &&
                (start == 0x42 || start == 0x16f) && HasKnownNativeDimensionConsumers()) {
                native_inline_dimensions.reset();
                native_inline_dimension_mask = 0;
            }
            VideoCommon::Nx2Profile::Scope method_scope{VideoCommon::Nx2Profile::Zone::Method};
            CallMethod(system, address, value, true);
            return true;
        };
        if (patch_dimensions || forward_dimensions) {
            static u32 logged{};
            if (logged++ < 16) {
                LOG_INFO(HW_GPU, "Native indirect dimensions consumer {:#x}{}: {} parameters, first={:08x}",
                         start, forward_dimensions ? " (forwarding proven)" : "",
                         native_parameters.size(),
                         fmt::join(std::span{native_parameters}.first(
                             std::min<std::size_t>(native_parameters.size(), 8)), ","));
            }
            const auto snapshot = *native_indirect_dimensions;
            u32 upload_offset{};
            std::optional<GPUVAddr> dimensions_destination;
            std::optional<std::array<u32, 3>> resolved_dimensions;
            const auto patch_emit = [&](u32 address, u32 value,
                                        std::optional<u32> dimension) -> bool {
                    if (dimension && address >= 0xd4 && address <= 0xd6) {
                        if (address != 0xd4 + *dimension) return false;
                        // All three words stand for the new snapshot (as before per-word state);
                        // the proven or known consumers emit all three.
                        native_inline_dimensions = snapshot;
                        native_inline_dimension_mask = 0b111;
                    } else if (dimension && address == 0x6d) {
                        if (*dimension == 0) {
                            dimensions_destination = regs.upload.dest.Address() + upload_offset;
                            if (regs.upload.line_count != 1 || !regs.exec_upload.linear ||
                                u64{upload_offset} + 12 > upload_state.GetUploadSize() ||
                                !memory_manager.IsContinuousRange(*dimensions_destination, 12)) {
                                resolved_dimensions.emplace();
                                if (!rasterizer->ReadNativeIndirectDimensions(snapshot,
                                                                             *resolved_dimensions))
                                    return false;
                            }
                        } else if (!dimensions_destination ||
                                   regs.upload.dest.Address() + upload_offset !=
                                       *dimensions_destination + *dimension * sizeof(u32)) {
                            return false;
                        }
                    } else if (dimension) {
                        return false;
                    }
                    if (dimension && resolved_dimensions) value = (*resolved_dimensions)[*dimension];
                    patching_native_dimensions = dimension.has_value();
                    SCOPE_EXIT { patching_native_dimensions = false; };
                    if (!emit(address, value)) return false;
                    if (address == 0x6c) upload_offset = 0;
                    if (address == 0x6d) {
                        upload_offset += sizeof(u32);
                        if (dimension && !resolved_dimensions) {
                            native_upload_register_dimensions = snapshot;
                            native_upload_register_dimension = *dimension;
                            if (*dimension == 2 &&
                                !CopyNativeDimensions(snapshot, *dimensions_destination)) return false;
                        }
                    }
                    return true;
            };
            const auto read = [&](u32 address) { return ReadNativeRegister(address); };
            const auto result =
                forward_dimensions
                    ? native_macro->native_interpreter.Execute<true>(
                          native_macro->native_code, start, native_parameters, read,
                          [&](u32 address, u32 value, u32, u32, int dimension) {
                              return patch_emit(address, value,
                                                dimension >= 0
                                                    ? std::optional<u32>{static_cast<u32>(dimension)}
                                                    : std::nullopt);
                          })
                    : native_macro->native_interpreter.Execute(
                          native_macro->native_code, start, native_parameters, read,
                          [&](u32 address, u32 value, u32 pc, u32 lane) {
                              return patch_emit(address, value, NativeDimensionOutput(start, pc, lane));
                          });
            if (!result.success) {
                native_macro->native_execution_failed = true;
                LOG_ERROR(HW_GPU, "Native indirect dimensions failed: start={:#x}, pc={:#x}, {}",
                          start, result.pc, result.error);
            }
            native_parameters.clear();
            return true;
        }
#ifdef ARCHITECTURE_x86_64
        // Compiled macro code, as for 3D macros (macro_turing_jit.h).
        if (!watched) {
            if (!native_macro->native_jit) {
                native_macro->native_jit = std::make_shared<TuringMacroJit>();
            }
            native_macro->native_jit->Prepare(native_macro->native_code,
                                              native_macro->native_code_generation);
            const auto result = native_macro->native_jit->Execute(
                start, native_parameters,
                std::span<u32>{*native_macro->native_interpreter.active_dram},
                [&](u32 address) { return ReadNativeRegister(address); },
                emit);
            if (!result.success) {
                native_macro->native_execution_failed = true;
                LOG_ERROR(HW_GPU, "Native MME (JIT) failed: compute start={:#x}, consumed={}/{}, error={}",
                          start, result.consumed, native_parameters.size(), result.error);
            }
            native_parameters.clear();
            return true;
        }
#elif defined(ARCHITECTURE_arm64)
        // Compiled macro code, as for 3D macros (macro_turing_jit_arm64.h). Interpreted below
        // when the code did not compile.
        if (!watched) {
            const auto read = [&](u32 address) { return ReadNativeRegister(address); };
            if (native_macro->ExecuteComputeJit(start, native_parameters, read, emit)) {
                native_parameters.clear();
                return true;
            }
        }
#endif
        // Repeated calls replay their writes, as for 3D macros (macro_memo.h).
        auto& memo = native_macro->native_memo;
        if (!watched) {
            memo.Synchronize(native_macro->native_code_generation);
            if (std::remove_reference_t<decltype(memo)>::Effects effects;
                memo.Find(start, native_parameters, *native_macro->native_interpreter.active_dram,
                          effects)) {
                auto& data_ram = *native_macro->native_interpreter.active_dram;
                for (size_t i = 0; i < effects.data_ram_writes.size(); i += 2) {
                    data_ram[effects.data_ram_writes[i]] = effects.data_ram_writes[i + 1];
                }
                for (size_t i = 0; i < effects.writes.size(); i += 2) {
                    emit(effects.writes[i], effects.writes[i + 1]);
                }
                native_parameters.clear();
                return true;
            }
            native_macro->native_writes.clear();
        }
        // The interpreter consumes native_parameters as its FIFO: keep the call's own parameters.
        native_memo_parameters.assign(native_parameters.begin(), native_parameters.end());
        const u64 code_generation = native_macro->native_code_generation;
        const auto result = native_macro->native_interpreter.Execute(native_macro->native_code,
            start, native_parameters,
            [&](u32 address) { return ReadNativeRegister(address); },
            [&](u32 address, u32 value) {
                native_macro->native_writes.emplace_back(address, value);
                return emit(address, value);
            });
        const auto& interpreter = native_macro->native_interpreter;
        if (!watched && result.success && !interpreter.read_registers &&
            !interpreter.reread_data_ram && code_generation == native_macro->native_code_generation) {
            memo.Store(start, native_memo_parameters, interpreter.data_ram_reads,
                       interpreter.data_ram_writes, native_macro->native_writes);
        }
        if (static const bool mme_dump = std::getenv("EDEN_NX2_MME_DUMP") != nullptr;
            mme_dump && (*native_macro->native_interpreter.active_dram)[0x27] != dram0_before) {
            LOG_INFO(HW_GPU, "MME data RAM[0x27] {:#x} -> {:#x} by engine {} macro start={:#x}",
                     dram0_before, (*native_macro->native_interpreter.active_dram)[0x27], fmt::ptr(this),
                     native_macro_positions[entry]);
        }
        if (!result.success) {
            native_macro->native_execution_failed = true;
            if (static const bool diagnostics = std::getenv("EDEN_NATIVE_DRAW_DIAGNOSTICS") != nullptr;
                diagnostics) {
                std::ofstream dump("native-compute-mme.bin", std::ios::binary);
                dump.write(reinterpret_cast<const char*>(native_macro->native_code.data()), sizeof(native_macro->native_code));
            }
            LOG_ERROR(HW_GPU, "Native MME failed: compute start={:#x}, pc={:#x}, consumed={}/{}, error={}, parameters={:08x}",
                native_macro_positions[entry], result.pc, result.consumed, native_parameters.size(), result.error,
                fmt::join(native_parameters, ","));
        }
        native_parameters.clear();
        return true;
    }
    native_registers[method] = argument;
    if (method == 0x6c3) { // SET_REPORT_SEMAPHORE_D: the compute class's semaphore release
        ProcessNativeReportSemaphore(argument);
        return true;
    }
    if (method == 0x5a || (method >= 0xc6 && method <= 0x108)) {
        VideoCommon::TraceNativeQuery(12, memory_manager.GetID(), method, 0, 0, argument, 0);
    }
    if (method == 0x107) {
        const GPUVAddr address = ((GPUVAddr{native_registers[0xc6]} << 32) |
            native_registers[0xc7]) << 8;
        const GPUVAddr program = (GPUVAddr{native_registers[0xc8 + 49] & 0x1ffff} << 32) |
            native_registers[0xc8 + 48];
        const u32 control = native_registers[0xa7];
        LOG_DEBUG(HW_GPU, "Native inline QMD: address={:#x}, program={:#x}, control={:#x}, grid={}/{}/{}",
            address, program, control, native_registers[0xc8 + 12],
            native_registers[0xc8 + 13] & 0xffff, native_registers[0xc8 + 14] & 0xffff);
        if (static const bool diagnostics = std::getenv("EDEN_NATIVE_DRAW_DIAGNOSTICS") != nullptr;
            diagnostics) {
            std::ofstream dump("native-inline-qmd.bin", std::ios::binary);
            dump.write(reinterpret_cast<const char*>(native_registers.data() + 0xc8), 256);
            std::ofstream registers("native-inline-compute-registers.bin", std::ios::binary);
            registers.write(reinterpret_cast<const char*>(native_registers.data()), sizeof(native_registers));
            if (memory_manager.IsFullyMappedRange(program, 0x10000)) {
                std::vector<u8> code(0x10000);
                memory_manager.ReadBlockUnsafe(program, code.data(), code.size());
                std::ofstream shader("native-inline-compute-shader.bin", std::ios::binary);
                shader.write(reinterpret_cast<const char*>(code.data()), code.size());
            }
        }
        if (!memory_manager.IsFullyMappedRange(address, 256)) {
            native_macro->native_execution_failed = true;
            LOG_ERROR(HW_GPU, "Unmapped native inline QMD destination");
            return true;
        }
        {
            VideoCommon::Nx2Inline::SourceScope inline_source{VideoCommon::Nx2Inline::Source::Qmd};
            // The GPU copy writes all three grid words: with some written since, read the rest
            // back into the registers instead.
            if (native_inline_dimensions && native_inline_dimension_mask != 0b111 &&
                !MaterializeNativeInlineDimensions()) {
                native_macro->native_execution_failed = true;
                return true;
            }
            rasterizer->AccelerateInlineToMemory(address, 256,
                std::span<const u8>{reinterpret_cast<const u8*>(native_registers.data() + 0xc8), 256});
            if (native_inline_dimensions &&
                !CopyNativeDimensions(native_inline_dimensions, address + 0x30)) {
                native_macro->native_execution_failed = true;
                return true;
            }
        }
        if ((control & (1U << 24)) || !(native_registers[0xcc] & (1U << 12))) {
            const u32 previous = native_registers[0xad];
            native_registers[0xad] = static_cast<u32>(address >> 8);
            ProcessNativeMethod(system, 0xb0, 3, true);
            native_registers[0xad] = previous;
        }
        return true;
    }
    switch (method) {
    case 0x45: native_macro->ClearCode(argument); return true;
    case 0x46: native_macro->AddCode(0, argument); return true;
    case 0x47: native_bind_pointer = argument; return true;
    case 0x48:
        if (native_bind_pointer < native_macro_positions.size()) native_macro_positions[native_bind_pointer++] = argument;
        else LOG_ERROR(HW_GPU, "Native compute macro bind out of bounds");
        return true;
    case 0xae: case 0xaf: case 0xb0: {
        const GPUVAddr qmd_address = GPUVAddr{native_registers[0xad]} << 8;
        VideoCommon::TraceNativeQuery(9, memory_manager.GetID(), qmd_address,
            memory_manager.GpuToCpuAddress(qmd_address).value_or(0), method, argument, 0);
        if (method == 0xae || (method == 0xaf && !(argument & 2)) ||
            (method == 0xb0 && ((argument & 15) == 0 || (argument & 15) == 1))) return true;
        static const bool qmd_diagnostics = std::getenv("EDEN_NATIVE_DRAW_DIAGNOSTICS") != nullptr;
        if ((argument & 15) == 12 && qmd_diagnostics) {
            static u32 captured{};
            if (captured++ == 0 && memory_manager.IsFullyMappedRange(qmd_address, 256)) {
                std::array<u32, 64> descriptor{};
                memory_manager.ReadBlockUnsafe(qmd_address, descriptor.data(), sizeof(descriptor));
                std::ofstream dump("native-increment-qmd.bin", std::ios::binary);
                dump.write(reinterpret_cast<const char*>(descriptor.data()), sizeof(descriptor));
                LOG_WARNING(HW_GPU, "Native increment dependency descriptor: address={:#x}, words={:08x}",
                    qmd_address, fmt::join(descriptor, ","));
            }
        }
        const auto error = native_qmd.Signal(qmd_address, argument,
            [&](u64 address, NativeQmdScheduler::Descriptor& descriptor,
                std::optional<u64>& indirect_grid) {
                if (!memory_manager.IsFullyMappedRange(address, sizeof(descriptor))) return false;
                LookaheadNoteQmdRead(address);
                // Draw prep: drained to the queued writers first (the dirty queries below ask
                // the back's caches); queued stores are overlaid on the read.
                // Front trim bit 4: not to queued native dimensions copies into the
                // grid words alone (`native_dims`): their GPU copy leaves guest memory as it is,
                // and the grid is then taken natively (indirect) from where the copy writes.
                namespace Perf = VideoCommon::Nx2Perf;
                bool native_dims = false;
                bool overlay =
                    prep != nullptr &&
                    prep->FrontRead(VideoCommon::PrepRead::Qmd, address, sizeof(descriptor), true,
                                    false, &native_dims);
                const VideoCommon::PrepCallerScope caller{VideoCommon::PrepCaller::Qmd};
                // The rest of the descriptor (all but the grid words) GPU-modified, asked once
                // when needed: with `native_dims` the only queued writers over the descriptor
                // were the copies into the grid words, so the drain below leaves it as it is.
                std::optional<bool> rest;
                const auto rest_dirty = [&] {
                    if (!rest) {
                        rest = memory_manager.IsMemoryDirty(address, 0x30,
                                                            VideoCommon::CacheType::BufferCache) ||
                               memory_manager.IsMemoryDirty(address + 0x3c,
                                                            sizeof(descriptor) - 0x3c,
                                                            VideoCommon::CacheType::BufferCache);
                    }
                    return *rest;
                };
                if (native_dims && rest_dirty()) {
                    // The rest of the descriptor takes the flush below, whose read must hold the
                    // copied grid: drained to the copies after all.
                    native_dims = false;
                    overlay = prep->FrontRead(VideoCommon::PrepRead::Qmd, address,
                                              sizeof(descriptor), true);
                }
                if (native_dims) {
                    Perf::Add(Perf::Counter::FrontTrimQmdSkip);
                }
                // With `native_dims`: the copies make the grid words GPU-modified.
                const bool dirty_grid =
                    native_dims || memory_manager.IsMemoryDirty(
                                       address + 0x30, 12, VideoCommon::CacheType::BufferCache);
                if (dirty_grid && !rest_dirty()) {
                    indirect_grid = address + 0x30;
                    if (VideoCommon::Nx2Perf::enabled) {
                        const bool emulator = VideoCommon::Nx2Inline::IsDimsSlot(
                            memory_manager.GpuToCpuAddress(address + 0x30).value_or(0));
                        (emulator ? VideoCommon::Nx2Inline::qmd_grid_emulator
                                  : VideoCommon::Nx2Inline::qmd_grid_guest)
                            .fetch_add(1, std::memory_order_relaxed);
                    }
                } else if (rest.value_or(false) ||
                           memory_manager.IsMemoryDirty(address, sizeof(descriptor),
                                                        VideoCommon::CacheType::BufferCache)) {
                    if (VideoCommon::Nx2Perf::enabled) {
                        VideoCommon::Nx2Inline::qmd_gpu_flush.fetch_add(
                            1, std::memory_order_relaxed);
                    }
                    memory_manager.FlushRegion(address, sizeof(descriptor),
                                               VideoCommon::CacheType::BufferCache);
                }
                memory_manager.ReadBlockUnsafe(address, descriptor.data(), sizeof(descriptor));
                if (overlay) {
                    // Older stores are not taken for the grid words the copies replace (they
                    // stay as read; the dispatch takes the grid from indirect_grid).
                    const std::array<u32, 3> grid{descriptor[12], descriptor[13], descriptor[14]};
                    prep->Overlay(address, descriptor.data(), sizeof(descriptor));
                    if (native_dims) {
                        std::copy(grid.begin(), grid.end(), descriptor.begin() + 12);
                    }
                }
                if (native_dims && Perf::FrontTrimCheck()) [[unlikely]] {
                    prep->CheckNativeDims(address, descriptor);
                }
                if (static u32 logged{}; (descriptor[53] & (1U << 23)) && logged < 8) {
                    ++logged;
                    LOG_INFO(HW_GPU, "Native QMD {:#x} releases: {:08x} | {:08x} | {:08x}", address,
                             fmt::join(std::span{descriptor}.subspan(24, 4), ","),
                             fmt::join(std::span{descriptor}.subspan(28, 4), ","),
                             fmt::join(std::span{descriptor}.subspan(52, 4), ","));
                }
                for (u32 slot = 0; slot < 2; ++slot) {
                    const u32 flags = descriptor[25 + slot * 4];
                    if (!(flags & (1U << 23))) continue;
                    const GPUVAddr destination = (GPUVAddr{flags & 0xff} << 32) | descriptor[24 + slot * 4];
                    VideoCommon::TraceNativeQuery(7 + slot, memory_manager.GetID(), destination,
                        memory_manager.GpuToCpuAddress(destination).value_or(0),
                        descriptor[4], descriptor[26 + slot * 4], flags);
                }
                return true;
            },
            [&](u64 address, u32 payload, u32 flags) {
                // Size 0 is the four-word structure (payload and timestamp).
                const bool four_words = (flags >> 30) == 0;
                if (!memory_manager.IsFullyMappedRange(address, four_words ? 16 : sizeof(payload))) return false;
                if (flags & (1U << 26)) {
                    // The reduction op in bits 22:20; bit 24 makes its minimum and maximum signed.
                    const u32 plain_op = (flags >> 20) & 7;
                    const bool is_signed = ((flags >> 24) & 1) != 0;
                    const u32 op = is_signed && plain_op == 1   ? VideoCommon::ReduceSignedMin
                                   : is_signed && plain_op == 2 ? VideoCommon::ReduceSignedMax
                                                                : plain_op;
                    if (DirectReduction(
                            memory_manager, rasterizer, address,
                            [payload, op](u32 old_value) {
                                return VideoCommon::Reduce(op, old_value, payload);
                            },
                            payload, op)) {
                        return true;
                    }
                    if (prep != nullptr) {
                        prep->SetFenceFootprint(address, sizeof(u32));
                    }
                    rasterizer->SignalFence([this, address, payload, op] {
                        u32 value;
                        {
                            Common::Nx2Direct::DeviceWriteScope guard{
                                memory_manager.GpuToCpuAddress(address).value_or(0), sizeof(u32)};
                            if (!guard) [[unlikely]] {
                                return;
                            }
                            value = VideoCommon::Reduce(op, memory_manager.Read<u32>(address),
                                                        payload);
                            memory_manager.Write<u32>(address, value);
                        }
                        if (const auto device = memory_manager.GpuToCpuAddress(address)) {
                            Tegra::Nx2SemaphoreWaiters::Get().OnWrite(
                                *device, value, VideoCommon::Nx2Perf::SemRelease::Qmd);
                        }
                        static const u64 watch = [] {
                            const char* text = std::getenv("EDEN_NX2_SEM_WATCH");
                            return text ? u64{std::strtoull(text, nullptr, 16)} : u64{};
                        }();
                        if (watch != 0 && (address & ~u64{0xf}) == watch) {
                            LOG_INFO(HW_GPU, "Semaphore watch: QMD release reduction {:#x} -> {:#x}", address, value);
                        }
                        VideoCommon::TraceNativeQuery(1, memory_manager.GetID(), address,
                            memory_manager.GpuToCpuAddress(address).value_or(0), 0, value, 1U << 26);
                    });
                } else if (four_words) {
                    rasterizer->Query(address, VideoCommon::QueryType::Payload,
                        VideoCommon::QueryPropertiesFlags::IsAFence | VideoCommon::QueryPropertiesFlags::HasTimeout,
                        payload, 0);
                } else if (flags & (1U << 19)) {
                    // NVN2 tracks QMD completion with a max release (bit 19) into a word other
                    // releases also advance: a plain write would move it backwards and leave
                    // GEQ acquires waiting forever.
                    if (DirectReduction(
                            memory_manager, rasterizer, address,
                            [payload](u32 old_value) { return (std::max)(old_value, payload); },
                            payload, 2)) {
                        return true;
                    }
                    if (prep != nullptr) {
                        prep->SetFenceFootprint(address, sizeof(u32));
                    }
                    rasterizer->SignalFence([this, address, payload] {
                        u32 value;
                        {
                            Common::Nx2Direct::DeviceWriteScope guard{
                                memory_manager.GpuToCpuAddress(address).value_or(0), sizeof(u32)};
                            if (!guard) [[unlikely]] {
                                return;
                            }
                            value = (std::max)(memory_manager.Read<u32>(address), payload);
                            memory_manager.Write<u32>(address, value);
                        }
                        if (const auto device = memory_manager.GpuToCpuAddress(address)) {
                            Tegra::Nx2SemaphoreWaiters::Get().OnWrite(
                                *device, value, VideoCommon::Nx2Perf::SemRelease::Qmd);
                        }
                    });
                } else {
                    static const u64 watch = [] {
                        const char* text = std::getenv("EDEN_NX2_SEM_WATCH");
                        return text ? u64{std::strtoull(text, nullptr, 16)} : u64{};
                    }();
                    if (watch != 0 && (address & ~u64{0xf}) == (watch & ~u64{0xf})) {
                        LOG_INFO(HW_GPU, "Semaphore watch: QMD release {:#x} = {:#x} flags {:#x}", address, payload, flags);
                    }
                    rasterizer->Query(address, VideoCommon::QueryType::Payload,
                        VideoCommon::QueryPropertiesFlags::IsAFence, payload, 0);
                }
                return true;
            }, [&](const auto& descriptor, std::optional<GPUVAddr> indirect_grid) {
                return DispatchNativeCompute(descriptor, indirect_grid);
            });
        if (error.empty()) {
            LOG_DEBUG(HW_GPU, "Native QMD control action={:#x}, QMD={:#x}", argument, qmd_address);
            return true;
        }
        native_macro->native_execution_failed = true;
        std::array<u32, 128> qmd{};
        if (memory_manager.IsFullyMappedRange(qmd_address, sizeof(qmd))) {
            memory_manager.ReadBlockUnsafe(qmd_address, qmd.data(), sizeof(qmd));
        }
        // Log a failing program's first few dispatches only (QMD words 48-49 hold its code
        // address); it fails the same way every frame.
        static std::unordered_map<u64, u32> failures;
        const u64 program = (u64{qmd[49]} << 32) | qmd[48];
        if (failures[program ^ std::hash<std::string>{}(std::string{error})]++ >= 2) {
            return true;
        }
        LOG_ERROR(HW_GPU, "Native QMD failed: {}", error);
        if (qmd_diagnostics && memory_manager.IsFullyMappedRange(qmd_address, sizeof(qmd))) {
            std::ofstream dump("native-qmd.bin", std::ios::binary);
            dump.write(reinterpret_cast<const char*>(qmd.data()), sizeof(qmd));
            std::ofstream macros("native-dispatch-mme.bin", std::ios::binary);
            macros.write(reinterpret_cast<const char*>(native_macro->native_code.data()), sizeof(native_macro->native_code));
            std::ofstream registers("native-dispatch-registers.bin", std::ios::binary);
            registers.write(reinterpret_cast<const char*>(native_registers.data()), sizeof(native_registers));
        }
        LOG_ERROR(HW_GPU, "Native compute dispatch unsupported: method={:#x}, value={:#x}, QMD={:#x}, words={:08x}", method, argument,
                  qmd_address, fmt::join(qmd, ","));
        return true;
    }
    default:
        // The inline upload register block is shared with the older class.
        if (method < Regs::NUM_REGS) {
            regs.reg_array[method] = argument;
            NotePrepReg(method);
        }
        return method != KEPLER_COMPUTE_REG_INDEX(exec_upload) && method != KEPLER_COMPUTE_REG_INDEX(data_upload);
    }
}

void KeplerCompute::CallMethod(Core::System& system, u32 method, u32 method_argument, bool is_last_call) {
    if (native_mode) {
        // Inline upload words a macro emitted are written before any other method can see them.
        if (method != KEPLER_COMPUTE_REG_INDEX(data_upload) && upload_state.HasPartial()) {
            FlushUploadWords();
        }
        if (method >= 0xd4 && method <= 0xd6 && !patching_native_dimensions &&
            native_inline_dimensions) {
            // This word is written over: it no longer comes from the snapshot (the others still
            // do, read back only when read or when a QMD needs a partial set).
            native_inline_dimension_mask &= ~(1U << (method - 0xd4));
            if (native_inline_dimension_mask == 0) {
                native_inline_dimensions.reset();
            }
        }
        if (method == 0x6d) native_upload_register_dimensions.reset();
        // Most of the compute class's register writes (QMD fields replayed by its macros for
        // each of thousands of dispatches a second) only store the value: ~4% of title 1's GPU
        // thread went through ProcessNativeMethod's checks for them.
        if (method < native_plain_methods.size() && native_plain_methods[method]) {
            native_registers[method] = method_argument;
            if (method < Regs::NUM_REGS) {
                regs.reg_array[method] = method_argument;
                NotePrepReg(method);
            }
            return;
        }
        if (ProcessNativeMethod(system, method, method_argument, is_last_call)) return;
    }
    if (method >= Regs::NUM_REGS) {
        LOG_ERROR(HW_GPU, "Compute register out of range: {:#x}", method);
        return;
    }

    regs.reg_array[method] = method_argument;
    NotePrepReg(method);

    switch (method) {
    case KEPLER_COMPUTE_REG_INDEX(exec_upload): {
        // Read by the register launch below, which native mode never reaches (its launch is a
        // QMD, ProcessNativeMethod): kept there, the list only grew.
        if (!native_mode) {
            UploadInfo info{.upload_address = upload_address,
                            .exec_address = upload_state.ExecTargetAddress(),
                            .copy_size = upload_state.GetUploadSize(),
                            .was_dirty = upload_dirty};
            uploads.push_back(info);
        }
        upload_state.ProcessExec(regs.exec_upload.linear != 0);
        break;
    }
    case KEPLER_COMPUTE_REG_INDEX(data_upload): {
        upload_address = current_dma_segment;
        upload_dirty = current_dirty;
        current_dirty = false;
        VideoCommon::Nx2Inline::SourceScope inline_source{VideoCommon::Nx2Inline::Source::I2mCompute};
        upload_state.ProcessData(method_argument, is_last_call);
        break;
    }
    case KEPLER_COMPUTE_REG_INDEX(launch): {
        const GPUVAddr launch_desc_loc = regs.launch_desc_loc.Address();

        for (auto& data : uploads) {
            const GPUVAddr offset = data.exec_address - launch_desc_loc;
            if (offset / sizeof(u32) == LAUNCH_REG_INDEX(grid_dim_x)) {
                const bool source_dirty = memory_manager.IsMemoryDirty(data.upload_address, data.copy_size);
                if (data.was_dirty || source_dirty) {
                    indirect_compute = {data.upload_address};
                }
            }
        }
        uploads.clear();
        ProcessLaunch();
        indirect_compute = std::nullopt;
        break;
    }
    default:
        break;
    }
}

void KeplerCompute::CallMultiMethod(Core::System& system, u32 method, const u32* base_start, u32 amount, u32 methods_pending) {
    if (native_mode) {
        for (u32 i = 0; i < amount; ++i) CallMethod(system, method, base_start[i], methods_pending - i <= 1);
        return;
    }
    switch (method) {
    case KEPLER_COMPUTE_REG_INDEX(data_upload):
        upload_address = current_dma_segment;
        upload_dirty = current_dirty;
        current_dirty = false;
        upload_state.ProcessData(base_start, amount);
        return;
    default:
        for (u32 i = 0; i < amount; i++) {
            CallMethod(system, method, base_start[i], methods_pending - i <= 1);
        }
        break;
    }
}

// EDEN_NX2_COMPUTE_LOOKAHEAD (measurement, see vk_pipeline_cache.cpp): the QMDs read last are
// kept, to tell at a kernel's first dispatch when its QMD was read and which command list was
// in work then. Here, on the thread that parses the command lists; the pipeline is requested
// where the dispatch runs (with the draw prep worker: the back thread, later). Out of line and
// noexcept: the callers keep their control flow.
[[gnu::noinline]] void KeplerCompute::LookaheadNoteQmdRead(GPUVAddr address) noexcept {
    const u64 now = ComputeLookaheadNowNs();
    if (now == 0) {
        return;
    }
    if (lookahead_qmd_reads.empty()) {
        lookahead_qmd_reads.resize(4096);
    }
    lookahead_qmd_reads[lookahead_qmd_next++ % lookahead_qmd_reads.size()] = {
        .address = address, .read_ns = now, .submit_ns = lookahead_taken_submit_ns};
}

// The first dispatch of each kernel code address: when the thread that parses command lists got
// to it, which QMD read it came from (the newest kept one that still names the code) and when
// the guest had submitted the command list in work at that read and now.
[[gnu::noinline]] void KeplerCompute::LookaheadNoteDispatch(
    const NativeQmdScheduler::Descriptor& qmd) noexcept {
    const unsigned long long now = ComputeLookaheadNowNs();
    if (now == 0) {
        return;
    }
    const GPUVAddr code_address = (GPUVAddr{qmd[49] & 0x1ffff} << 32) | qmd[48];
    if (!lookahead_codes.insert(code_address).second) {
        return;
    }
    LookaheadQmdRead found{};
    const size_t size = lookahead_qmd_reads.size();
    for (size_t back = 1; back <= size; ++back) {
        const LookaheadQmdRead& read = lookahead_qmd_reads[(lookahead_qmd_next + size - back) % size];
        std::array<u32, 2> code{};
        if (read.address == 0 ||
            !memory_manager.IsFullyMappedRange(read.address + 48 * 4, sizeof(code))) {
            continue;
        }
        memory_manager.ReadBlockUnsafe(read.address + 48 * 4, code.data(), sizeof(code));
        if (code[0] == qmd[48] && code[1] == qmd[49]) {
            found = read;
            break;
        }
    }
    std::fprintf(stderr,
                 "complook front p=%llu ns=%llu code=%llx qmd=%llx read_ns=%llu qmd_submit_ns=%llu "
                 "cur_submit_ns=%llu\n",
                 static_cast<unsigned long long>(
                     Core::g_nx2_present_count.load(std::memory_order_relaxed)),
                 now, static_cast<unsigned long long>(code_address),
                 static_cast<unsigned long long>(found.address),
                 static_cast<unsigned long long>(found.read_ns),
                 static_cast<unsigned long long>(found.submit_ns),
                 static_cast<unsigned long long>(lookahead_taken_submit_ns));
}

bool KeplerCompute::DispatchNativeCompute(const NativeQmdScheduler::Descriptor& qmd,
                                         std::optional<GPUVAddr> indirect_grid) {
    const auto previous_indirect = indirect_compute;
    indirect_compute = indirect_grid;
    SCOPE_EXIT { indirect_compute = previous_indirect; };
    LookaheadNoteDispatch(qmd);
    launch_description = {};
    launch_description.linked_tsc.Assign((qmd[11] >> 30) & 1);
    launch_description.grid_dim_x.Assign(qmd[12]);
    launch_description.grid_dim_y.Assign(qmd[13] & 0xffff);
    launch_description.grid_dim_z.Assign(qmd[14] & 0xffff);
    launch_description.shared_alloc.Assign(qmd[17] & 0x3ffff);
    launch_description.block_dim_x.Assign(qmd[18] >> 16);
    launch_description.block_dim_y.Assign(qmd[19] & 0xffff);
    launch_description.block_dim_z.Assign(qmd[19] >> 16);
    launch_description.const_buffer_enable_mask.Assign(qmd[20] & 0xff);
    launch_description.local_pos_alloc.Assign(qmd[23] & 0xffffff);
    launch_description.local_crs_alloc.Assign(qmd[50] & 0xffffff);
    regs.code_loc.address_low = qmd[48];
    regs.code_loc.address_high = qmd[49] & 0x1ffff;
    NotePrepReg(KEPLER_COMPUTE_REG_INDEX(code_loc.address_low));
    NotePrepReg(KEPLER_COMPUTE_REG_INDEX(code_loc.address_high));
    for (u32 slot = 0; slot < NumConstBuffers; ++slot) {
        const u32 high = qmd[33 + slot * 2];
        if (high & 0x1ff00) {
            LOG_ERROR(HW_GPU, "Native compute constant address exceeds supported GPU width");
            return false;
        }
        auto& buffer = launch_description.const_buffer_config[slot];
        buffer.address_low = qmd[32 + slot * 2];
        buffer.address_high.Assign(high & 0xff);
        buffer.size.Assign(((high >> 19) & 0x1fff) << 4);
    }
    if (!launch_description.block_dim_x || !launch_description.block_dim_y || !launch_description.block_dim_z)
        return false;
    try {
        rasterizer->DispatchCompute();
    } catch (const Shader::Exception& error) {
        return RejectedDispatch(error, &qmd);
    }
    // Draw prep worker: the back rejected an earlier one (its exception stays there).
    return prep == nullptr || !prep->TakeComputeRejection();
}

bool KeplerCompute::RejectedDispatch(const Shader::Exception& error,
                                     const NativeQmdScheduler::Descriptor* qmd) {
    {
        // Every dropped dispatch counts; each program is logged once, with the constant bank 0
        // words its pointers come from (bytes 0x40-0x100), to find what it would have written.
        const GPUVAddr program = regs.code_loc.Address();
        VideoCommon::Nx2Diag::Note(VideoCommon::Nx2Diag::Counter::ComputeRejected, [&] {
            return fmt::format("native compute program {:#x}: {}", program, error.what());
        });
        static std::unordered_set<GPUVAddr> logged;
        if (logged.insert(program).second) {
            const auto& cbuf = launch_description.const_buffer_config[0];
            const GPUVAddr cbuf_address = (GPUVAddr{cbuf.address_high} << 32) | cbuf.address_low;
            std::array<u64, 24> words{};
            if (cbuf_address != 0) {
                memory_manager.ReadBlockUnsafe(cbuf_address + 0x40, words.data(), sizeof(words));
            }
            LOG_ERROR(HW_GPU, "Native compute shader rejected: {} (program {:#x}, c0 at {:#x}, "
                      "0x40-0x100: {:016x})",
                      error.what(), program, cbuf_address, fmt::join(words, " "));
        }
        if (std::string_view{error.what()}.find("matrix multiply") != std::string_view::npos) {
            if (qmd != nullptr) {
                DescribeNativeResources(*qmd);
            }
            // The console runs this on tensor cores; stand in with a plain upscale of its input.
            return UpscaleInsteadOfNativeProgram();
        }
        return false;
    }
}

// Logs the images a rejected program's handles (constant bank 0, bytes 0x80-0x11c) point to, so a
// substitute (e.g. an upscale blit for a tensor-core pass) can find its inputs and output.
void KeplerCompute::DescribeNativeResources(const NativeQmdScheduler::Descriptor& qmd) {
    static u32 described{};
    if (described++ >= 2) return;
    const auto& cbuf = launch_description.const_buffer_config[0];
    const GPUVAddr cbuf_address = (GPUVAddr{cbuf.address_high} << 32) | cbuf.address_low;
    LOG_INFO(HW_GPU, "Native resources: cbuf0 {:#x} size {:#x}, grid {}x{}x{}, block {}x{}x{}, tic pool {:#x}",
             cbuf_address, cbuf.size.Value(), qmd[12], qmd[13] & 0xffff, qmd[14] & 0xffff,
             launch_description.block_dim_x.Value(), launch_description.block_dim_y.Value(),
             launch_description.block_dim_z.Value(), regs.tic.Address());
    for (u32 offset = 0x80; offset < 0x120; offset += 4) {
        const u32 handle = memory_manager.Read<u32>(cbuf_address + offset);
        const u32 tic_index = handle & 0xfffff;
        if (handle == 0 || tic_index > regs.tic.limit) continue;
        const auto tic = GetTICEntry(tic_index);
        LOG_INFO(HW_GPU, "  handle @{:#x} = {:#x}: tic {} address {:#x} {}x{} format {:#x} types {}/{}/{}/{}",
                 offset, handle, tic_index, tic.Address(), tic.Width(), tic.Height(),
                 static_cast<u32>(tic.format.Value()), static_cast<u32>(tic.r_type.Value()),
                 static_cast<u32>(tic.g_type.Value()), static_cast<u32>(tic.b_type.Value()),
                 static_cast<u32>(tic.a_type.Value()));
    }
}

std::atomic<u32> g_nx2_trace_draws_after_upscale{};

// Title 4's upscaler reads the tonemapped frame through the texture handle at cbuf0+0x90 and
// writes the output resolution image through the surface handle at cbuf0+0xa0 (from its
// TLD/SUST operands). Blit one to the other with bilinear filtering when both are plain 2D images
// of the same format and the output is larger.
bool KeplerCompute::UpscaleInsteadOfNativeProgram() {
    const auto& cbuf = launch_description.const_buffer_config[0];
    const GPUVAddr cbuf_address = (GPUVAddr{cbuf.address_high} << 32) | cbuf.address_low;
    const auto image = [&](u32 offset) -> std::optional<Texture::TICEntry> {
        const u32 tic_index = memory_manager.Read<u32>(cbuf_address + offset) & 0xfffff;
        if (tic_index > regs.tic.limit) return std::nullopt;
        return GetTICEntry(tic_index);
    };
    const auto input = image(0x90), output = image(0xa0);
    if (!input || !output || input->format != output->format || input->Address() == 0 ||
        output->Address() == 0 || output->Width() <= input->Width() || !input->IsBlockLinear() ||
        !output->IsBlockLinear())
        return false;
    using RTFormat = Tegra::RenderTargetFormat;
    RTFormat format{};
    switch (input->format) {
    case Texture::TextureFormat::A2B10G10R10: format = RTFormat::A2B10G10R10_UNORM; break;
    case Texture::TextureFormat::A8B8G8R8: format = RTFormat::A8B8G8R8_UNORM; break;
    case Texture::TextureFormat::B10G11R11: format = RTFormat::B10G11R11_FLOAT; break;
    case Texture::TextureFormat::R16G16B16A16: format = RTFormat::R16G16B16A16_FLOAT; break;
    default: return false;
    }
    const auto surface = [&](const Texture::TICEntry& tic) {
        Fermi2D::Surface result{};
        result.format = format;
        result.linear = Fermi2D::MemoryLayout::BlockLinear;
        result.block_width.Assign(tic.block_width);
        result.block_height.Assign(tic.block_height);
        result.block_depth.Assign(tic.block_depth);
        result.depth = 1;
        result.width = tic.Width();
        result.height = tic.Height();
        result.addr_upper = static_cast<u32>(tic.Address() >> 32);
        result.addr_lower = static_cast<u32>(tic.Address());
        return result;
    };
    const Fermi2D::Config config{
        .operation = Fermi2D::Operation::SrcCopy,
        .filter = Fermi2D::Filter::Bilinear,
        .must_accelerate = true,
        .dst_x0 = 0,
        .dst_y0 = 0,
        .dst_x1 = static_cast<s32>(output->Width()),
        .dst_y1 = static_cast<s32>(output->Height()),
        .src_x0 = 0,
        .src_y0 = 0,
        .src_x1 = static_cast<s32>(input->Width()),
        .src_y1 = static_cast<s32>(input->Height()),
    };
    // Debug: does the input hold anything? Download it once and count non-zero words.
    static const u32 sample_at = [] {
        const char* value = std::getenv("EDEN_NX2_SAMPLE_AT");
        return value ? static_cast<u32>(std::strtoul(value, nullptr, 10)) : 20U;
    }();
    if (static u32 sampled{}; sampled++ == sample_at) {
        const auto sample = [&](const Texture::TICEntry& tic) {
            const u64 size = u64{tic.Width()} * tic.Height() * 4;
            if (const auto device = memory_manager.GpuToCpuAddress(tic.Address())) {
                rasterizer->FlushRegion(*device, size, VideoCommon::CacheType::All);
            }
            u32 nonzero{}, samples{};
            u64 sum{};
            for (u64 offset = 0; offset < size; offset += 4096 + 4) {
                const u32 word = memory_manager.Read<u32>(tic.Address() + offset);
                ++samples;
                nonzero += word != 0;
                sum += (word & 0x3ff) + ((word >> 10) & 0x3ff) + ((word >> 20) & 0x3ff);
            }
            LOG_INFO(HW_GPU, "Upscale fallback image {:#x}: {}/{} sampled words non-zero, mean channel {}",
                     tic.Address(), nonzero, samples, samples ? sum / (samples * 3) : 0);
        };
        sample(*input);
        sample(*output);
        // Every 2560x1440 target the in-game passes draw to (from EDEN_NX2_RT_TRACE).
        for (const GPUVAddr address : {0x8116a03000ULL, 0x8117ae5000ULL, 0x8114b62000ULL,
                                       0x8115a63000ULL, 0x8117904000ULL, 0x8114a02000ULL}) {
            Texture::TICEntry fake = *input;
            const u64 size = 2560ULL * 1440 * 4;
            if (const auto device = memory_manager.GpuToCpuAddress(address)) {
                rasterizer->FlushRegion(*device, size, VideoCommon::CacheType::All);
            }
            u32 nonzero{}, samples{}, distinct{};
            u32 last{};
            for (u64 offset = 0; offset < size; offset += 4096 + 4) {
                const u32 word = memory_manager.Read<u32>(address + offset);
                ++samples;
                nonzero += word != 0;
                distinct += word != last;
                last = word;
            }
            LOG_INFO(HW_GPU, "Upscale fallback target {:#x}: {}/{} non-zero, {} changes", address, nonzero,
                     samples, distinct);
            (void)fake;
        }
    }
    auto source = surface(*input);
    // EDEN_NX2_UPSCALE_SOURCE=<gpu address>: blit from another same-sized image (debug aid).
    if (static const u64 override_source = [] {
            const char* value = std::getenv("EDEN_NX2_UPSCALE_SOURCE");
            return value ? std::strtoull(value, nullptr, 16) : 0ULL;
        }();
        override_source != 0) {
        source.addr_upper = static_cast<u32>(override_source >> 32);
        source.addr_lower = static_cast<u32>(override_source);
        if (const char* value = std::getenv("EDEN_NX2_UPSCALE_SOURCE_FORMAT")) {
            source.format = static_cast<RTFormat>(std::strtoul(value, nullptr, 16));
        }
    }
    const bool done = rasterizer->AccelerateSurfaceCopy(source, surface(*output), config);
    if (static u32 checked{}; checked++ == sample_at) {
        const u64 size = u64{output->Width()} * output->Height() * 4;
        if (const auto device = memory_manager.GpuToCpuAddress(output->Address())) {
            rasterizer->FlushRegion(*device, size, VideoCommon::CacheType::All);
        }
        u32 nonzero{}, samples{}, changes{}, last{};
        for (u64 offset = 0; offset < size; offset += 4096 + 4) {
            const u32 word = memory_manager.Read<u32>(output->Address() + offset);
            ++samples;
            nonzero += word != 0;
            changes += word != last;
            last = word;
        }
        LOG_INFO(HW_GPU, "Upscale fallback output after blit: {}/{} non-zero, {} changes", nonzero, samples,
                 changes);
    }
    // Debug: trace the draws that follow one upscale (EDEN_NX2_RT_TRACE_AFTER_UPSCALE).
    static const u32 trace_at = [] {
        const char* value = std::getenv("EDEN_NX2_TRACE_AFTER_UPSCALE");
        return value ? static_cast<u32>(std::strtoul(value, nullptr, 10)) : 30U;
    }();
    if (static u32 count{}; ++count == trace_at) g_nx2_trace_draws_after_upscale = 40;
    static u32 logged{};
    if (logged++ < 4) {
        LOG_INFO(HW_GPU, "Upscale fallback {:#x} {}x{} block {}/{}/{} -> {:#x} {}x{} block {}/{}/{} levels {}: {}",
                 input->Address(), input->Width(), input->Height(), input->block_width.Value(),
                 input->block_height.Value(), input->block_depth.Value(), output->Address(),
                 output->Width(), output->Height(), output->block_width.Value(),
                 output->block_height.Value(), output->block_depth.Value(), output->max_mip_level.Value(),
                 done ? "blitted" : "not accelerated");
    }
    return done;
}

void KeplerCompute::ProcessLaunch() {
    const GPUVAddr launch_desc_loc = regs.launch_desc_loc.Address();
    constexpr u64 bytes = LaunchParams::NUM_LAUNCH_PARAMETERS * sizeof(u32);
    const bool overlay = prep != nullptr &&
                         prep->FrontRead(VideoCommon::PrepRead::Qmd, launch_desc_loc, bytes, true);
    memory_manager.ReadBlockUnsafe(launch_desc_loc, &launch_description, bytes);
    if (overlay) {
        prep->Overlay(launch_desc_loc, &launch_description, bytes);
    }
    try {
        rasterizer->DispatchCompute();
    } catch (const Shader::Exception& error) {
        // As a native launch whose program is rejected: the dispatch is dropped, the channel
        // goes on.
        LOG_ERROR(HW_GPU, "Legacy compute launch rejected at program {:#x} (QMD {:#x}): {}",
                  regs.code_loc.Address() + launch_description.program_start, launch_desc_loc,
                  error.what());
    }
}

Texture::TICEntry KeplerCompute::GetTICEntry(u32 tic_index) const {
    const GPUVAddr tic_address_gpu{regs.tic.Address() + tic_index * sizeof(Texture::TICEntry)};

    Texture::TICEntry tic_entry;
    memory_manager.ReadBlockUnsafe(tic_address_gpu, &tic_entry, sizeof(Texture::TICEntry));
    return tic_entry;
}

Texture::TSCEntry KeplerCompute::GetTSCEntry(u32 tsc_index) const {
    const GPUVAddr tsc_address_gpu{regs.tsc.Address() + tsc_index * sizeof(Texture::TSCEntry)};

    Texture::TSCEntry tsc_entry;
    memory_manager.ReadBlockUnsafe(tsc_address_gpu, &tsc_entry, sizeof(Texture::TSCEntry));
    return tsc_entry;
}

} // namespace Tegra::Engines
