// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2021 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <algorithm>
#include <cstring>
#include <string>
#include <unordered_set>
#include <fmt/ranges.h>
#include <array>
#include <vector>
#include <boost/container/small_vector.hpp>

#include <atomic>
#include <cstdlib>
#include <mutex>

#include "common/assert.h"
#include "common/cityhash.h"
#include "shader_recompiler/frontend/maxwell/control_flow.h"
#include "shader_recompiler/frontend/ampere/program_address_map.h"
#include "shader_recompiler/frontend/maxwell/decode.h"
#include "shader_recompiler/frontend/maxwell/instruction.h"
#include "shader_recompiler/exception.h"
#include "shader_recompiler/object_pool.h"
#include "video_core/control/channel_state.h"
#include "video_core/dirty_flags.h"
#include "common/nx2_direct_hook.h"
#include "video_core/draw_prep.h"
#include "video_core/engines/kepler_compute.h"
#include "video_core/engines/maxwell_3d.h"
#include "video_core/host1x/gpu_device_memory_manager.h"
#include "video_core/memory_manager.h"
#include "video_core/nx2_bind_diag.h"
#include "video_core/nx2_coh.h"
#include "video_core/nx2_perf_counters.h"
#include "video_core/shader_cache.h"
#include "video_core/shader_environment.h"
#include "video_core/texture_cache/util.h"

namespace VideoCommon {

namespace {
/// Guards RefreshStages' function-local once-sets of the rejected-program logs, which more than
/// one GPU thread may reach. Error path only.
std::mutex rejected_log_mutex;

/// A draw skipped because a stage's program failed to translate (keyed by program address).
void NoteGraphicsRejected(GPUVAddr program) {
    Nx2Diag::NoteKey(
        Nx2Diag::Counter::GraphicsRejected, program,
        [&] { return fmt::format("{:#x}", program); },
        [] { return std::string{"graphics program failed to translate: its draws are skipped"}; });
}

/// Draw prep: whether a program may write guest memory, from all its instructions (not only up
/// to the first EXIT). Fail-closed: a store to global, generic or surface memory, a word that
/// does not decode, indirect or absolute control flow, a branch target or the fall-through
/// outside the scanned code: no proof (the counter says why).
/// EDEN_NX2_NOSTORE_LOG=1: why the first programs stay unproven (diagnosis).
void NoteUnproven(const char* why, u32 pc, u64 raw, const GenericEnvironment::InstructionWords& words) {
    static const bool log = [] {
        const char* value = std::getenv("EDEN_NX2_NOSTORE_LOG");
        return value != nullptr && value[0] == '1';
    }();
    static std::atomic<u32> logged{};
    if (log && logged.fetch_add(1, std::memory_order_relaxed) < 200) {
        const auto opcode = Shader::Maxwell::TryDecode(raw);
        LOG_WARNING(HW_GPU, "nostore unproven: {} pc={:#x} op={} raw={:016x} base={:#x} begin={:#x} end={:#x}",
                    why, pc, opcode ? Shader::Maxwell::NameOf(*opcode) : "?", raw, words.base,
                    words.begin, words.end);
    }
}

/// The deny list below was checked against these opcodes: a new one may write memory.
constexpr size_t MaxwellOpcodes = 0
#define INST(name, cute, encode) +1
#include "shader_recompiler/frontend/maxwell/maxwell.inc"
#undef INST
    ;
static_assert(MaxwellOpcodes == 282, "new Maxwell opcodes: classify them in ProveStoreFree");

/// 0 when proven, else the reason (ShaderInfo::store_proof).
u8 ProveStoreFree(const GenericEnvironment::InstructionWords& words) {
    using Shader::Maxwell::Opcode;
    using Counter = Nx2Perf::Counter;
    // As Location aligns it: a scheduling word's address means the instruction after it.
    const auto inside = [&](u32 target) {
        target += target % 32 == 0 ? 8 : 0;
        return target % 8 == 0 && target >= words.begin && target < words.end;
    };
    if (words.begin < words.base || words.end < words.begin ||
        (words.end - words.base) / sizeof(u64) > words.code.size()) {
        Nx2Perf::Add(Counter::PrepNostoreUnprovenDecode);
        return 3;
    }
    // A native program's computed branches (BRX) go to native addresses, which the environment
    // translates through the program's address map (Ampere::NativeProgramAddress; an address
    // outside it fails the translation). Every map entry inside the scanned code: any target is.
    const bool native_map{Shader::Ampere::HasNativeAddressMap(words.code)};
    u32 max_target{}; // the highest branch target (trailing NOPs must not be reachable)
    bool brx{};
    u32 last_pc{};
    u64 last_raw{};
    bool ends{}; // the last instruction (NOPs aside) ends the flow: nothing falls off the end
    for (u32 pc = words.begin; pc < words.end; pc += sizeof(u64)) {
        if (pc % 32 == 0) {
            continue; // scheduling word
        }
        const Shader::Maxwell::Instruction inst{words.code[(pc - words.base) / sizeof(u64)]};
        const std::optional<Opcode> opcode{Shader::Maxwell::TryDecode(inst.raw)};
        if (!opcode) {
            NoteUnproven("decode", pc, inst.raw, words);
            Nx2Perf::Add(Counter::PrepNostoreUnprovenDecode);
            return 3;
        }
        switch (*opcode) {
        case Opcode::ST:
        case Opcode::STG:
        case Opcode::ATOM:
        case Opcode::ATOM_cas:
        case Opcode::RED:
        case Opcode::SUST:
        case Opcode::SUATOM:
        case Opcode::SUATOM_cas:
        case Opcode::SURED:
            NoteUnproven("store", pc, inst.raw, words);
            Nx2Perf::Add(Counter::PrepNostoreUnprovenStore);
            return 1;
        case Opcode::BRX:
            if (native_map) {
                brx = true;
                break;
            }
            NoteUnproven("indirect", pc, inst.raw, words);
            Nx2Perf::Add(Counter::PrepNostoreUnprovenCflow);
            return 2;
        case Opcode::JMX:
        case Opcode::JMP:
        case Opcode::JCAL:
        case Opcode::PRET:
            NoteUnproven("indirect", pc, inst.raw, words);
            Nx2Perf::Add(Counter::PrepNostoreUnprovenCflow);
            return 2;
        case Opcode::BRA:
        case Opcode::CAL:
        case Opcode::SSY:
        case Opcode::PBK:
        case Opcode::PCNT:
        case Opcode::PEXIT:
        case Opcode::PLONGJMP:
            if (const u32 target{pc + static_cast<u32>(inst.branch.Offset()) + 8u};
                inst.branch.is_cbuf.Value() != 0 || !inside(target)) {
                NoteUnproven("target", pc, inst.raw, words);
                Nx2Perf::Add(Counter::PrepNostoreUnprovenCflow);
                return 2;
            } else {
                max_target = std::max(max_target, target);
            }
            break;
        default:
            break;
        }
        if (*opcode != Opcode::NOP) {
            last_pc = pc;
            last_raw = inst.raw;
            const bool flow_end{*opcode == Opcode::EXIT || *opcode == Opcode::BRA ||
                                *opcode == Opcode::RET || *opcode == Opcode::BRK ||
                                *opcode == Opcode::CONT || *opcode == Opcode::SYNC};
            ends = flow_end && inst.Pred() == Shader::Maxwell::Predicate{true} &&
                   inst.branch.flow_test.Value() == Shader::IR::FlowTest::T;
        }
    }
    if (brx) {
        // The map: [offsets..., count, magic] at the end of the code.
        const std::span<const u64> code{words.code};
        const u64 count{code[code.size() - 2]};
        if (count == 0 || count + 2 > code.size()) {
            NoteUnproven("brx map", last_pc, last_raw, words);
            Nx2Perf::Add(Counter::PrepNostoreUnprovenCflow);
            return 2;
        }
        const size_t start{code.size() - static_cast<size_t>(count) - 2};
        for (size_t i = start; i < start + count; ++i) {
            if (code[i] > 0xffffffffULL || !inside(static_cast<u32>(code[i]))) {
                NoteUnproven("brx target", last_pc, last_raw, words);
                Nx2Perf::Add(Counter::PrepNostoreUnprovenCflow);
                return 2;
            }
            max_target = std::max(max_target, static_cast<u32>(code[i]));
        }
    }
    // Trailing NOPs after the last (flow-ending) instruction: unreachable, or flow could fall
    // off the end through them.
    if (!ends || max_target > last_pc) {
        NoteUnproven("end", last_pc, last_raw, words);
        Nx2Perf::Add(Counter::PrepNostoreUnprovenCflow);
        return 2;
    }
    return 0;
}
} // namespace

void ShaderCache::InvalidateRegion(VAddr addr, size_t size) {
    std::scoped_lock lock{invalidation_mutex};
    InvalidatePagesInRegion(addr, size);
    RemovePendingShaders();
}

bool ShaderCache::StagesStoreFree() const {
    return std::ranges::any_of(shader_infos, [](const auto& info) { return info != nullptr; }) &&
           std::ranges::all_of(shader_infos, [](const auto& info) {
               return info == nullptr || info->store_free;
           });
}

bool ShaderCache::ComputeStoreFree() const {
    return compute_info != nullptr && compute_info->store_free;
}

VideoCommon::PrepProgramDeps ShaderCache::PrepDeps(
    const std::array<std::shared_ptr<const ShaderInfo>, NUM_PROGRAMS>& programs) const {
    VideoCommon::PrepProgramDeps deps;
    const GPUVAddr base_addr{maxwell3d->regs.program_region.Address()};
    const bool native = maxwell3d->GetNativeMacroEngine().native_turing;
    for (size_t index = 0; index < NUM_PROGRAMS; ++index) {
        if (programs[index] == nullptr) {
            continue;
        }
        const auto& config{maxwell3d->regs.pipelines[index]};
        deps.push_back({programs[index]->token,
                        native ? (static_cast<u64>(config.reserved[0] & 0xff) << 32) |
                                     config.reserved[1]
                               : base_addr + config.offset});
    }
    return deps;
}

VideoCommon::PrepProgramDeps ShaderCache::PrepStageDeps(u64& mapping_gen) {
    VideoCommon::PrepProgramDeps deps{PrepDeps(shader_infos)};
    // RefreshStages may not look them up again for long: moved on while no mapping change
    // reached them (they are still the programs at their addresses).
    const u64 now = gpu_memory->MappingGeneration();
    if (stages_mapping_gen != now && !std::ranges::all_of(deps, [&](const auto& dep) {
            return dep.token != nullptr &&
                   gpu_memory->MappingUnchangedSince(stages_mapping_gen, now, dep.gpu,
                                                     dep.token->size);
        })) {
        // A change reached them, or more changes than the history keeps: looked up again at
        // their addresses (after `now` was read). Other programs there: RefreshStages looks
        // the stages up again at the next draw (and reads the generation then).
        const auto found = [&](const VideoCommon::PrepProgramDep& dep) {
            const std::optional<VAddr> cpu_addr{gpu_memory->GpuToCpuAddress(dep.gpu)};
            if (dep.token == nullptr || !cpu_addr) {
                return false;
            }
            const std::shared_ptr<const ShaderInfo> info{TryGet(*cpu_addr)};
            return info != nullptr && info->token == dep.token;
        };
        if (!std::ranges::all_of(deps, found)) {
            maxwell3d->dirty.flags[VideoCommon::Dirty::Shaders] = true;
            mapping_gen = stages_mapping_gen;
            return deps;
        }
    }
    stages_mapping_gen = now;
    mapping_gen = stages_mapping_gen;
    return deps;
}

VideoCommon::PrepProgramDeps ShaderCache::PrepComputeDeps(u64& mapping_gen) const {
    VideoCommon::PrepProgramDeps deps;
    if (compute_info != nullptr) {
        deps.push_back({compute_info->token, compute_addr});
    }
    mapping_gen = compute_mapping_gen;
    return deps;
}

void ShaderCache::InvalidateRegions(std::span<const std::pair<VAddr, std::size_t>> ranges) {
    std::scoped_lock lock{invalidation_mutex};
    for (const auto& [addr, size] : ranges) {
        InvalidatePagesInRegion(addr, size);
    }
    RemovePendingShaders();
}

u64 ShaderCache::InvalidateRegionCounted(VAddr addr, size_t size) {
    std::scoped_lock lock{invalidation_mutex};
    const u64 hits = InvalidatePagesInRegion(addr, size);
    RemovePendingShaders();
    return hits;
}

void ShaderCache::OnCacheInvalidation(VAddr addr, size_t size) {
    std::scoped_lock lock{invalidation_mutex};
    InvalidatePagesInRegion(addr, size);
}

void ShaderCache::SyncGuestHost() {
    std::scoped_lock lock{invalidation_mutex};
    RemovePendingShaders();
}

ShaderCache::ShaderCache(Tegra::MaxwellDeviceMemoryManager& device_memory_)
    : device_memory{device_memory_} {}

u64 HashMeshState(const MeshState& state) {
    return Common::CityHash64(reinterpret_cast<const char*>(state.data()), sizeof(state)) | 1;
}

// Task and mesh programs are translated with the mesh registers and the header of the pass-through
// geometry program (per-primitive outputs), so pipelines are keyed by them too.
u64 ShaderCache::MeshStateHash() const {
    using Regs = Tegra::Engines::Maxwell3D::Regs;
    const auto& regs{maxwell3d->regs};
    MeshState state{regs.reg_array[Regs::MeshShaderA], regs.reg_array[Regs::MeshShaderB],
                    MeshInitRegister(regs)};
    if (regs.IsShaderConfigEnabled(Regs::ShaderType::Geometry)) {
        const auto& geometry{regs.pipelines[static_cast<size_t>(Regs::ShaderType::Geometry)]};
        const GPUVAddr address{(static_cast<u64>(geometry.reserved[0] & 0xff) << 32) |
                               geometry.reserved[1]};
        gpu_memory->ReadBlockUnsafe(address, state.data() + 3, 20 * sizeof(u32));
    }
    return HashMeshState(state);
}

bool ShaderCache::RefreshStages(std::array<u64, 6>& unique_hashes) try {
    auto& dirty{maxwell3d->dirty.flags};
    if (!dirty[VideoCommon::Dirty::Shaders] && !shaders_removed.load(std::memory_order_relaxed)) {
        return last_shaders_valid;
    }
    dirty[VideoCommon::Dirty::Shaders] = false;
    // Before the lookups below: a removal after this point sets it again.
    if (shaders_removed.exchange(false)) {
        ++stage_removals_seen;
    }
    stages_mapping_gen = gpu_memory->MappingGeneration();

    const GPUVAddr base_addr{maxwell3d->regs.program_region.Address()};
    const bool native = maxwell3d->GetNativeMacroEngine().native_turing;
    const bool mesh{native && maxwell3d->regs.IsMeshEnabled()};
    for (size_t index = 0; index < Tegra::Engines::Maxwell3D::Regs::MaxShaderProgram; ++index) {
        if (!maxwell3d->regs.IsShaderConfigEnabled(index)) {
            // A stage without a program: release the one it had.
            unique_hashes[index] = 0;
            shader_infos[index] = nullptr;
            continue;
        }
        const auto& shader_config{maxwell3d->regs.pipelines[index]};
        const auto program{static_cast<Tegra::Engines::Maxwell3D::Regs::ShaderType>(index)};
        if (program == Tegra::Engines::Maxwell3D::Regs::ShaderType::Pixel &&
            !maxwell3d->regs.rasterize_enable) {
            unique_hashes[index] = 0;
            shader_infos[index] = nullptr;
            continue;
        }
        if (mesh && program == Tegra::Engines::Maxwell3D::Regs::ShaderType::Geometry) {
            // A header without code: the mesh program's environment reads its output map.
            unique_hashes[index] = 0;
            shader_infos[index] = nullptr;
            continue;
        }
        const GPUVAddr shader_addr{native
            ? (static_cast<u64>(shader_config.reserved[0] & 0xff) << 32) | shader_config.reserved[1]
            : base_addr + shader_config.offset};
        const std::optional<VAddr> cpu_shader_addr{gpu_memory->GpuToCpuAddress(shader_addr)};
        if (!cpu_shader_addr) {
            LOG_ERROR(HW_GPU, "Invalid GPU address for shader {:#016x}", shader_addr);
            last_shaders_valid = false;
            return false;
        }
        std::shared_ptr<const ShaderInfo> shader_info{TryGet(*cpu_shader_addr)};
        if (!shader_info && native && IsRejected(*cpu_shader_addr)) {
            // A rejected program fails the same way every time it is bound: skip its draws
            // without rethrowing (two C++ throws each time cost ~1-2% of the GPU thread).
            NoteGraphicsRejected(shader_addr);
            maxwell3d->GetNativeMacroEngine().native_execution_failed = true;
            last_shaders_valid = false;
            return false;
        }
        if (!shader_info) {
            const u32 start_address{native ? 0 : shader_config.offset};
            try {
                // Native programs are lowered while the environment is built (once: the
                // ShaderInfo keeps the result for the pipeline's environments).
                RethrowIfRejected(*cpu_shader_addr);
                GraphicsEnvironment env{*maxwell3d, *gpu_memory, program, native ? shader_addr : base_addr, start_address};
                shader_info = MakeShaderInfo(env, *cpu_shader_addr);
            } catch (const Shader::Exception&) {
                RememberRejection(*cpu_shader_addr);
                NoteGraphicsRejected(shader_addr);
                // Once per program: which stage slot it is bound to, its header and the slot's
                // registers (to tell how a pipeline with task/mesh programs is set up).
                static std::unordered_set<GPUVAddr> described;
                std::scoped_lock log_lock{rejected_log_mutex};
                if (native && described.insert(shader_addr).second) {
                    std::array<u32, 5> header{};
                    gpu_memory->ReadBlockUnsafe(shader_addr, header.data(), sizeof(header));
                    std::array<u32, sizeof(shader_config) / sizeof(u32)> config{};
                    std::memcpy(config.data(), &shader_config, sizeof(config));
                    LOG_ERROR(HW_GPU, "Rejected program {:#x} is bound to stage {}{}: header {:08x}, slot {:08x}",
                              shader_addr, index, mesh ? " (task/mesh mode)" : "",
                              fmt::join(header, " "), fmt::join(config, " "));
                }
                if (mesh) {
                    VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::MeshRejectedPrograms);
                }
                throw;
            }
        }
        shader_infos[index] = shader_info;
        unique_hashes[index] = shader_info->unique_hash;
        if (mesh && (program == Tegra::Engines::Maxwell3D::Regs::ShaderType::VertexB ||
                     program == Tegra::Engines::Maxwell3D::Regs::ShaderType::Tessellation)) {
            unique_hashes[index] ^= MeshStateHash();
        }
    }
    last_shaders_valid = true;
    return true;
} catch (const Shader::Exception& error) {
    auto& native = maxwell3d->GetNativeMacroEngine();
    if (!native.native_turing) throw;
    native.native_execution_failed = true;
    last_shaders_valid = false;
    std::scoped_lock log_lock{rejected_log_mutex};
    // Each rejected program is logged once (the draws that use it keep failing quietly).
    static std::unordered_set<std::string> logged;
    if (logged.insert(error.what()).second) {
        LOG_ERROR(HW_GPU, "Native graphics shader rejected: {}", error.what());
    }
    // Once: show what the vertex stage has bound, to find where an unbound bank's data lives.
    static std::vector<std::string> dumped_errors;
    if (const std::string what{error.what()};
        what.find("constant buffer") != std::string::npos && dumped_errors.size() < 12 &&
        std::count(dumped_errors.begin(), dumped_errors.end(), what) < 3) {
        dumped_errors.push_back(what);
        LOG_INFO(HW_GPU, "VS cbuf dump for: {}", what.substr(0, 40));
        for (u32 slot = 3; slot < 8; ++slot) {
            const auto& buffer = maxwell3d->state.shader_stages[0].const_buffers[slot];
            if (!buffer.enabled) continue;
            std::array<u32, 24> words{};
            gpu_memory->ReadBlockUnsafe(buffer.address, words.data(), sizeof(words));
            LOG_INFO(HW_GPU, "VS cbuf {} at {:#x} size {:#x}: {:08x}", slot, buffer.address, buffer.size,
                     fmt::join(words, " "));
        }
    }
    return false;
}

bool ShaderCache::LookupStages(
    std::array<u64, NUM_PROGRAMS>& unique_hashes,
    std::array<std::shared_ptr<const ShaderInfo>, NUM_PROGRAMS>* infos) const {
    const GPUVAddr base_addr{maxwell3d->regs.program_region.Address()};
    const bool native = maxwell3d->GetNativeMacroEngine().native_turing;
    const bool mesh{native && maxwell3d->regs.IsMeshEnabled()};
    for (size_t index = 0; index < Tegra::Engines::Maxwell3D::Regs::MaxShaderProgram; ++index) {
        const auto program{static_cast<Tegra::Engines::Maxwell3D::Regs::ShaderType>(index)};
        if (!maxwell3d->regs.IsShaderConfigEnabled(index) ||
            (program == Tegra::Engines::Maxwell3D::Regs::ShaderType::Pixel &&
             !maxwell3d->regs.rasterize_enable) ||
            (mesh && program == Tegra::Engines::Maxwell3D::Regs::ShaderType::Geometry)) {
            unique_hashes[index] = 0;
            continue;
        }
        const auto& shader_config{maxwell3d->regs.pipelines[index]};
        const GPUVAddr shader_addr{native
            ? (static_cast<u64>(shader_config.reserved[0] & 0xff) << 32) | shader_config.reserved[1]
            : base_addr + shader_config.offset};
        const std::optional<VAddr> cpu_shader_addr{gpu_memory->GpuToCpuAddress(shader_addr)};
        if (!cpu_shader_addr) {
            return false;
        }
        std::shared_ptr<const ShaderInfo> shader_info{TryGet(*cpu_shader_addr)};
        if (!shader_info) {
            return false;
        }
        unique_hashes[index] = shader_info->unique_hash;
        if (infos != nullptr) {
            (*infos)[index] = std::move(shader_info);
        }
        if (mesh && (program == Tegra::Engines::Maxwell3D::Regs::ShaderType::VertexB ||
                     program == Tegra::Engines::Maxwell3D::Regs::ShaderType::Tessellation)) {
            unique_hashes[index] ^= MeshStateHash();
        }
    }
    return true;
}

const ShaderInfo* ShaderCache::ComputeShader() {
    const GPUVAddr program_base{kepler_compute->regs.code_loc.Address()};
    const auto& qmd{kepler_compute->launch_description};
    const GPUVAddr shader_addr{program_base + qmd.program_start};
    compute_addr = shader_addr;
    compute_mapping_gen = gpu_memory->MappingGeneration();
    const std::optional<VAddr> cpu_shader_addr{gpu_memory->GpuToCpuAddress(shader_addr)};
    if (!cpu_shader_addr) {
        LOG_ERROR(HW_GPU, "Invalid GPU address for shader {:#016x}", shader_addr);
        return nullptr;
    }
    if ((compute_info = TryGet(*cpu_shader_addr))) {
        return compute_info.get();
    }
    try {
        RethrowIfRejected(*cpu_shader_addr);
        ComputeEnvironment env{*kepler_compute, *gpu_memory, program_base, qmd.program_start};
        compute_info = MakeShaderInfo(env, *cpu_shader_addr);
        return compute_info.get();
    } catch (const Shader::Exception&) {
        RememberRejection(*cpu_shader_addr);
        throw;
    }
}

void ShaderCache::RethrowIfRejected(VAddr addr) {
    std::scoped_lock lock{rejected_mutex};
    if (const auto it = rejected_native.find(addr); it != rejected_native.end()) {
        std::rethrow_exception(it->second);
    }
}

bool ShaderCache::IsRejected(VAddr addr) {
    std::scoped_lock lock{rejected_mutex};
    return rejected_native.contains(addr);
}

void ShaderCache::RememberRejection(VAddr addr) {
    std::scoped_lock lock{rejected_mutex};
    rejected_native.emplace(addr, std::current_exception());
    inval_rejected_pages.Mark(addr, 1);
    rejected_lowest.store((std::min)(rejected_lowest.load(std::memory_order_relaxed), addr),
                          std::memory_order_relaxed);
    rejected_highest.store((std::max)(rejected_highest.load(std::memory_order_relaxed), addr),
                           std::memory_order_relaxed);
}

void ShaderCache::GetGraphicsEnvironments(
    GraphicsEnvironments& result, const std::array<u64, NUM_PROGRAMS>& unique_hashes,
    const std::array<std::shared_ptr<const ShaderInfo>, NUM_PROGRAMS>* infos) {
    const auto& programs = infos != nullptr ? *infos : shader_infos;
    size_t env_index{};
    const GPUVAddr base_addr{maxwell3d->regs.program_region.Address()};
    const bool native = maxwell3d->GetNativeMacroEngine().native_turing;
    for (size_t index = 0; index < NUM_PROGRAMS; ++index) {
        if (unique_hashes[index] == 0) {
            continue;
        }
        const auto program{static_cast<Tegra::Engines::Maxwell3D::Regs::ShaderType>(index)};
        auto& env{result.envs[index]};
        const auto& config = maxwell3d->regs.pipelines[index];
        const u32 start_address{native ? 0 : config.offset};
        const GPUVAddr address = native
            ? (static_cast<u64>(config.reserved[0] & 0xff) << 32) | config.reserved[1]
            : base_addr;
        env = GraphicsEnvironment{*maxwell3d, *gpu_memory, program, address, start_address,
                                  programs[index]->lowered_native};
        env.SetCachedSize(programs[index]->size_bytes);
        result.env_ptrs[env_index++] = &env;
    }
}

std::shared_ptr<const ShaderInfo> ShaderCache::TryGet(VAddr addr) const {
    std::scoped_lock lock{lookup_mutex};

    const auto it = lookup_cache.find(addr);
    if (it == lookup_cache.end()) {
        return nullptr;
    }
    return it->second->data;
}

void ShaderCache::Register(std::shared_ptr<ShaderInfo> data, VAddr addr, size_t size) {
    std::scoped_lock lock{invalidation_mutex, lookup_mutex};

    auto token = std::make_shared<ProgramToken>();
    token->addr = addr;
    token->size = static_cast<u32>(size);
    token->registered_seq = VideoCommon::PrepProgramRegistered();
    data->token = token;
    if (!marked_hashes.empty()) {
        if (const auto it = marked_hashes.find(addr); it != marked_hashes.end()) {
            if (it->second == data->unique_hash) {
                Nx2Perf::Add(Nx2Perf::Counter::PrepRemovalSameCode);
            }
            marked_hashes.erase(it);
        }
    }

    const VAddr addr_end = addr + size;
    Entry* const entry = NewEntry(addr, addr_end, std::move(data));
    if (entry == nullptr) {
        // Another entry holds the address: the info is used uncached (no page is marked for
        // it), so the signatures made from it are stale from the start.
        token->removed.store(true, std::memory_order_release);
        VideoCommon::PrepProgramsMarked(1);
        return;
    }

    const u64 page_end = (addr_end + YUZU_PAGESIZE - 1) >> YUZU_PAGEBITS;
    for (u64 page = addr >> YUZU_PAGEBITS; page < page_end; ++page) {
        invalidation_cache[page].push_back(entry);
    }
    inval_entry_pages.Mark(addr, size);
    if (addr < addr_end) {
        lowest_page = (std::min)(lowest_page, addr >> YUZU_PAGEBITS);
        highest_page = (std::max)(highest_page, page_end - 1);
    }

    device_memory.UpdatePagesCachedCount(addr, size, 1);
}

u64 ShaderCache::InvalidatePagesInRegion(VAddr addr, size_t size) {
    // EDEN_NX2_COH: a hand-over funnel, as BufferCache::WriteMemory: the pages of the programs
    // dropped below leave protection for a guest write (Coh::t_edge_reason, plain stores)
    ++VideoCommon::Coh::t_edge_reason;
    const VAddr addr_end = addr + size;
    u64 hits = 0;
    // Rejected programs are few and in a few places: look at them only for writes that can
    // reach them (this runs for every inline upload and pre-draw invalidation).
    if (prep_failed_any.load(std::memory_order_relaxed)) {
        // Programs draw prep could not make (PrepMakeStages): tried again once rewritten.
        std::scoped_lock lock{rejected_mutex};
        const size_t erased = std::erase_if(
            prep_failed_programs, [&](VAddr failed) { return failed >= addr && failed < addr_end; });
        prep_failed_any.store(!prep_failed_programs.empty(), std::memory_order_relaxed);
        if (erased != 0) {
            hits += erased;
            InvalSkipUnmarkRejected(addr, size);
        }
    }
    if (addr_end > rejected_lowest.load(std::memory_order_relaxed) &&
        addr <= rejected_highest.load(std::memory_order_relaxed)) {
        std::scoped_lock lock{rejected_mutex};
        if (const size_t erased =
                boost::unordered::erase_if(rejected_native, [&](const auto& rejected) {
                    return rejected.first >= addr && rejected.first < addr_end;
                });
            erased != 0) {
            hits += erased;
            InvalSkipUnmarkRejected(addr, size);
            // A rejected program has no entry to remove: wake RefreshStages here, or its stages
            // stay skipped (last_shaders_valid) until a shader register changes.
            shaders_removed.store(true);
        }
    }
    // Pages outside the ones programs were ever registered in have no entries.
    const u64 page_end =
        (std::min)((addr_end + YUZU_PAGESIZE - 1) >> YUZU_PAGEBITS, highest_page + 1);
    for (u64 page = (std::max)(addr >> YUZU_PAGEBITS, lowest_page); page < page_end; ++page) {
        auto it = invalidation_cache.find(page);
        if (it == invalidation_cache.end()) {
            continue;
        }
        hits += InvalidatePageEntries(it->second, addr, addr_end);
    }
    --VideoCommon::Coh::t_edge_reason;
    return hits;
}

void ShaderCache::InvalSkipUnmarkRejected(VAddr addr, size_t size) {
    inval_rejected_pages.Unmark(addr, size, [this](u64 page_addr) {
        const auto on_page = [page_addr](VAddr at) {
            return (at >> InvalSkip::PAGE_BITS) ==
                   (page_addr >> InvalSkip::PAGE_BITS);
        };
        return std::ranges::any_of(prep_failed_programs, on_page) ||
               std::ranges::any_of(rejected_native,
                                   [&](const auto& rejected) { return on_page(rejected.first); });
    });
}

void ShaderCache::RemovePendingShaders() {
    if (marked_for_removal.empty()) {
        return;
    }
    // Remove duplicates
    std::ranges::sort(marked_for_removal);
    marked_for_removal.erase(std::unique(marked_for_removal.begin(), marked_for_removal.end()),
                             marked_for_removal.end());
    // The entries own the programs; a stage or a build that still uses one keeps it alive. The
    // removed ones are freed after lookup_mutex is released (a program's last owner frees it).
    boost::container::small_vector<std::unique_ptr<Entry>, 16> removed;
    {
        std::scoped_lock lock{lookup_mutex};
        for (Entry* const entry : marked_for_removal) {
            auto const it = lookup_cache.find(entry->addr_start);
            ASSERT(it != lookup_cache.end());
            removed.push_back(std::move(it->second));
            lookup_cache.erase(it);
        }
    }
    marked_for_removal.clear();
    // After the removal: RefreshStages clears it before its lookups.
    shaders_removed.store(true);
    VideoCommon::PrepShadersRemoved();
}

size_t ShaderCache::InvalidatePageEntries(std::vector<Entry*>& entries, VAddr addr,
                                          VAddr addr_end) {
    size_t index = 0;
    size_t marked = 0;
    while (index < entries.size()) {
        Entry* const entry = entries[index];
        if (!entry->Overlaps(addr, addr_end)) {
            ++index;
            continue;
        }

        // Draw prep: the signatures made from it are stale from here on (before its removal).
        if (entry->data->token != nullptr) {
            entry->data->token->removed.store(true, std::memory_order_release);
        }
        if (VideoCommon::g_prep_publish.load(std::memory_order_relaxed)) {
            if (marked_hashes.size() >= 1024) {
                marked_hashes.clear();
            }
            marked_hashes[entry->addr_start] = entry->data->unique_hash;
        }
        ++marked;
        UnmarkMemory(entry);
        RemoveEntryFromInvalidationCache(entry);
        marked_for_removal.push_back(entry);
    }
    if (marked != 0) {
        VideoCommon::PrepProgramsMarked(marked);
    }
    return marked;
}

void ShaderCache::RemoveEntryFromInvalidationCache(const Entry* entry) {
    const u64 page_end = (entry->addr_end + YUZU_PAGESIZE - 1) >> YUZU_PAGEBITS;
    for (u64 page = entry->addr_start >> YUZU_PAGEBITS; page < page_end; ++page) {
        const auto entries_it = invalidation_cache.find(page);
        ASSERT(entries_it != invalidation_cache.end());
        std::vector<Entry*>& entries = entries_it->second;

        const auto entry_it = std::ranges::find(entries, entry);
        ASSERT(entry_it != entries.end());
        entries.erase(entry_it);
    }
    inval_entry_pages.Unmark(
        entry->addr_start, entry->addr_end - entry->addr_start, [this](u64 page_addr) {
            const auto it = invalidation_cache.find(page_addr >> YUZU_PAGEBITS);
            return it != invalidation_cache.end() &&
                   std::ranges::any_of(it->second, [page_addr](const Entry* other) {
                       return other->Overlaps(page_addr,
                                              page_addr + InvalSkip::PageFlags::PAGE_SIZE);
                   });
        });
}

void ShaderCache::UnmarkMemory(Entry* entry) {
    if (!entry->is_memory_marked) {
        return;
    }
    entry->is_memory_marked = false;

    const VAddr addr = entry->addr_start;
    const size_t size = entry->addr_end - addr;
    device_memory.UpdatePagesCachedCount(addr, size, -1);
}

ShaderCache::Entry* ShaderCache::NewEntry(VAddr addr, VAddr addr_end,
                                          std::shared_ptr<const ShaderInfo> data) {
    auto entry = std::make_unique<Entry>(Entry{addr, addr_end, std::move(data)});
    Entry* const entry_pointer = entry.get();

    if (!lookup_cache.try_emplace(addr, std::move(entry)).second) {
        return nullptr;
    }
    return entry_pointer;
}

std::shared_ptr<const ShaderInfo> ShaderCache::MakeShaderInfo(GenericEnvironment& env,
                                                              VAddr cpu_addr) {
    auto [info, size_bytes] = BuildShaderInfo(env);
    Register(info, cpu_addr, size_bytes);
    return info;
}

std::pair<std::shared_ptr<ShaderInfo>, size_t> ShaderCache::BuildShaderInfo(
    GenericEnvironment& env) {
    auto info = std::make_shared<ShaderInfo>();
    if (const std::optional<u64> cached_hash{env.Analyze()}) {
        info->unique_hash = *cached_hash;
        info->size_bytes = env.CachedSizeBytes();
        // Legacy programs: the range Analyze found; native ones: the lowered instructions.
        if (const auto words{env.AnalyzedInstructions()};
            words) {
            info->store_proof = ProveStoreFree(*words);
            info->store_free = info->store_proof == 0;
        }
    } else {
        // Slow path, not really hit on commercial games
        // Build a control flow graph to get the real shader size
        Shader::ObjectPool<Shader::Maxwell::Flow::Block> flow_block;
        Shader::Maxwell::Flow::CFG cfg{env, flow_block, env.StartAddress()};
        info->unique_hash = env.CalculateHash();
        info->size_bytes = env.ReadSizeBytes();
    }
    info->lowered_native = env.LoweredNative();
    const size_t size_bytes{env.SourceSizeBytes() ? env.SourceSizeBytes() : info->size_bytes};
    return {std::move(info), size_bytes};
}

bool ShaderCache::GpuRangeBusy(GPUVAddr gpu_addr, u64 size) const {
    return gpu_memory->IsMemoryDirty(gpu_addr, size, VideoCommon::CacheType::All);
}

bool ShaderCache::MeshHeaderBusy() const {
    // GraphicsEnvironment reads the geometry slot's primitive header for a mesh program.
    const auto& regs{maxwell3d->regs};
    if (!maxwell3d->GetNativeMacroEngine().native_turing || !regs.IsMeshEnabled() ||
        !regs.IsShaderConfigEnabled(Tegra::Engines::Maxwell3D::Regs::ShaderType::Geometry)) {
        return false;
    }
    const auto& geometry{regs.pipelines[static_cast<size_t>(
        Tegra::Engines::Maxwell3D::Regs::ShaderType::Geometry)]};
    return GpuRangeBusy((static_cast<u64>(geometry.reserved[0] & 0xff) << 32) |
                            geometry.reserved[1],
                        sizeof(Shader::ProgramHeader));
}

bool ShaderCache::PrepMakeStages() {
    using Counter = VideoCommon::Nx2Perf::Counter;
    // Programs are read from their start; their size is known only after. This window is
    // checked first (a read in it flushes nothing), the bytes read are checked after (a
    // program whose bytes were not all clean is not registered).
    constexpr u64 ProgramWindow = 64 * 1024;
    const GPUVAddr base_addr{maxwell3d->regs.program_region.Address()};
    const bool native = maxwell3d->GetNativeMacroEngine().native_turing;
    const bool mesh{native && maxwell3d->regs.IsMeshEnabled()};
    for (size_t index = 0; index < Tegra::Engines::Maxwell3D::Regs::MaxShaderProgram; ++index) {
        const auto program{static_cast<Tegra::Engines::Maxwell3D::Regs::ShaderType>(index)};
        if (!maxwell3d->regs.IsShaderConfigEnabled(index) ||
            (program == Tegra::Engines::Maxwell3D::Regs::ShaderType::Pixel &&
             !maxwell3d->regs.rasterize_enable) ||
            (mesh && program == Tegra::Engines::Maxwell3D::Regs::ShaderType::Geometry)) {
            continue;
        }
        const auto& shader_config{maxwell3d->regs.pipelines[index]};
        const GPUVAddr shader_addr{native
            ? (static_cast<u64>(shader_config.reserved[0] & 0xff) << 32) | shader_config.reserved[1]
            : base_addr + shader_config.offset};
        const std::optional<VAddr> cpu_shader_addr{gpu_memory->GpuToCpuAddress(shader_addr)};
        if (!cpu_shader_addr) {
            return false;
        }
        if (TryGet(*cpu_shader_addr)) {
            continue;
        }
        if ((native && IsRejected(*cpu_shader_addr)) || PrepFailed(*cpu_shader_addr)) {
            return false;
        }
        const u32 start_address{native ? 0 : shader_config.offset};
        const GPUVAddr program_base{native ? shader_addr : base_addr};
        const GPUVAddr program_start{program_base + start_address};
        if (GpuRangeBusy(program_start, ProgramWindow) || MeshHeaderBusy()) {
            VideoCommon::Nx2Perf::Add(Counter::PrepSigDroppedProgramBusy);
            return false;
        }
        // Reads that meet pending direct GPU writes don't wait: they note it, and the info made
        // from them is dropped.
        std::pair<std::shared_ptr<ShaderInfo>, size_t> made;
        bool deferred = false;
        bool failed = false;
        {
            Common::Nx2Direct::ReaderSiteScope site{3};
            const bool outer = std::exchange(Common::Nx2Direct::t_read_deferred, false);
            try {
                GraphicsEnvironment env{*maxwell3d, *gpu_memory, program, program_base,
                                        start_address};
                made = BuildShaderInfo(env);
            } catch (const Shader::Exception&) {
                failed = true;
            }
            deferred = std::exchange(Common::Nx2Direct::t_read_deferred, outer);
        }
        if (deferred) {
            // Also a failure made from such bytes: not remembered.
            VideoCommon::Nx2Perf::Add(Counter::PrepSigDroppedNotReady);
            return false;
        }
        if (failed) {
            NotePrepFailed(*cpu_shader_addr);
            return false;
        }
        // The capture can read past the window (a native program up to 64Ki instructions).
        if (made.second > ProgramWindow && GpuRangeBusy(program_start, made.second)) {
            VideoCommon::Nx2Perf::Add(Counter::PrepSigDroppedProgramBusy);
            return false;
        }
        Register(std::move(made.first), *cpu_shader_addr, made.second);
        VideoCommon::Nx2Perf::Add(Counter::PrepSigDroppedProgramMade);
    }
    return true;
}

bool ShaderCache::PrepFailed(VAddr addr) {
    if (!prep_failed_any.load(std::memory_order_relaxed)) {
        return false;
    }
    std::scoped_lock lock{rejected_mutex};
    return prep_failed_programs.contains(addr);
}

void ShaderCache::NotePrepFailed(VAddr addr) {
    std::scoped_lock lock{rejected_mutex};
    prep_failed_programs.insert(addr);
    inval_rejected_pages.Mark(addr, 1);
    prep_failed_any.store(true, std::memory_order_relaxed);
}

} // namespace VideoCommon
