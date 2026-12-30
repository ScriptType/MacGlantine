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
#include "common/scope_exit.h"
#include "video_core/nx2_book_door.h"
#include "video_core/nx2_coh_book_feed.h"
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
#include "video_core/nx2_entry_check.h"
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

/// The deny list below was checked against these opcodes: a new one may write memory.
constexpr size_t MaxwellOpcodes = 0
#define INST(name, cute, encode) +1
#include "shader_recompiler/frontend/maxwell/maxwell.inc"
#undef INST
    ;
static_assert(MaxwellOpcodes == 282, "new Maxwell opcodes: classify them in ProveStoreFree");

/// 0 when proven, else the reason (1 a store, 2 control flow, 3 decode).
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
        return 3;
    }
    // A native program's computed branches (BRX) go to native addresses, which the environment
    // translates through the program's address map (Ampere::NativeProgramAddress; an address
    // outside it fails the translation). Every map entry inside the scanned code: any target is.
    const bool native_map{Shader::Ampere::HasNativeAddressMap(words.code)};
    u32 max_target{}; // the highest branch target (trailing NOPs must not be reachable)
    bool brx{};
    u32 last_pc{};
    bool ends{}; // the last instruction (NOPs aside) ends the flow: nothing falls off the end
    for (u32 pc = words.begin; pc < words.end; pc += sizeof(u64)) {
        if (pc % 32 == 0) {
            continue; // scheduling word
        }
        const Shader::Maxwell::Instruction inst{words.code[(pc - words.base) / sizeof(u64)]};
        const std::optional<Opcode> opcode{Shader::Maxwell::TryDecode(inst.raw)};
        if (!opcode) {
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
            return 1;
        case Opcode::BRX:
            if (native_map) {
                brx = true;
                break;
            }
            return 2;
        case Opcode::JMX:
        case Opcode::JMP:
        case Opcode::JCAL:
        case Opcode::PRET:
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
            return 2;
        }
        const size_t start{code.size() - static_cast<size_t>(count) - 2};
        for (size_t i = start; i < start + count; ++i) {
            if (code[i] > 0xffffffffULL || !inside(static_cast<u32>(code[i]))) {
                return 2;
            }
            max_target = std::max(max_target, static_cast<u32>(code[i]));
        }
    }
    // Trailing NOPs after the last (flow-ending) instruction: unreachable, or flow could fall
    // off the end through them.
    if (!ends || max_target > last_pc) {
        return 2;
    }
    return 0;
}
} // namespace

namespace {
/// Only counted: the program goes because the book's view of it is stale, not because somebody named its memory.
struct ByTheBook {
    static inline thread_local bool now = false;
    ByTheBook() noexcept { now = true; }
    ~ByTheBook() { now = false; }
};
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

void ShaderCache::OnCacheInvalidation(VAddr addr, size_t size) {
    std::scoped_lock lock{invalidation_mutex};
    InvalidatePagesInRegion(addr, size);
    kept_programs.Forget(addr, size); // (the memory leaves, or other memory comes)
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

static bool ProgramStillCurrent(const ShaderInfo& info) noexcept {
    // Invalidation marks the token before leaving the book. A stage may still own the info.
    return CohBook::Feed::ProgramCurrent(reinterpret_cast<u64>(&info), false, &info.book_view) &&
           (!info.token || !info.token->removed.load(std::memory_order_acquire));
}

bool ShaderCache::RefreshStages(std::array<u64, 6>& unique_hashes) try {
    auto& dirty{maxwell3d->dirty.flags};
    if (!dirty[VideoCommon::Dirty::Shaders] && !shaders_removed.load(std::memory_order_relaxed)) {
        if (last_shaders_valid && stages_mapping_gen == gpu_memory->MappingGeneration() &&
            !maxwell3d->regs.IsMeshEnabled() && std::ranges::all_of(shader_infos, [](const auto& info) {
                return !info || ProgramStillCurrent(*info);
            }))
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
    // Both GraphicsEnvironment and MeshStateHash read the geometry slot.
    std::optional<VAddr> mesh_header;
    SCOPE_EXIT {
        if (mesh_header) {
            device_memory.UpdatePagesCachedCount(*mesh_header, sizeof(Shader::ProgramHeader), -1);
#ifdef NX2_COH_DIAG
            ++count_reads_ended;
#endif
        }
    };
    using Slot = Tegra::Engines::Maxwell3D::Regs::ShaderType;
    if (mesh && maxwell3d->regs.IsShaderConfigEnabled(Slot::Geometry)) {
        const auto& geometry = maxwell3d->regs.pipelines[static_cast<size_t>(Slot::Geometry)];
        const GPUVAddr address = (static_cast<u64>(geometry.reserved[0] & 0xff) << 32) | geometry.reserved[1];
        mesh_header = gpu_memory->GpuToCpuAddress(address);
        if (!mesh_header) return last_shaders_valid = false;
#ifdef NX2_COH_DIAG
        ++count_reads_started;
#endif
        device_memory.UpdatePagesCachedCount(*mesh_header, sizeof(Shader::ProgramHeader), 1);
        if (!CohBook::Feed::MemoryHas(*mesh_header, *mesh_header + sizeof(Shader::ProgramHeader))) {
            CohBook::Feed::CountProgram(CohBook::Feed::ProgramEvent::Mesh, *mesh_header, sizeof(Shader::ProgramHeader));
            CohBook::Feed::CountProgram(CohBook::Feed::ProgramEvent::Dropped, *mesh_header, sizeof(Shader::ProgramHeader));
            return last_shaders_valid = false;
        }
    }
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
        const KeptPrograms::Key key{shader_addr, static_cast<u32>(index) | (mesh ? KeptPrograms::MeshSlot : 0)};
        if (!shader_info && Refused(*cpu_shader_addr, key)) { // (said in the log when it was read; no throw at every draw)
            NoteGraphicsRejected(shader_addr);
            maxwell3d->GetNativeMacroEngine().native_execution_failed = true;
            return last_shaders_valid = false;
        }
        if (!shader_info) {
            const u32 start_address{native ? 0 : shader_config.offset};
            try {
                // Native programs are lowered while the environment is built (once: the
                // ShaderInfo keeps the result for the pipeline's environments).
                shader_info = ReadBookProgram(*cpu_shader_addr, key, [&] {
                    return GraphicsEnvironment{*maxwell3d, *gpu_memory, program, native ? shader_addr : base_addr, start_address};
                });
                if (!shader_info) return last_shaders_valid = false;
            } catch (const Shader::Exception&) {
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
    // MeshStateHash reads the primitive header from memory: only where memory has it, as RefreshStages asks.
    if (mesh && MeshHeaderBusy()) {
        CohBook::Feed::CountProgram(CohBook::Feed::ProgramEvent::PrepMesh, 0, 0);
        return false;
    }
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
    const KeptPrograms::Key key{qmd.program_start == 0 ? shader_addr : 0, KeptPrograms::Compute};
    if (const auto refused = Refused(*cpu_shader_addr, key)) std::rethrow_exception(refused);
    compute_info = ReadBookProgram(*cpu_shader_addr, key, [&] {
        return ComputeEnvironment{*kepler_compute, *gpu_memory, program_base, qmd.program_start};
    });
    return compute_info.get();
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
    if (it->second->data->refused || !ProgramStillCurrent(*it->second->data)) return nullptr;
    return it->second->data;
}

std::exception_ptr ShaderCache::Refused(VAddr addr, const KeptPrograms::Key& key) const {
    std::shared_ptr<const ShaderInfo> info;
    {
        std::scoped_lock lock{lookup_mutex};
        if (const auto it = lookup_cache.find(addr); it != lookup_cache.end()) info = it->second->data;
    }
    // The book watches [addr, addr + size): all that was read, while the GPU still has the program there in one piece.
    return info && info->refused && info->refused_for == key && ProgramStillCurrent(*info) &&
                   gpu_memory->IsContinuousRange(key.code, info->size_bytes) ? info->refused : nullptr;
}

template <class Environment>
std::shared_ptr<const ShaderInfo> ShaderCache::ReadBookProgram(VAddr addr, const KeptPrograms::Key& key, Environment make) {
    // A previous entry at this address failed the book lookup. Use the cache's
    // normal removal, including tokens and page counts, before replacing it.
    {
        const ByTheBook by_the_book;
        InvalidateRegion(addr, 1);
    }
    if (auto kept = TakeKept(addr, key)) return kept;
    constexpr size_t header = sizeof(Shader::ProgramHeader);
#ifdef NX2_COH_DIAG
    ++count_reads_started;
    SCOPE_EXIT { ++count_reads_ended; };
#endif
    device_memory.UpdatePagesCachedCount(addr, header, 1);
    SCOPE_EXIT { device_memory.UpdatePagesCachedCount(addr, header, -1); };
    using Event = CohBook::Feed::ProgramEvent;
    const auto count = [addr](Event event, size_t size) { CohBook::Feed::CountProgram(event, addr, size); };
    // A refusal is a reading like any other: read again behind the book's watch, then kept. Not where the watch would miss a part of it.
    const u64 mapping = gpu_memory->MappingGeneration();
    const auto build = [&]() -> std::pair<std::shared_ptr<ShaderInfo>, size_t> {
        try {
            auto env = make();
            return BuildShaderInfo(env);
        } catch (const NativeProgramRefused& refusal) {
            const size_t size = refusal.source_size;
            if (!size || !key.code || gpu_memory->GpuToCpuAddress(key.code) != addr || !gpu_memory->IsContinuousRange(key.code, size)) throw;
            auto info = std::make_shared<ShaderInfo>();
            info->size_bytes = size;
            info->refused = std::current_exception();
            info->refused_for = key;
            return {std::move(info), size};
        }
    };
    for (unsigned attempt = 0; attempt < 2; ++attempt) {
        // The environment's normal ReadBlock fetches GPU-written code through the book's
        // download tickets. Refusing before that read strands a GPU-only header forever.
        const bool fetch = !CohBook::Feed::MemoryHas(addr, addr + header);
        if (fetch) count(Event::Header, header);
        auto [info, size] = build();
        if (!size) {
            count(Event::Size, header);
            break;
        }
        const u64 handle = reinterpret_cast<u64>(info.get());
        device_memory.UpdatePagesCachedCount(addr, size, 1);
        bool keep = false;
        SCOPE_EXIT {
            if (!keep) {
                CohBook::Feed::Left(handle);
                device_memory.UpdatePagesCachedCount(addr, size, -1);
            }
        };
        if (!CohBook::Feed::MemoryHas(addr, addr + size)) {
            count(Event::Missing, size);
            continue;
        }
        if (fetch) count(Event::Fetched, size);
        CohBook::Feed::Entered(CohBook::Feed::What::Shader, handle, addr, addr + size);
        if (!CohBook::Feed::ProgramCurrent(handle, true)) {
            count(Event::Before, size);
            continue;
        }
        auto [read, bytes] = build();
        if (bytes != size || read->unique_hash != info->unique_hash) {
            count(bytes != size ? Event::Size : Event::Hash, size);
            continue;
        }
        // Read twice with one result: its bytes are kept too. They are what was lowered, for the question below stands behind both.
        std::vector<u8> bytes_now;
        if (read->lowered_native && key.code != 0 && kept_programs.Again(addr, key, read->unique_hash)) {
            bytes_now.resize(size);
            gpu_memory->ReadBlock(key.code, bytes_now.data(), size);
        }
        if (!CohBook::Feed::ProgramCurrent(handle)) {
            count(Event::After, size);
            continue;
        }
        // A reader that must not wait (PrepMakeStages) met a window write the chip has still to make: memory has the place, not yet the bytes.
        if (Common::Nx2Direct::t_reader_site == 3 && Common::Nx2Direct::t_read_deferred) return nullptr;
        // (PrepMakeStages remembers it its own way: the draw reads it once more and says why in the log)
        if (read->refused && (Common::Nx2Direct::t_reader_site == 3 || gpu_memory->MappingGeneration() != mapping)) std::rethrow_exception(read->refused);
        *info = std::move(*read);
        info->book_view = CohBook::Feed::ViewOf(handle);
        keep = Register(info, addr, size);
        if (keep) {
            if (info->refused) std::rethrow_exception(info->refused); // (the first time: the caller says it in the log)
            if (!bytes_now.empty()) {
                const size_t weight = size + info->lowered_native->code.size() * sizeof(u64);
                kept_programs.Keep(addr, {key, info->unique_hash, info->size_bytes, info->lowered_native, info->store_free, std::move(bytes_now), weight});
                if constexpr (CohBook::Counting) CohBook::Feed::CountProgram(CohBook::Feed::ProgramEvent::KeptHeld, kept_programs.Held(), 0);
            }
            return info;
        }
        count(Event::Register, size);
    }
    count(Event::Dropped, header);
    return nullptr;
}

std::shared_ptr<const ShaderInfo> ShaderCache::TakeKept(VAddr addr, const KeptPrograms::Key& key) {
    const auto kept = key.code != 0 ? kept_programs.Find(addr, key) : nullptr;
    if (!kept) return nullptr;
    const size_t size = kept->bytes.size();
    using Event = CohBook::Feed::ProgramEvent;
    // A version of its own, as every program that is read: a new entry in the book, a new token (Register). Only the result is the old one.
    auto info = std::make_shared<ShaderInfo>();
    info->unique_hash = kept->hash;
    info->size_bytes = kept->size_bytes;
    info->lowered_native = kept->lowered;
    info->store_free = kept->store_free;
    const u64 handle = reinterpret_cast<u64>(info.get());
    device_memory.UpdatePagesCachedCount(addr, size, 1); // (closed: every store from here on is heard)
    bool keep = false;
    SCOPE_EXIT {
        if (!keep) {
            CohBook::Feed::Left(handle);
            device_memory.UpdatePagesCachedCount(addr, size, -1);
        }
    };
    const bool same = KeptPrograms::Use(
        [&] {
            if (!gpu_memory->IsFullyMappedRange(key.code, size) || !CohBook::Feed::MemoryHas(addr, addr + size)) return false;
            CohBook::Feed::Entered(CohBook::Feed::What::Shader, handle, addr, addr + size);
            return CohBook::Feed::ProgramCurrent(handle, true);
        },
        [&] {
            static thread_local std::vector<u8> now;
            now.resize(size);
            gpu_memory->ReadBlock(key.code, now.data(), size);
            return std::memcmp(now.data(), kept->bytes.data(), size) == 0;
        },
        [&] { return CohBook::Feed::ProgramCurrent(handle) && !(Common::Nx2Direct::t_reader_site == 3 && Common::Nx2Direct::t_read_deferred); });
    if (same) {
        info->book_view = CohBook::Feed::ViewOf(handle);
        keep = Register(info, addr, size);
    }
    CohBook::Feed::CountProgram(keep ? Event::Kept : Event::KeptOther, addr, size);
    return keep ? info : nullptr;
}

bool ShaderCache::Register(std::shared_ptr<ShaderInfo> data, VAddr addr, size_t size) {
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
        return false;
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

    return true;
}

#ifdef NX2_COH_DIAG
bool ShaderCache::SampleCounts(VAddr page, u32& shaders, u32& device) {
    std::unique_lock lock{invalidation_mutex, std::try_to_lock};
    if (!lock) return false;
    // Registration and removal hold this lock, temporary reads do not. Even a
    // read that starts and ends inside our sample must invalidate it.
    const u64 ended = count_reads_ended.load();
    const auto it = invalidation_cache.find(page >> YUZU_PAGEBITS);
    shaders = it == invalidation_cache.end() ? 0 : static_cast<u32>(std::ranges::count_if(it->second, [page](const Entry* entry) {
        return entry->is_memory_marked && entry->Overlaps(page, page + Core::DEVICE_PAGESIZE);
    }));
    device = device_memory.CountOf(page);
    return ended == count_reads_started.load();
}
#endif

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
        return std::ranges::any_of(prep_failed_programs, on_page);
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
        if constexpr (CohBook::Counting) {
            using Event = CohBook::Feed::ProgramEvent;
            const bool pages = addr % Core::DEVICE_PAGESIZE == 0 && addr_end % Core::DEVICE_PAGESIZE == 0;
            CohBook::Feed::CountProgram(ByTheBook::now ? Event::GoneByBook : pages ? Event::GoneByPage : Event::GoneByStore, entry->addr_start, 0);
        }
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
    CohBook::Feed::Left(reinterpret_cast<u64>(entry->data.get()));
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

std::pair<std::shared_ptr<ShaderInfo>, size_t> ShaderCache::BuildShaderInfo(
    GenericEnvironment& env) {
    auto info = std::make_shared<ShaderInfo>();
    if (const std::optional<u64> cached_hash{env.Analyze()}) {
        info->unique_hash = *cached_hash;
        info->size_bytes = env.CachedSizeBytes();
        // Legacy programs: the range Analyze found; native ones: the lowered instructions.
        if (const auto words{env.AnalyzedInstructions()};
            words) {
            info->store_free = ProveStoreFree(*words) == 0;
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
    const GPUVAddr header{(static_cast<u64>(geometry.reserved[0] & 0xff) << 32) | geometry.reserved[1]};
    const std::optional<VAddr> at{gpu_memory->GpuToCpuAddress(header)};
    if (!at || !CohBook::Feed::MemoryHas(*at, *at + sizeof(Shader::ProgramHeader))) return true;
    return GpuRangeBusy(header, sizeof(Shader::ProgramHeader));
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
        const KeptPrograms::Key key{shader_addr, static_cast<u32>(index) | (mesh ? KeptPrograms::MeshSlot : 0)};
        if (PrepFailed(*cpu_shader_addr) || Refused(*cpu_shader_addr, key)) {
            return false;
        }
        const u32 start_address{native ? 0 : shader_config.offset};
        const GPUVAddr program_base{native ? shader_addr : base_addr};
        const GPUVAddr program_start{program_base + start_address};
        if (GpuRangeBusy(program_start, ProgramWindow) || MeshHeaderBusy()) {
            CohBook::Feed::CountProgram(CohBook::Feed::ProgramEvent::PrepBusy, *cpu_shader_addr, 0);
            return false;
        }
        // Every caller is the recorder. The reader enters the program in the book, reads it again and asks again; a dropped draw waits for nothing.
        using Event = CohBook::Feed::ProgramEvent;
        Event how = Event::PrepBusy;
        if (CohBook::Feed::MemoryHas(*cpu_shader_addr, *cpu_shader_addr + ProgramWindow)) {
            Common::Nx2Direct::ReaderSiteScope site{3};
            const bool outer = std::exchange(Common::Nx2Direct::t_read_deferred, false);
            bool failed = false;
            try {
                if (ReadBookProgram(*cpu_shader_addr, key, [&] {
                        return GraphicsEnvironment{*maxwell3d, *gpu_memory, program, program_base, start_address};
                    })) how = Event::PrepMade;
            } catch (const Shader::Exception&) {
                failed = true;
            }
            // (a failure made from bytes still to come is not remembered)
            if (std::exchange(Common::Nx2Direct::t_read_deferred, outer)) how = Event::PrepLate;
            else if (failed) NotePrepFailed(*cpu_shader_addr);
        }
        CohBook::Feed::CountProgram(how, *cpu_shader_addr, 0);
        if (how != Event::PrepMade) return false;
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
