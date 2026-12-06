// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2020 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <array>
#include <atomic>
#include <exception>
#include <memory>
#include <mutex>
#include <span>
#include "common/container/unordered_map.h"
#include <utility>
#include <unordered_set>
#include <vector>

#include "common/common_types.h"
#include <ranges>
#include "video_core/control/channel_state_cache.h"
#include "video_core/draw_prep.h"
#include "video_core/host1x/gpu_device_memory_manager.h"
#include "video_core/nx2_inval_skip.h"
#include "video_core/rasterizer_interface.h"
#include "video_core/shader_environment.h"

namespace Tegra {
class MemoryManager;
}

namespace Tegra::Control {
struct ChannelState;
}

namespace VideoCommon {

class GenericEnvironment;

struct ShaderInfo {
    u64 unique_hash{};
    size_t size_bytes{};
    /// Lowered code of a native program, reused when its pipelines are built.
    std::shared_ptr<const LoweredNativeCode> lowered_native;
    /// Draw prep: every instruction decodes, none stores to global, generic or surface memory
    /// (local, shared and attribute stores are allowed) and the control flow stays inside the
    /// scanned code. False when unproven (fail-closed).
    bool store_free{};
    /// Why not (prep counters): 0 proven, 1 a store, 2 control flow, 3 decode, 4 not scanned.
    u8 store_proof{4};
    /// Draw prep: set when its entry is marked for removal (Register makes it).
    std::shared_ptr<ProgramToken> token;
};

/// What task and mesh programs are translated with besides their code: SET_MESH_SHADER_A,
/// SET_MESH_SHADER_B and SET_MESH_INIT_SHADER, then the header of the pass-through geometry
/// program bound with them (zero without one).
using MeshState = std::array<u32, 3 + 20>;
/// The value a task or mesh program's hash is combined with in a pipeline key. Never 0.
[[nodiscard]] u64 HashMeshState(const MeshState& state);

class ShaderCache : public VideoCommon::ChannelSetupCaches<VideoCommon::ChannelInfo> {
    static constexpr u64 YUZU_PAGEBITS = 14;
    static constexpr u64 YUZU_PAGESIZE = u64(1) << YUZU_PAGEBITS;

    static constexpr size_t NUM_PROGRAMS = 6;

    struct Entry {
        VAddr addr_start;
        VAddr addr_end;
        std::shared_ptr<const ShaderInfo> data;

        bool is_memory_marked = true;

        bool Overlaps(VAddr start, VAddr end) const noexcept {
            return start < addr_end && addr_start < end;
        }
    };

public:
    /// @brief Removes shaders inside a given region
    /// @note Checks for ranges
    /// @param addr Start address of the invalidation
    /// @param size Number of bytes of the invalidation
    void InvalidateRegion(VAddr addr, size_t size);

    /// InvalidateRegion for each range, under one lock.
    void InvalidateRegions(std::span<const std::pair<VAddr, std::size_t>> ranges);

    /// EDEN_NX2_INVAL_SKIP=verify: InvalidateRegions of one range, counting the entries, rejected
    /// and prep-failed programs it hit.
    u64 InvalidateRegionCounted(VAddr addr, size_t size);

    /// @brief Unmarks a memory region as cached and marks it for removal
    /// @param addr Start address of the CPU write operation
    /// @param size Number of bytes of the CPU write operation
    void OnCacheInvalidation(VAddr addr, size_t size);

    /// @brief Flushes delayed removal operations
    void SyncGuestHost();

    /// Draw prep tripwire: whether every program of the current stages (RefreshStages), or the
    /// compute program, has a store-free proof.
    [[nodiscard]] bool StagesStoreFree() const;
    [[nodiscard]] bool ComputeStoreFree() const;

    /// Draw prep: the programs of the current stages (RefreshStages) or the compute program
    /// (ComputeShader), and the mapping generation read before they were looked up.
    [[nodiscard]] VideoCommon::PrepProgramDeps PrepStageDeps(u64& mapping_gen);
    [[nodiscard]] VideoCommon::PrepProgramDeps PrepComputeDeps(u64& mapping_gen) const;

protected:
    struct GraphicsEnvironments {
        std::array<GraphicsEnvironment, NUM_PROGRAMS> envs;
        std::array<Shader::Environment*, NUM_PROGRAMS> env_ptrs{};

        std::span<Shader::Environment* const> Span() const noexcept {
            return std::span(env_ptrs.begin(), std::ranges::find(env_ptrs, nullptr));
        }
    };

    explicit ShaderCache(Tegra::MaxwellDeviceMemoryManager& device_memory);

    /// @brief Update the hashes and information of shader stages
    /// @param unique_hashes Shader hashes to store into when a stage is enabled
    /// @return True no success, false on error
    bool RefreshStages(std::array<u64, NUM_PROGRAMS>& unique_hashes);

    /// The stages' hashes as RefreshStages would make them, from programs already in the cache
    /// only: nothing is translated, rejected or remembered (draw prep, a dropped draw). False:
    /// a stage's program is not in the cache. `infos` (if set): the programs found.
    bool LookupStages(std::array<u64, NUM_PROGRAMS>& unique_hashes,
                      std::array<std::shared_ptr<const ShaderInfo>, NUM_PROGRAMS>* infos =
                          nullptr) const;

    /// @brief Returns information about the current compute shader
    /// @return Pointer to a valid shader, nullptr on error
    const ShaderInfo* ComputeShader();

    /// Draw prep: `programs` (indexed by stage, as LookupStages or RefreshStages set them) with
    /// the GPU addresses the current registers give them.
    VideoCommon::PrepProgramDeps PrepDeps(
        const std::array<std::shared_ptr<const ShaderInfo>, NUM_PROGRAMS>& programs) const;

    /// Draw prep, a dropped draw (back): makes and registers the infos of the stages' programs
    /// that are not in the cache, as RefreshStages would (nothing else of its state changes),
    /// only where that reads nothing a pending GPU write or a cache flush holds (else retried
    /// at a later draw). True when every stage's program is in the cache now.
    bool PrepMakeStages();

    /// Whether reading [gpu_addr, +size) would flush a cache or wait for pending GPU writes
    /// the rasterizer knows (its flush query, made page by page; nothing waits).
    bool GpuRangeBusy(GPUVAddr gpu_addr, u64 size) const;
    /// GpuRangeBusy for the mesh primitive header a mesh program's environment reads.
    bool MeshHeaderBusy() const;

    /// @brief Collect the current graphics environments
    /// `infos`: the programs (LookupStages), else the ones RefreshStages found.
    void GetGraphicsEnvironments(
        GraphicsEnvironments& result, const std::array<u64, NUM_PROGRAMS>& unique_hashes,
        const std::array<std::shared_ptr<const ShaderInfo>, NUM_PROGRAMS>* infos = nullptr);

    /// Shared with the cache entries: a vCPU thread can invalidate a program (and drop its entry)
    /// while the GPU thread still builds a pipeline from it.
    std::array<std::shared_ptr<const ShaderInfo>, NUM_PROGRAMS> shader_infos{};
    bool last_shaders_valid = false;
    /// Set when programs were removed (their guest code was written): the stages are looked up
    /// again at the next draw even if no shader register changed, so a program rewritten in
    /// place is captured again instead of drawn with its old code.
    std::atomic<bool> shaders_removed{false};
    /// How often RefreshStages looked the stages up again after a removal (GPU thread only).
    u64 stage_removals_seen = 0;
    /// Draw prep: the mapping generation read before RefreshStages' lookups.
    u64 stages_mapping_gen = 0;

    Tegra::MaxwellDeviceMemoryManager& device_memory;

private:
    /// @brief Tries to obtain a cached shader starting in a given address
    /// @note Doesn't check for ranges, the given address has to be the start of the shader
    /// @param addr Start address of the shader, this doesn't cache for region
    /// @return Pointer to a valid shader, nullptr when nothing is found
    std::shared_ptr<const ShaderInfo> TryGet(VAddr addr) const;

    /// @brief Register in the cache a given entry
    /// @param data Shader to store in the cache
    /// @param addr Start address of the shader that will be registered
    /// @param size Size in bytes of the shader
    void Register(std::shared_ptr<ShaderInfo> data, VAddr addr, size_t size);

    /// @brief Invalidate pages in a given region; returns the entries, rejected and prep-failed
    /// programs it hit
    /// @pre invalidation_mutex is locked
    u64 InvalidatePagesInRegion(VAddr addr, size_t size);

    /// @brief Remove shaders marked for deletion
    /// @pre invalidation_mutex is locked
    void RemovePendingShaders();

    /// @brief Invalidates entries in a given range for the passed page
    /// @param entries         Vector of entries in the page, it will be modified on overlaps
    /// @param addr            Start address of the invalidation
    /// @param addr_end        Non-inclusive end address of the invalidation
    /// @pre invalidation_mutex is locked
    size_t InvalidatePageEntries(std::vector<Entry*>& entries, VAddr addr, VAddr addr_end);

    /// @brief Removes all references to an entry in the invalidation cache
    /// @param entry Entry to remove from the invalidation cache
    /// @pre invalidation_mutex is locked
    void RemoveEntryFromInvalidationCache(const Entry* entry);

    /// @brief Unmarks an entry from the rasterizer cache
    /// @param entry Entry to unmark from memory
    void UnmarkMemory(Entry* entry);

    /// @brief Creates a new entry in the lookup cache and returns its pointer (null: the
    /// address has one already, `data` is not kept)
    /// @pre lookup_mutex is locked
    Entry* NewEntry(VAddr addr, VAddr addr_end, std::shared_ptr<const ShaderInfo> data);

    /// @brief Create a new shader entry and register it
    std::shared_ptr<const ShaderInfo> MakeShaderInfo(GenericEnvironment& env, VAddr cpu_addr);
    /// MakeShaderInfo without the registration: the info and the bytes to register.
    std::pair<std::shared_ptr<ShaderInfo>, size_t> BuildShaderInfo(GenericEnvironment& env);

    /// Rethrows the error a native program at this address was rejected with, if any.
    void RethrowIfRejected(VAddr addr);
    /// Whether a native program at this address was rejected.
    bool IsRejected(VAddr addr);
    /// Remembers the exception being handled as this address's rejection.
    void RememberRejection(VAddr addr);
    /// Hash of the state task and mesh programs are translated with.
    u64 MeshStateHash() const;

    mutable std::mutex lookup_mutex;
    std::mutex invalidation_mutex;

    ::Common::unordered_map<u64, std::unique_ptr<Entry>> lookup_cache;
    ::Common::unordered_map<u64, std::vector<Entry*>> invalidation_cache;
    /// Bounds of the pages programs were ever registered in, under invalidation_mutex.
    u64 lowest_page = ~u64{0};
    u64 highest_page = 0;
    std::vector<Entry*> marked_for_removal;
    /// The program ComputeShader() returned last, kept alive while its pipeline is built.
    std::shared_ptr<const ShaderInfo> compute_info;
    /// Its GPU address, and the mapping generation read before its lookup (draw prep).
    GPUVAddr compute_addr{};
    u64 compute_mapping_gen{};
    /// Draw prep counters: the hashes of the programs last marked at an address, by address
    /// (under invalidation_mutex).
    ::Common::unordered_map<VAddr, u64> marked_hashes;

    /// Native programs the lowering rejected, by address, so each draw or dispatch rethrows the
    /// first error instead of lowering again; dropped when guest memory there is written.
    std::mutex rejected_mutex;
    ::Common::unordered_map<u64, std::exception_ptr> rejected_native;
    /// Bounds of every address ever rejected (never shrinks): a quick test for invalidations.
    std::atomic<VAddr> rejected_lowest{~VAddr{}};
    std::atomic<VAddr> rejected_highest{};
    /// PrepMakeStages: programs whose info could not be made, not tried again until guest
    /// memory there is written (under rejected_mutex).
    bool PrepFailed(VAddr addr);
    void NotePrepFailed(VAddr addr);
    std::unordered_set<VAddr> prep_failed_programs;
    std::atomic<bool> prep_failed_any{};

    /// EDEN_NX2_INVAL_SKIP: the 4 KiB pages invalidation_cache's entries cover (under
    /// invalidation_mutex) and the pages of rejected and prep-failed program addresses (under
    /// rejected_mutex).
    InvalSkip::PageFlags inval_entry_pages{InvalSkip::ShaderBit};
    InvalSkip::PageFlags inval_rejected_pages{InvalSkip::RejectedBit};
    /// After rejected or prep-failed addresses in [addr, addr + size) left: unflags their pages
    /// that hold no other one. @pre rejected_mutex is locked
    void InvalSkipUnmarkRejected(VAddr addr, size_t size);
};

} // namespace VideoCommon
