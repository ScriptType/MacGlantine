// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2021 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <array>
#include <bit>

#include <sirit/sirit.h>
#include "common/container/unordered_map.h"
#include "common/container/unordered_set.h"

#include "shader_recompiler/backend/bindings.h"
#include "shader_recompiler/frontend/ir/program.h"
#include "shader_recompiler/profile.h"
#include "shader_recompiler/runtime_info.h"
#include "shader_recompiler/shader_info.h"

namespace Shader::Backend::SPIRV {

using Sirit::Id;

class VectorTypes {
public:
    void Define(Sirit::Module& sirit_ctx, Id base_type, std::string_view name);

    [[nodiscard]] Id operator[](size_t size) const noexcept {
        return defs[size - 1];
    }

private:
    std::array<Id, 4> defs{};
};

struct TextureDefinition {
    Id id;
    Id sampled_type;
    Id pointer_type;
    Id image_type;
    u32 count;
    bool is_multisample;
    bool is_integer;
};

struct TextureBufferDefinition {
    Id id;
    u32 count;
};

struct ImageBufferDefinition {
    Id id;
    Id image_type;
    Id pointer_type;
    u32 count;
    bool is_integer;
    bool is_signed{};
};

struct ImageDefinition {
    Id id;
    Id image_type;
    Id pointer_type;
    u32 count;
    bool is_integer;
    bool is_signed{};
};

struct UniformDefinitions {
    Id U8{};
    Id S8{};
    Id U16{};
    Id S16{};
    Id U32{};
    Id F32{};
    Id U32x2{};
    Id U32x4{};

    constexpr static size_t NumElements(Id UniformDefinitions::*member_ptr) {
        if (member_ptr == &UniformDefinitions::U8) {
            return 1;
        }
        if (member_ptr == &UniformDefinitions::S8) {
            return 1;
        }
        if (member_ptr == &UniformDefinitions::U16) {
            return 1;
        }
        if (member_ptr == &UniformDefinitions::S16) {
            return 1;
        }
        if (member_ptr == &UniformDefinitions::U32) {
            return 1;
        }
        if (member_ptr == &UniformDefinitions::F32) {
            return 1;
        }
        if (member_ptr == &UniformDefinitions::U32x2) {
            return 2;
        }
        if (member_ptr == &UniformDefinitions::U32x4) {
            return 4;
        }
        ASSERT(false);
        return 1;
    }

    constexpr static bool IsFloat(Id UniformDefinitions::*member_ptr) {
        if (member_ptr == &UniformDefinitions::F32) {
            return true;
        }
        return false;
    }
};

struct StorageTypeDefinition {
    Id array{};
    Id element{};
};

struct StorageTypeDefinitions {
    StorageTypeDefinition U8{};
    StorageTypeDefinition S8{};
    StorageTypeDefinition U16{};
    StorageTypeDefinition S16{};
    StorageTypeDefinition U32{};
    StorageTypeDefinition U64{};
    StorageTypeDefinition F32{};
    StorageTypeDefinition U32x2{};
    StorageTypeDefinition U32x4{};
};

struct StorageDefinitions {
    Id U8{};
    Id S8{};
    Id U16{};
    Id S16{};
    Id U32{};
    Id F32{};
    Id U64{};
    Id U32x2{};
    Id U32x4{};
};

enum class InputGenericLoadOp {
    None,
    Bitcast,
    SToF,
    UToF,
};

struct InputGenericInfo {
    Id id;
    Id pointer_type;
    Id component_type;
    InputGenericLoadOp load_op;
};

struct GenericElementInfo {
    Id id{};
    u32 first_element{};
    u32 num_components{};
};

class EmitContext final : public Sirit::Module {
public:
    explicit EmitContext(const Profile& profile, const RuntimeInfo& runtime_info,
                         IR::Program& program, Bindings& binding);
    ~EmitContext();

    [[nodiscard]] Id Def(const IR::Value& value);
    /// Info::write_bound_check: atomic maximum of a storage write's end into its binding's word.
    void NoteStorageWrite(const IR::Value& binding, const IR::Value& offset, u32 bytes);
    /// EDEN_NX2_COH_WITNESS: a storage load of `bytes` at `offset` marks the candidate intervals
    /// of its binding it overlaps (coh_witness.h). Out of line and unconditional at its callers,
    /// which keep their shape; returns at once without the witness layout.
    [[gnu::noinline]] void NoteStorageRead(const IR::Value& binding, const IR::Value& offset,
                                           u32 bytes) noexcept;
    /// EDEN_NX2_COH_WITNESS, at the program's start (EmitPrologue): loads the intervals of
    /// every storage binding once. Out of line and noexcept; returns at once without the row.
    [[gnu::noinline]] void WitnessPrologue() noexcept;

    [[nodiscard]] Id BitOffset8(const IR::Value& offset);
    [[nodiscard]] Id BitOffset16(const IR::Value& offset);

    /// Word accesses of shared memory without the explicit workgroup layout (word index).
    [[nodiscard]] Id SharedLoadWord(Id index);
    void SharedStoreWord(Id index, Id value);
    [[nodiscard]] Id SharedCompareExchangeWord(Id index, Id value, Id comparator);
    /// Computes this workgroup's shared_spill_base, at the start of the program.
    void InitSharedSpillBase();

    Id Const(u32 value) {
        return CachedConstant(u32_constants, U32[1], value);
    }

    Id Const(u32 element_1, u32 element_2) {
        return ConstantComposite(U32[2], Const(element_1), Const(element_2));
    }

    Id Const(u32 element_1, u32 element_2, u32 element_3) {
        return ConstantComposite(U32[3], Const(element_1), Const(element_2), Const(element_3));
    }

    Id Const(u32 element_1, u32 element_2, u32 element_3, u32 element_4) {
        return ConstantComposite(U32[4], Const(element_1), Const(element_2), Const(element_3),
                                 Const(element_4));
    }

    Id SConst(s32 value) {
        return Constant(S32[1], value);
    }

    Id SConst(s32 element_1, s32 element_2) {
        return ConstantComposite(S32[2], SConst(element_1), SConst(element_2));
    }

    Id SConst(s32 element_1, s32 element_2, s32 element_3) {
        return ConstantComposite(S32[3], SConst(element_1), SConst(element_2), SConst(element_3));
    }

    Id SConst(s32 element_1, s32 element_2, s32 element_3, s32 element_4) {
        return ConstantComposite(S32[4], SConst(element_1), SConst(element_2), SConst(element_3),
                                 SConst(element_4));
    }

    Id Const(f32 value) {
        return CachedConstant(f32_constants, F32[1], value);
    }

    const Profile& profile;
    const RuntimeInfo& runtime_info;
    const bool requires_coherent_global_memory;
    const bool requires_coherent_image_memory;
    Stage stage{};

    Id void_id{};
    Id U1{};
    Id U8{};
    Id S8{};
    Id U16{};
    Id S16{};
    Id U64{};
    VectorTypes F32;
    VectorTypes U32;
    VectorTypes S32;
    VectorTypes F16;
    VectorTypes F64;

    Id true_value{};
    Id false_value{};
    Id u32_zero_value{};
    Id f32_zero_value{};

    UniformDefinitions uniform_types;
    StorageTypeDefinitions storage_types;

    Id private_u32{};

    Id shared_u8{};
    Id shared_u16{};
    Id shared_u32{};
    Id shared_u64{};
    Id shared_u32x2{};
    Id shared_u32x4{};

    Id input_f32{};
    Id input_u32{};
    Id input_s32{};

    Id output_f32{};
    Id output_u32{};

    Id image_buffer_type{};
    Id image_u32{};

    std::array<UniformDefinitions, Info::MAX_CBUFS> cbufs{};
    std::array<StorageDefinitions, Info::MAX_SSBOS> ssbos{};
    /// Info::storage_buffers_arrayed (Profile::route_loop): the storage buffer array variables
    /// (ssbos is unused) and the pointer types of their elements, per view.
    bool storage_arrays{};
    StorageDefinitions ssbo_arrays{};
    StorageDefinitions ssbo_element_pointers{};
    std::vector<TextureBufferDefinition> texture_buffers;
    std::vector<ImageBufferDefinition> image_buffers;
    std::vector<TextureDefinition> textures;
    std::vector<ImageDefinition> images;

    Id workgroup_id{};
    Id local_invocation_id{};
    Id invocation_id{};
    Id patch_vertices_in{};
    Id sample_id{};
    Id is_helper_invocation{};
    Id subgroup_local_invocation_id{};
    Id subgroup_mask_eq{};
    Id subgroup_mask_lt{};
    Id subgroup_mask_le{};
    Id subgroup_mask_gt{};
    Id subgroup_mask_ge{};
    Id instance_id{};
    Id instance_index{};
    Id base_instance{};
    Id vertex_id{};
    Id vertex_index{};
    Id draw_index{};
    Id base_vertex{};
    Id front_face{};
    Id point_coord{};
    Id tess_coord{};
    Id clip_distances{};
    Id layer{};
    Id viewport_index{};
    Id viewport_mask{};
    Id primitive_id{};

    Id fswzadd_lut_a{};
    Id fswzadd_lut_b{};

    Id indexed_load_func{};
    Id indexed_store_func{};

    Id rescaling_uniform_constant{};
    Id rescaling_push_constants{};
    Id rescaling_textures_type{};
    Id rescaling_images_type{};
    u32 rescaling_textures_member_index{};
    u32 rescaling_images_member_index{};
    u32 rescaling_downfactor_member_index{};
    u32 texture_rescaling_index{};
    u32 image_rescaling_index{};

    /// Storage buffer host bases: a member of rescaling_push_constants (StorageBufferBase).
    u32 storage_bases_member_index{};
    u32 storage_bases_first{~0U}; ///< Push constant word of storage buffer 0's base, ~0: none
    Id render_area_push_constant{};
    bool render_area_merged{}; ///< A member of rescaling_push_constants
    u32 render_are_member_index{};

    Id local_memory{};
    /// Words of local memory; the array has one spare word past them (DefineLocalMemory).
    u32 local_memory_words{};

    bool uses_explicit_workgroup_layout{};
    Id shared_memory_u8{};
    Id shared_memory_u16{};
    Id shared_memory_u32{};
    Id shared_memory_u64{};
    Id shared_memory_u32x2{};
    Id shared_memory_u32x4{};

    Id shared_memory_u32_type{};

    /// Shared memory spill (Info::shared_spill_stride): every shared word access goes through
    /// these functions of the word index, which pick workgroup memory or the spill buffer.
    enum class SpillAtomic : u32 { IAdd, SMin, UMin, SMax, UMax, And, Or, Xor, Exchange, Count };
    bool shared_spill{};
    /// Extra memory semantics of EmitBarrier: UniformMemory/ImageMemory when the program
    /// writes storage buffers/global memory/images.
    u32 barrier_extra_semantics{};
    u32 shared_spill_split{};  ///< Info::shared_spill_split
    u32 shared_spill_stride{}; ///< Info::shared_spill_stride
    Id num_workgroups{};
    Id shared_spill_type{}; ///< Block struct of a u32 runtime array
    Id shared_spill_u32{};  ///< StorageBuffer u32 pointer
    Id shared_spill_buffer{};
    Id shared_spill_base{}; ///< Private u32: buffer word of shared word 0 for this workgroup
    Id shared_spill_load{};             ///< (index) -> u32
    Id shared_spill_store{};            ///< (index, value)
    Id shared_spill_compare_exchange{}; ///< (index, value, comparator) -> u32
    /// (index, value) -> u32
    std::array<Id, static_cast<size_t>(SpillAtomic::Count)> shared_spill_atomics{};

    Id shared_store_u8_func{};
    Id shared_store_u16_func{};
    Id increment_cas_shared{};
    Id increment_cas_ssbo{};
    Id decrement_cas_shared{};
    Id decrement_cas_ssbo{};
    Id f32_add_cas{};
    /// Profile::native_f32_add in effect: StorageAtomicAddF32 emits OpAtomicFAddEXT (as
    /// OpAtomicFMinEXT, RewriteOpcodes) on the F32 view, except at subgroup_cas_sites; the count
    /// of sites emitted so.
    bool native_f32_add{};
    u32 atomic_native_f32_add{};
    Id f16x2_add_cas{};
    Id f16x2_min_cas{};
    Id f16x2_max_cas{};
    Id f32x2_add_cas{};
    Id f32x2_min_cas{};
    Id f32x2_max_cas{};
    /// Profile::atomic_subgroup: (index, value, ssbo) -> void wrappers of the float CAS loops
    /// above, by the loop's id; the count of calls emitted through them and their opcodes.
    std::vector<std::pair<u32, Id>> subgroup_cas;
    /// The StorageAtomicAddF32 sites that call the wrapper (executed by every thread, word index
    /// uniform by construction) and the count of those left on the plain loop, of which inside an
    /// If or Loop (depth) and not uniform (uniform; a site may fail both).
    std::vector<const IR::Inst*> subgroup_cas_sites;
    u32 atomic_subgroup_rejected{};
    u32 atomic_subgroup_rejected_depth{};
    u32 atomic_subgroup_rejected_uniform{};
    u32 atomic_subgroup_converted{};
    std::vector<IR::Opcode> atomic_subgroup_variants;

    Id write_storage_cas_loop_func{};

    Id load_global_func_u32{};
    Id load_global_func_u32x2{};
    Id load_global_func_u32x4{};
    Id write_global_func_u32{};
    Id write_global_func_u32x2{};
    Id write_global_func_u32x4{};
    /// 32-bit global atomics on untracked addresses, routed to the storage buffer holding them.
    enum class GlobalAtomic : size_t {
        IAdd, SMin, UMin, SMax, UMax, Inc, Dec, And, Or, Xor, Exchange, AddF32, Count,
    };
    std::array<Id, static_cast<size_t>(GlobalAtomic::Count)> global_atomic_funcs{};
    Id atomic_cas_global_func_u32{};

    bool need_input_position_indirect{};
    Id input_position{};
    std::array<InputGenericInfo, 32> input_generics{};

    Id output_point_size{};
    Id output_position{};
    std::array<std::array<GenericElementInfo, 4>, 32> output_generics{};

    Id output_tess_level_outer{};
    Id output_tess_level_inner{};
    std::array<Id, 30> patches{};

    std::array<Id, 8> frag_color{};
    Id sample_mask{};
    Id frag_depth{};

    std::array<Id, 2> software_matrix_functions{};
    std::vector<Id> interfaces;
    std::vector<std::pair<u32, spv::Op>> opcode_rewrites;
    /// Result ids of OpIAdd stand-ins rewritten to OpArrayLength of the U32 storage buffer view
    /// after assembly (Sirit cannot emit it; emit_spirv.cpp PatchArrayLengths).
    std::vector<u32> array_length_ids;

    // Task and mesh programs. Their stage buffer: the task's output region is the task payload
    // (the mesh stage's input region); the mesh output regions live in workgroup memory until
    // the epilogue copies them to the outputs. The two mesh instructions Sirit lacks are emitted
    // as OpStore markers with these operands and replaced after assembly (PatchMeshInstructions).
    struct MeshLineTarget {
        Id variable;    ///< arrayed output
        u32 element;    ///< vector element, or ~0 for a scalar output
        bool is_float;  ///< bitcast the stage buffer word to F32
    };
    Id mesh_payload{};
    Id mesh_payload_u32{};  ///< pointer type to one payload word
    Id mesh_attributes{};
    Id mesh_map{};
    Id mesh_primitive_count{};
    Id mesh_shared_u32{};   ///< pointer type to one workgroup word
    Id mesh_primitive_indices{};
    Id mesh_point_size{}; ///< PointSize output array of a mesh program, if any
    MeshInfo mesh_info{};
    u32 mesh_threads{};
    u32 mesh_attribute_words{};
    u32 mesh_map_bytes{};
    u32 mesh_primitive_base{}; ///< first word of the per-primitive groups
    std::vector<MeshLineTarget> mesh_vertex_targets;
    std::vector<MeshLineTarget> mesh_primitive_targets;
    std::array<Id, 2> mesh_outputs_marker{};
    std::array<Id, 4> mesh_tasks_marker{};
    Id mesh_trace_buffer{}; ///< Info::mesh_trace: u32 storage buffer (MESH_TRACE_BYTES)
    Id mesh_trace_u32{};    ///< pointer type to one of its words
    /// Info::write_bound_check: u32 storage buffer, a word per storage binding
    Id write_bound_check_buffer{};
    Id write_bound_check_u32{}; ///< pointer type to one of its words
    /// ... with the witness layout (coh_witness.h): the row's number of row bindings, and
    /// the row binding of this stage's binding 0
    bool coh_witness{};
    u32 witness_header{};
    u32 witness_first{};
    /// The storage bindings with a descriptor, and per binding its intervals' bounds (2 SLOTS
    /// words, as the ids' values), loaded once at the program's start (WitnessPrologue).
    /// Left uninitialised on purpose (no code in the constructor, whose shape is the
    /// profile's): read only below witness_bindings, after the prologue wrote them
    u32 witness_bindings{};
    std::array<u32, Info::MAX_SSBOS * 10> witness_bounds;

    Id load_const_func_u8{};
    Id load_const_func_u16{};
    Id load_const_func_u32{};
    Id load_const_func_f32{};
    Id load_const_func_u32x2{};
    Id load_const_func_u32x4{};

    // Sirit::Id doesn't play nice with *::set<>
    ::Common::unordered_set<u32> non_uniform_ids;

    bool uses_nonuniform_sampled_image{};
    bool uses_nonuniform_storage_image{};
    bool uses_nonuniform_uniform_texel_buffer{};
    bool uses_nonuniform_storage_texel_buffer{};

private:
    /// Sirit deduplicates constants, but by hashing a freshly allocated copy of their words on
    /// every call; immediates are emitted over and over, so remember the ids of scalar constants.
    /// Keys are bit patterns, like Sirit's (0.0f and -0.0f, and NaN payloads, stay distinct), so
    /// the module and its ids are the ones Sirit alone would give.
    template <typename T>
    Id CachedConstant(::Common::unordered_map<u32, Id>& cache, Id type, T value) {
        const auto [it, is_new]{cache.try_emplace(std::bit_cast<u32>(value))};
        if (is_new) {
            it->second = Constant(type, value);
        }
        return it->second;
    }

    ::Common::unordered_map<u32, Id> u32_constants;
    ::Common::unordered_map<u32, Id> f32_constants;

    void DefineCommonTypes(const Info& info);
    void DefineCommonConstants();
    void DefineInterfaces(const IR::Program& program);
    void DefineLocalMemory(const IR::Program& program);
    void DefineSharedMemory(const IR::Program& program);
    void DefineSharedMemoryFunctions(const IR::Program& program);
    void DefineConstantBuffers(const Info& info, u32& binding);
    void DefineConstantBufferIndirectFunctions(const Info& info);
    void DefineStorageBuffers(const Info& info, u32& binding);
    void DefineSubgroupCasFunctions(const IR::Program& program);
    void DefineTextureBuffers(const Info& info, u32& binding);
    void DefineImageBuffers(const Info& info, u32& binding);
    void DefineTextures(const Info& info, u32& binding, u32& scaling_index);
    void DefineImages(const Info& info, u32& binding, u32& scaling_index);
    void DefineAttributeMemAccess(const Info& info);
    void DefineWriteStorageCasLoopFunction(const Info& info);
    void DefineGlobalMemoryFunctions(const IR::Program& program);
    void DefineRescalingInput(const Info& info);
    void DefineRescalingInputPushConstant(const Info& info);

public:
    /// Storage buffer `index`'s host base (storage_bases_first set).
    [[nodiscard]] Id StorageBufferHostBase(size_t index);
    /// The same with a computed index.
    [[nodiscard]] Id StorageBufferHostBase(Id index);
    /// Storage buffer `index`'s variable for the `member` view (an element of the storage buffer
    /// array with storage_arrays).
    [[nodiscard]] Id StorageBuffer(size_t index, Id StorageDefinitions::*member);

private:
    void DefineRescalingInputUniformConstant();
    void DefineRenderArea(const Info& info);

    void DefineInputs(const IR::Program& program);
    void DefineOutputs(const IR::Program& program);
    void DefineMesh(const IR::Program& program);
    void DefineMeshTrace(const Info& info, u32& binding);
    void DefineWriteBoundCheck(const Info& info, u32& binding);
    /// EDEN_NX2_COH_WITNESS, graphics stages: the draw's witness row (set 1, binding 0) of a
    /// stage that has storage buffers. Out of line and noexcept (a plain call in the
    /// constructor, whose shape is the profile's); returns at once without the switch.
    [[gnu::noinline]] void DefineCohWitnessRow(const Info& info) noexcept;
    /// The witness's marks of one storage access over [start, end) of `binding`.
    void WitnessAccess(u32 binding, Id start, Id end, bool write);
    /// EDEN_NX2_COH_WITNESS: a routed access of `bytes` at `offset` of the storage buffer it
    /// picked (`index`, or the constant `fixed` when `index` is no id) widens that binding's
    /// envelope. Out of line and noexcept, unconditional at its callers (which emit nothing for
    /// it themselves); returns at once without the row.
    [[gnu::noinline]] void WitnessRouted(u32 fixed, Id index, Id offset, u32 bytes,
                                         bool write) noexcept;
};

} // namespace Shader::Backend::SPIRV
