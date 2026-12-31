// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2021 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <array>
#include <optional>
#include <span>
#include <vector>
#include <bitset>
#include <map>
#include <memory>
#include <string>

#include "common/common_types.h"
#include "shader_recompiler/frontend/ir/type.h"
#include "shader_recompiler/varying_state.h"

#include <boost/container/small_vector.hpp>
#include <boost/container/static_vector.hpp>

namespace Shader {

enum class ReplaceConstant : u32 {
    BaseInstance,
    BaseVertex,
    DrawID,
};

enum class TextureType : u32 {
    Color1D,
    ColorArray1D,
    Color2D,
    ColorArray2D,
    Color3D,
    ColorCube,
    ColorArrayCube,
    Buffer,
    Color2DRect,
};
constexpr u32 NUM_TEXTURE_TYPES = 9;

enum class TexturePixelFormat {
    A8B8G8R8_UNORM,
    A8B8G8R8_SNORM,
    A8B8G8R8_SINT,
    A8B8G8R8_UINT,
    R5G6B5_UNORM,
    B5G6R5_UNORM,
    A1R5G5B5_UNORM,
    A2B10G10R10_UNORM,
    A2B10G10R10_UINT,
    A2R10G10B10_UNORM,
    A1B5G5R5_UNORM,
    A5B5G5R1_UNORM,
    R8_UNORM,
    R8_SNORM,
    R8_SINT,
    R8_UINT,
    R16G16B16A16_FLOAT,
    R16G16B16A16_UNORM,
    R16G16B16A16_SNORM,
    R16G16B16A16_SINT,
    R16G16B16A16_UINT,
    B10G11R11_FLOAT,
    R32G32B32A32_UINT,
    BC1_RGBA_UNORM,
    BC2_UNORM,
    BC3_UNORM,
    BC4_UNORM,
    BC4_SNORM,
    BC5_UNORM,
    BC5_SNORM,
    BC7_UNORM,
    BC6H_UFLOAT,
    BC6H_SFLOAT,
    ASTC_2D_4X4_UNORM,
    B8G8R8A8_UNORM,
    R32G32B32A32_FLOAT,
    R32G32B32A32_SINT,
    R32G32_FLOAT,
    R32G32_SINT,
    R32_FLOAT,
    R16_FLOAT,
    R16_UNORM,
    R16_SNORM,
    R16_UINT,
    R16_SINT,
    R16G16_UNORM,
    R16G16_FLOAT,
    R16G16_UINT,
    R16G16_SINT,
    R16G16_SNORM,
    R32G32B32_FLOAT,
    A8B8G8R8_SRGB,
    R8G8_UNORM,
    R8G8_SNORM,
    R8G8_SINT,
    R8G8_UINT,
    R32G32_UINT,
    R16G16B16X16_FLOAT,
    R32_UINT,
    R32_SINT,
    ASTC_2D_8X8_UNORM,
    ASTC_2D_8X5_UNORM,
    ASTC_2D_5X4_UNORM,
    B8G8R8A8_SRGB,
    BC1_RGBA_SRGB,
    BC2_SRGB,
    BC3_SRGB,
    BC7_SRGB,
    A4B4G4R4_UNORM,
    G4R4_UNORM,
    ASTC_2D_4X4_SRGB,
    ASTC_2D_8X8_SRGB,
    ASTC_2D_8X5_SRGB,
    ASTC_2D_5X4_SRGB,
    ASTC_2D_5X5_UNORM,
    ASTC_2D_5X5_SRGB,
    ASTC_2D_10X8_UNORM,
    ASTC_2D_10X8_SRGB,
    ASTC_2D_6X6_UNORM,
    ASTC_2D_6X6_SRGB,
    ASTC_2D_10X6_UNORM,
    ASTC_2D_10X6_SRGB,
    ASTC_2D_10X5_UNORM,
    ASTC_2D_10X5_SRGB,
    ASTC_2D_10X10_UNORM,
    ASTC_2D_10X10_SRGB,
    ASTC_2D_12X10_UNORM,
    ASTC_2D_12X10_SRGB,
    ASTC_2D_12X12_UNORM,
    ASTC_2D_12X12_SRGB,
    ASTC_2D_8X6_UNORM,
    ASTC_2D_8X6_SRGB,
    ASTC_2D_6X5_UNORM,
    ASTC_2D_6X5_SRGB,
    E5B9G9R9_FLOAT,
    D32_FLOAT,
    D16_UNORM,
    X8_D24_UNORM,
    S8_UINT,
    D24_UNORM_S8_UINT,
    S8_UINT_D24_UNORM,
    D32_FLOAT_S8_UINT,
};

enum class ImageFormat : u32 {
    Typeless,
    R8_UINT,
    R8_SINT,
    R16_UINT,
    R16_SINT,
    R32_UINT,
    R32G32_UINT,
    R32G32B32A32_UINT,
};

enum class Interpolation {
    Smooth,
    Flat,
    NoPerspective,
};

struct WriteReachProgram;

struct ConstantBufferDescriptor {
    u32 index;
    u32 count;

    auto operator<=>(const ConstantBufferDescriptor&) const = default;
};

/// Operations of StorageBufferDescriptor::written_bound, a postfix program over unsigned 32-bit
/// intervals [lo, hi] that the buffer cache evaluates for every dispatch or draw (write_bound.h). A value
/// that could wrap past 2^32 - 1 (or below 0) is unknown, [0, 2^32 - 1], unless it is exact
/// (lo == hi), where the modular result is exact too.
enum class WriteBoundOp : u32 {
    Const = 1, ///< next word: the value (exact)
    Cbuf,      ///< next two words: constant buffer index and byte offset; the word the dispatch's
               ///< uniform buffer holds (exact), unknown when that is not known
    Base,      ///< next two words: the binding's pointer in its constant buffer (index, byte
               ///< offset); the low word of the pointer the binding was made from (exact). The
               ///< whole program is unknown when the dispatch's uniform buffer holds another.
    Grid,      ///< next word: axis; [0, workgroups on it - 1], unknown for an indirect dispatch
    Range,     ///< next word: hi; [0, hi] (local invocation and lane ids)
    Unknown,   ///< [0, 2^32 - 1]
    Add,
    Sub,
    Mul,
    Shl, ///< next word: shift (below 32)
    Shr, ///< next word: shift (below 32)
    And,
    Or,
    Xor,
    UMin,
    UMax,
    Hull, ///< either operand (select, phi)
    Bfe,  ///< next two words: offset and count (offset + count <= 32)
    Bfi,  ///< next two words: offset and count; operands base, insert
    Clamp, ///< next word: 1 when exclusive; operands value, limit: value <= limit (- 1)
    End,   ///< next two words: immediate (two's complement) and bytes: a write at value +
           ///< immediate; the bytes from the binding's aligned base it ends at (exact)
    Vertex,   ///< the vertex index (gl_VertexIndex): [first, first + count - 1] of a non-indexed
              ///< draw, unknown for an indexed one or a dispatch
    Instance, ///< the instance id (from 0): [0, instances - 1], unknown for a dispatch
    Primitive, ///< the input primitive's id in a geometry program: [0, primitives - 1], unknown
               ///< for a dispatch
    Record,    ///< next word: bytes; the 32-bit word that far behind the binding's pointer, where that one
               ///< stands in a record in guest memory (exact). 0: the pointer's own low word. Unknown when
               ///< nobody can say what the program will read, and when it is 0
    Behind,    ///< next three words: constant buffer index, byte offset, bytes; the 32-bit word that far
               ///< behind the 64-bit pointer the draw's uniform buffer holds there (exact), unknown when
               ///< that is not known
};

/// StorageBufferDescriptor::written_bound_reject: why a written buffer has no bound. Below
/// WRITE_BOUND_REJECT_SPECIAL: one plus the IR opcode the bound could not go through.
constexpr u32 WRITE_BOUND_REJECT_SPECIAL = 0x10000;
constexpr u32 WRITE_BOUND_REJECT_CANDIDATES = 0x10001;  ///< a write picks its buffer at run time
constexpr u32 WRITE_BOUND_REJECT_LOADED = 0x10002;      ///< a write through a loaded pointer
constexpr u32 WRITE_BOUND_REJECT_UNTRACKED = 0x10003;   ///< global stores may route to it
constexpr u32 WRITE_BOUND_REJECT_STAGE = 0x10004;       ///< joined stages (vertex A and B)
constexpr u32 WRITE_BOUND_REJECT_SIZE = 0x10005;        ///< the program grew too long
constexpr u32 WRITE_BOUND_REJECT_IMMEDIATE = 0x10006;   ///< an immediate that is not a u32
constexpr u32 WRITE_BOUND_REJECT_LOOP = 0x10007;        ///< a value carried around a loop

/// StorageBufferDescriptor::indirect_offset of a constant buffer an Ampere program names by a
/// descriptor in uniform registers (cx[URn][offset]), bound as a storage buffer nothing writes: the
/// two constant buffer words hold its address / 16 in bits 0-44 and its size / 16 in bits 45-62.
constexpr u32 INDIRECT_CBUF_DESCRIPTOR{~1U};
[[nodiscard]] constexpr u64 CbufDescriptorAddress(u64 words) {
    return (words & 0x1fff'ffff'ffffULL) << 4;
}
[[nodiscard]] constexpr u64 CbufDescriptorSize(u64 words) {
    return ((words >> 45) & 0x3'ffffULL) << 4;
}

struct StorageBufferDescriptor {
    u32 cbuf_index;
    u32 cbuf_offset;
    u32 count;
    bool is_written;
    /// Bytes past the pointer that accesses at constant offsets reach (0: none known). A bound
    /// buffer smaller than this cannot hold what the shader reads or writes (Nx2Diag).
    u32 static_size{};
    /// When set, the buffer pointer is read from memory at this offset from the constant buffer
    /// pointer, which is bound as its own descriptor; or INDIRECT_CBUF_DESCRIPTOR.
    u32 indirect_offset{~0U};
    /// A written buffer whose every write (store or atomic) is at a constant offset from its
    /// pointer: the bytes past the pointer those writes reach. 0: some write is at a computed
    /// offset (or none is written), so the shader may write anywhere in the binding. The buffer
    /// cache marks only this much as GPU-written: a native binding runs to the end of its mapping.
    u32 written_size{};
    /// A written buffer whose writes are at computed offsets that bounded values make up (constant
    /// buffer words, workgroup and invocation ids, a draw's vertex, instance and primitive ids,
    /// early-exit guards on them): a
    /// WriteBoundOp program giving, past every written byte, its offset from the binding's
    /// aligned base. Empty: unknown (written_size, else the whole binding).
    std::vector<u32> written_bound;
    /// Diagnostics (corpus tool): why a written buffer has neither bound (WRITE_BOUND_REJECT_*).
    u32 written_bound_reject{};
    /// Every access to the buffer at a computed offset (load, store or atomic; any stage) is
    /// bounded: a WriteBoundOp program giving, past every byte those accesses reach, its offset
    /// from the binding's aligned base (accesses at constant offsets: static_size). Empty: some
    /// access is unbounded (read_bound_reject says why), or none is at a computed offset. Uses the
    /// WriteBoundOp vocabulary for reads too; Vertex and Instance only in graphics stages.
    std::vector<u32> read_bound;
    /// Why read_bound is empty although an access is at a computed offset (WRITE_BOUND_REJECT_*,
    /// 0: none is).
    u32 read_bound_reject{};
    /// Every access to the buffer (load, store or atomic) is at a constant offset from its
    /// pointer, and the program leaves no access to the global fallback (which may reach any
    /// byte of a routable binding): the bytes past the pointer those accesses reach. 0: some
    /// access is at a computed offset, so the shader may touch the whole binding. The buffer cache
    /// binds and keeps in sync only this much: a native binding runs to the end of its mapping.
    u32 access_size{};
    /// Whether the program may read bytes of the buffer. False only where ProveStorageUnread shows
    /// that it stores to it, or combines it with atomics whose result nothing takes, and no more.
    bool is_read{true};
    /// The program never takes a byte that stood in the buffer before: no load and no atomic, whatever becomes of its result (an atomic needs the old value).
    /// Set only where ProveStorageNeverLoaded shows it (never for two vertex programs in one); false says "perhaps loaded". A fact of the translated program, never stored.
    bool never_loaded{};
    /// One side of a constant buffer pointer and a pointer loaded from it (upstream 9b48ab45ae):
    /// global accesses try this binding's real range before any other buffer, and the program is
    /// not routed by nearest base for it.
    bool paired_range{};
    /// A pointer from a table that is only read, in a program whose stores all have their buffer: bound
    /// to 64 MiB as a written one, not to a table's own reach. (A store under a condition used to be
    /// routed at run time, and every binding of the program counted as written.)
    bool short_table{};

    auto operator<=>(const StorageBufferDescriptor&) const = default;
};

/// A program's storage bindings it takes no byte through, a bit by index.
struct StoresOnly {
    u64 known{};     ///< Its stores end where a bound says that takes nothing from guest memory but the pointer: behind that end the chip touches nothing
    u64 by_memory{}; ///< The bound takes more, or it is a constant and nobody looks whether the pointer is still the same
};

struct TextureBufferDescriptor {
    bool has_secondary;
    u32 cbuf_index;
    u32 cbuf_offset;
    u32 shift_left;
    u32 secondary_cbuf_index;
    u32 secondary_cbuf_offset;
    u32 secondary_shift_left;
    u32 count;
    u32 size_shift;
    /// Index in Info::handle_programs when the handle is computed at draw time (read from a
    /// storage buffer), ~0 when it is the constant buffer word.
    u32 handle_program{~0U};

    auto operator<=>(const TextureBufferDescriptor&) const = default;
};
using TextureBufferDescriptors = boost::container::small_vector<TextureBufferDescriptor, 6>;

struct ImageBufferDescriptor {
    ImageFormat format;
    bool is_written;
    bool is_read;
    bool is_integer;
    u32 cbuf_index;
    u32 cbuf_offset;
    u32 count;
    u32 size_shift;
    /// Index in Info::handle_programs when the handle is computed at draw time (read from a
    /// storage buffer), ~0 when it is the constant buffer word.
    u32 handle_program{~0U};

    auto operator<=>(const ImageBufferDescriptor&) const = default;
};
using ImageBufferDescriptors = boost::container::small_vector<ImageBufferDescriptor, 2>;

struct TextureDescriptor {
    TextureType type;
    bool is_depth;
    bool is_multisample;
    bool is_integer;
    bool has_secondary;
    u32 cbuf_index;
    u32 cbuf_offset;
    u32 shift_left;
    u32 secondary_cbuf_index;
    u32 secondary_cbuf_offset;
    u32 secondary_shift_left;
    u32 count;
    u32 size_shift;
    /// Index in Info::handle_programs when the handle is computed at draw time (read from a
    /// storage buffer), ~0 when it is the constant buffer word above. With a count above 1 the
    /// program computes the handle of each element (HandleOp::Index): a handle the shader reads
    /// from a table at an index only each invocation knows, the shader indexing the array
    /// (light tables, HostTranslateInfo::support_handle_table_arrays).
    u32 handle_program{~0U};
    /// Whether the shader indexes the descriptor: an array, whose count the descriptor limits set
    /// (LimitSampledTextureArrays). It stays one when they cut it to a single element. Only set
    /// with handle table arrays on.
    bool is_descriptor_array{};
    /// Whether the constant buffer word above reaches the handle only as the address of a load:
    /// a pointer, never a texture handle, which binds no texture (see HandleIsStoragePointer).
    /// Only set with handle table arrays on.
    bool handle_is_pointer_word{};
    /// The shader reads it by texel (fetch) or asks its size: it addresses the guest's levels
    /// and extent, which an image with trimmed top levels does not have (the memory profile
    /// binds such a texture whole).
    bool is_fetched{};
    /// Something other than a size query uses it: only then its texels are read.
    bool is_read{};

    auto operator<=>(const TextureDescriptor&) const = default;
};
using TextureDescriptors = boost::container::small_vector<TextureDescriptor, 12>;

struct ImageDescriptor {
    TextureType type;
    ImageFormat format;
    bool is_written;
    bool is_read;
    bool is_integer;
    u32 cbuf_index;
    u32 cbuf_offset;
    u32 count;
    u32 size_shift;
    bool is_byte_addressed{};
    /// Index in Info::handle_programs when the handle is computed at draw time (read from a
    /// storage buffer), ~0 when it is the constant buffer word.
    u32 handle_program{~0U};

    auto operator<=>(const ImageDescriptor&) const = default;
};
using ImageDescriptors = boost::container::small_vector<ImageDescriptor, 4>;

/// Switch 2 (NVN) task and mesh programs: the sizes their mesh registers set and, for mesh
/// programs, the attribute (IR::Attribute index) held by each 128-byte line of a 32-element group
/// in the emulated stage buffer: per-vertex lines from the program's output map, per-primitive
/// lines from the pass-through geometry header bound with it, in attribute order.
struct MeshInfo {
    u32 payload_words{}; ///< Task output region / mesh input region, in 32-bit words
    u32 max_vertices{};
    u32 max_primitives{};
    u32 topology{}; ///< SET_MESH_SHADER_A output topology (0 = points, 1 = lines, 4 = triangles)
    boost::container::static_vector<u32, 136> vertex_lines;
    boost::container::static_vector<u32, 136> primitive_lines;

    /// Vertex indices per primitive, which is also its byte count in the map region.
    [[nodiscard]] u32 PrimitiveVertices() const noexcept {
        return topology == 0 ? 1 : topology == 1 ? 2 : 3;
    }
};

constexpr u32 SHARED_SPILL_HEADER_BYTES = 16;

/// Info::mesh_trace buffer (EDEN_NX2_PROV_MESH, nx2_prov_mesh.cpp): MESH_TRACE_BYTES per draw, a
/// header of MESH_TRACE_HEADER_WORDS words (MeshTraceWord), then MESH_TRACE_RECORDS 16-byte
/// records, one per task or mesh workgroup, written by its invocation 0:
///   task: {workgroup x, emitted mesh workgroups (payload word 1), payload word 2, payload hash}
///   mesh: {1 << 31 | workgroup x, raw primitive count, clamped count | max_vertices << 16,
///          payload hash}
/// The payload hash (FNV-1a over payload words 2..33) ties a mesh workgroup to its task one.
constexpr u32 MESH_TRACE_BYTES = 64 * 1024;
constexpr u32 MESH_TRACE_HEADER_WORDS = 16;
constexpr u32 MESH_TRACE_RECORDS = (MESH_TRACE_BYTES / 4 - MESH_TRACE_HEADER_WORDS) / 4;
constexpr u32 MESH_TRACE_HASH_WORDS = 32;

enum MeshTraceWord : u32 {
    MeshTraceCursor,       ///< records attempted (atomic)
    MeshTraceDropped,      ///< records not written: the slot was full (atomic)
    MeshTraceCapacity,     ///< records the slot holds (host; 0 = record nothing)
    MeshTraceTaskGroups = 4,
    MeshTraceTaskEmitSum,
    MeshTraceTaskEmitZero, ///< task workgroups that emitted no mesh workgroup
    MeshTraceMeshGroups,
    MeshTraceMeshPrimSum,  ///< clamped primitive counts
    MeshTraceMeshPrimZero,
    MeshTraceMeshPrimOver, ///< raw primitive count above max_primitives
};

/// Info::degraded bits.
namespace Degraded {
inline constexpr u32 StubbedInstruction = 1U << 0; ///< An instruction translated to nothing
inline constexpr u32 LocalStoreDropped = 1U << 1;  ///< A local store past the local size
inline constexpr u32 ClipStoreIgnored = 1U << 2;   ///< Clip distance or viewport index store
inline constexpr u32 Int64AtomicNonAtomic = 1U << 3; ///< A 64-bit atomic emulated non-atomically
inline constexpr u32 Int64MemoryIgnored = 1U << 4; ///< A 64-bit global access dropped
/// Shared memory cut to the host limit, accesses past it lost (no longer set: it spills)
inline constexpr u32 SharedMemoryClamped = 1U << 5;

/// "stub,local_store,..." for a set of bits.
inline std::string Names(u32 bits) {
    static constexpr std::array<const char*, 6> names{
        "stub", "local_store", "clip_store", "int64_atomic", "int64_memory", "shared_clamp"};
    std::string text;
    for (size_t bit = 0; bit < names.size(); ++bit) {
        if ((bits >> bit) & 1) {
            text += text.empty() ? "" : ",";
            text += names[bit];
        }
    }
    return text;
}
} // namespace Degraded

/// Degraded:: bits noted on this thread while one program translates or emits (TranslateProgram
/// and EmitSPIRV collect them into its Info::degraded).
inline thread_local u32 degraded_notes{};
inline void NoteDegraded(u32 bits) {
    degraded_notes |= bits;
}

struct Info {
    static constexpr size_t MAX_INDIRECT_CBUFS{14};
    static constexpr size_t MAX_CBUFS{18};
    static constexpr size_t MAX_SSBOS{64}; ///< (lane G, 6645721f2c: native programs bind 33-37)
    /// Sampled and storage texel buffers of a stage together
    static constexpr size_t MAX_TEXEL_BUFFERS{32};

    bool is_task{}; ///< Switch 2 task program (Stage::Task)
    bool is_mesh{}; ///< Switch 2 mesh program (Stage::Mesh)
    /// Task/mesh program with the emulator's trace buffer (MESH_TRACE_BYTES) bound after every
    /// other descriptor (EDEN_NX2_PROV_MESH).
    bool mesh_trace{};
    bool uses_workgroup_id{};
    bool uses_local_invocation_id{};
    bool uses_invocation_id{};
    bool uses_invocation_info{};
    bool uses_sample_id{};
    bool uses_is_helper_invocation{};
    bool uses_subgroup_invocation_id{};
    bool uses_subgroup_shuffles{};
    bool uses_quad_shuffles{};
    std::array<bool, 30> uses_patches{};

    std::array<Interpolation, 32> interpolation{};
    VaryingState loads;
    VaryingState stores;
    /// The stores mask right after the header's output map replaced it, before direct stores are
    /// added back: what an indexed attribute store may write. Backends read its position, generics
    /// and clip distances.
    VaryingState indexed_stores;
    VaryingState passthrough;

    std::map<IR::Attribute, IR::Attribute> legacy_stores_mapping;

    bool loads_indexed_attributes{};

    std::array<bool, 8> stores_frag_color{};
    /// Components (bit 0 = R ... bit 3 = A) of each render target the fragment shader writes
    std::array<u8, 8> frag_color_components{};
    bool stores_sample_mask{};
    bool stores_frag_depth{};

    bool stores_tess_level_outer{};
    bool stores_tess_level_inner{};

    bool stores_indexed_attributes{};

    bool stores_global_memory{};
    /// EDEN_NX2_WRITE_BOUND_CHECK (compute): every storage write and atomic also takes the
    /// atomic maximum of its end offset into word `binding` of an emulator storage buffer bound
    /// after every other descriptor (nx2_write_bound_check.h).
    bool write_bound_check{};
    /// Float atomics EmitSPIRV emitted through the subgroup path (Profile::atomic_subgroup).
    u32 atomic_subgroup_converted{};
    /// StorageAtomicAddF32 sites EmitSPIRV emitted as native OpAtomicFAddEXT
    /// (Profile::native_f32_add).
    u32 atomic_native_f32_add{};
    /// StorageAtomicAddF32 sites with unused results left on the plain loop: inside an If or
    /// Loop (depth) or with a word index not uniform by construction (uniform; a site may fail
    /// both).
    u32 atomic_subgroup_rejected{};
    u32 atomic_subgroup_rejected_depth{};
    u32 atomic_subgroup_rejected_uniform{};
    /// Their opcode names, space separated.
    std::string atomic_subgroup_variants;
    /// Global stores/atomics whose address could not be tracked to an NVN storage buffer slot.
    u32 untracked_global_writes{};
    /// Degraded:: bits: what translation or emission stubbed or dropped without failing. Derived
    /// again from the guest code when the disk cache loads, so warm caches report it too
    /// (Nx2Diag shader_degraded, once per shader when it is first bound).
    u32 degraded{};
    /// Every global access the storage pass left untracked, including native accesses with no
    /// pointer candidate, and of those the stores and atomics.
    u32 untracked_global_accesses{};
    u32 untracked_global_stores{};
    /// The stores of a compute program to buffers without written_size or written_bound
    /// (HostTranslateInfo::keep_write_reach; null: none, or too many): write_reach.h.
    std::shared_ptr<const WriteReachProgram> write_reach;
    /// Native compute translations shared across decoded local layouts.
    bool shared_native_compute{};
    /// A compute rebuild after a watched pointer fills may bind additional writers.
    bool may_gain_storage_writes{};
    bool uses_local_memory{};

    bool uses_fp16{};
    bool uses_fp64{};
    bool uses_fp16_denorms_flush{};
    bool uses_fp16_denorms_preserve{};
    bool uses_fp32_denorms_flush{};
    bool uses_fp32_denorms_preserve{};
    bool uses_int8{};
    bool uses_int16{};
    bool uses_int64{};
    bool uses_image_1d{};
    bool uses_sampled_1d{};
    bool uses_sparse_residency{};
    bool uses_demote_to_helper_invocation{};
    bool uses_subgroup_vote{};
    /// Set when WarpSharedOrderPass ordered a shared load after stores with no barrier between: the
    /// program relies on its guest warp running in step.
    bool orders_warp_shared_memory{};
    bool uses_subgroup_mask{};
    bool uses_fswzadd{};
    bool uses_derivatives{};
    bool uses_typeless_image_reads{};
    bool uses_typeless_image_writes{};
    bool uses_image_buffers{};
    bool uses_shared_increment{};
    bool uses_shared_decrement{};
    /// Shared memory spill, for compute programs whose shared memory exceeds the host limit: the
    /// bytes below shared_spill_split stay workgroup memory, the rest of each workgroup's shared
    /// memory lives in a shared_spill_stride byte slot of an emulator storage buffer bound after
    /// all other descriptors. The buffer starts with a SHARED_SPILL_HEADER_BYTES header whose
    /// first word is its slot count; a workgroup uses slot (flat workgroup index % slot count).
    /// A dispatch binds a slot per workgroup, up to shared_spill_slots. Zero stride: no spill.
    u32 shared_spill_split{};
    u32 shared_spill_stride{};
    u32 shared_spill_slots{};
    /// FirstWorkgroupInitPass: a device write only workgroup (0,0,0) makes, followed by atomics
    /// of the other workgroups on the same resource (the dispatch may run workgroup 0 first).
    bool first_wg_init{};
    /// Bit m (1-7): some matched write's guard is false outside workgroup 0 in grids spanning
    /// only the axes in mask m (bit k of m is axis k).
    u8 first_wg_axis_masks{};
    /// A loop reads memory: workgroup 0 might wait for others, never split.
    bool first_wg_spin_risk{};
    std::string first_wg_verdict; ///< One-line summary for the log
    bool uses_global_increment{};
    bool uses_global_decrement{};
    bool uses_atomic_f32_add{};
    bool uses_atomic_f16x2_add{};
    bool uses_atomic_f16x2_min{};
    bool uses_atomic_f16x2_max{};
    bool uses_atomic_f32x2_add{};
    bool uses_atomic_f32x2_min{};
    bool uses_atomic_f32x2_max{};
    bool uses_atomic_s32_min{};
    bool uses_atomic_s32_max{};
    bool uses_int64_bit_atomics{};
    bool uses_global_memory{};
    bool requires_coherent_global_memory{};
    bool requires_coherent_image_memory{};
    /// A texture or image's handle word is a pointer the program doesn't bind as a storage
    /// buffer: the capture saw that pointer null or unmapped, and a capture with it mapped
    /// translates differently (a handle table instead of the word). Sampled textures: only with
    /// handle table arrays.
    bool binds_unmapped_pointer_word{};
    /// Native global accesses whose pointer is chosen at run time: every storage buffer descriptor
    /// is a candidate and its bound length (not an NVN size word) limits the range.
    bool native_global_bounds{};
    /// Storage buffer offsets subtract host-supplied bases (StorageBufferBase).
    bool uses_storage_host_bases{};
    /// Set by the SPIR-V backend: the push constant word of storage buffer 0's host base (counted
    /// from STORAGE_BASES_OFFSET, across the pipeline's stages); ~0: the shader's own pointers.
    u32 storage_bases_first{~0U};
    /// Push constant words of the storage buffer host bases (storage_bases_first set): one per
    /// descriptor, plus storage_route_trip_word's.
    [[nodiscard]] u32 StorageBaseWords() const {
        return static_cast<u32>(storage_buffers_descriptors.size()) +
               (storage_route_trip_word ? 1U : 0U);
    }
    /// Set by the SPIR-V backend (Profile::route_loop): the storage buffers are one binding, an
    /// array of storage_buffers_descriptors.size() descriptors that runtime-routed accesses index.
    bool storage_buffers_arrayed{};
    /// Set by the SPIR-V backend: the routing loops (storage_buffers_arrayed) add the push
    /// constant word after the host bases to their trip counts; the host sets it to 0.
    bool storage_route_trip_word{};
    bool uses_atomic_image_u32{};
    bool uses_shadow_lod{};
    bool uses_rescaling_uniform{};
    bool uses_cbuf_indirect{};
    bool uses_render_area{};

    IR::Type used_constant_buffer_types{};
    IR::Type used_storage_buffer_types{};
    IR::Type used_indirect_cbuf_types{};

    u32 constant_buffer_mask{};
    std::array<u32, MAX_CBUFS> constant_buffer_used_sizes{};
    u8 native_draw_parameter_reads{};
    u32 nvn_buffer_base{};
    std::bitset<16> nvn_buffer_used{};

    bool requires_layer_emulation{};
    IR::Attribute emulated_layer{};

    u32 used_clip_distances{};

    boost::container::static_vector<ConstantBufferDescriptor, MAX_CBUFS>
        constant_buffer_descriptors;
    boost::container::static_vector<StorageBufferDescriptor, MAX_SSBOS> storage_buffers_descriptors;
    TextureBufferDescriptors texture_buffer_descriptors;
    ImageBufferDescriptors image_buffer_descriptors;
    TextureDescriptors texture_descriptors;
    /// Texture handles the shader reads from storage buffers, as programs over constant buffer
    /// and storage buffer words (see EvaluateHandleProgram), evaluated for each draw.
    std::vector<std::vector<u32>> handle_programs;
    ImageDescriptors image_descriptors;
    /// Bytes of each constant buffer the program can read: constant_buffer_used_sizes (which is what is bound), but shorter
    /// where a changing offset has an upper limit in the program itself (a jump table's index).
    std::array<u32, MAX_CBUFS> constant_buffer_read_sizes{};
    // Sufficient coverage proofs from this very translation, never guessed from a shader hash.
    std::array<u32, 3> paper_group{};
    std::shared_ptr<const WriteReachProgram> paper_images;
    bool paper_triangle{}, paper_fragment{};
    struct PaperCoordinate {
        enum Source : u8 { Literal, Attribute, Uniform } source{};
        u32 index{}, offset{};
        float factor{1}, add{};
    };
    std::array<PaperCoordinate, 4> paper_position{};
    bool paper_position_known{}, paper_signed_xy{};
    std::array<std::array<u32, 2>, 4> paper_depth_words{};
    struct PaperMatrix {
        u32 attribute{}, cbuf{}, offset{};
        bool known{};
    } paper_matrix;
    /// A program whose storage pointers stand in NVN's descriptors (translate_program.cpp): a size follows each.
    bool nvn_storage_slots{};
};

template <typename Descriptors>
u32 NumDescriptors(const Descriptors& descriptors) {
    u32 num{};
    for (const auto& desc : descriptors) {
        num += desc.count;
    }
    return num;
}


/// Operations of a handle program, a stack machine over 32-bit words. Operands follow the
/// operation code in the program; values are popped right operand first.
enum class HandleOp : u32 {
    Immediate,     ///< value
    Cbuf,          ///< index, offset: the constant buffer word
    CbufDynamic,   ///< index: the word at the popped byte offset
    Storage,       ///< binding: the storage buffer word at the popped byte offset
    Add, Sub, Mul, And, Or, Xor, Shl, Shr, Sar, Neg, Not,
    UMin, UMax, SMin, SMax,
    SLt, SLe, SGt, SGe, ULt, ULe, UGt, UGe, Eq, Ne,
    LAnd, LOr, LXor, LNot,
    Select, ///< condition, true value, false value
    Tee,    ///< slot: keeps the top value in the slot (shared subexpressions)
    Load,   ///< slot: the value kept there
    Index,  ///< the element of the descriptor array being computed (see TextureDescriptor)
};

/// The slots Tee and Load can name
inline constexpr size_t MAX_HANDLE_SLOTS{256};

/// Runs a handle program; read_cbuf(index, offset) and read_storage(binding, offset) return the
/// words it reads, and element is the descriptor array element computed (HandleOp::Index).
/// Returns nothing for a malformed program, or one that keeps more values at once than the stack
/// holds: without one of them it would give another texture's handle.
template <typename ReadCbuf, typename ReadStorage>
std::optional<u32> EvaluateHandleProgram(std::span<const u32> code, ReadCbuf&& read_cbuf,
                                         ReadStorage&& read_storage, u32 element = 0) {
    std::array<u32, 64> stack{};
    std::array<u32, MAX_HANDLE_SLOTS> slots{};
    size_t size = 0;
    bool overflow = false;
    const auto pop = [&]() -> u32 { return size > 0 ? stack[--size] : 0; };
    const auto push = [&](u32 value) {
        if (size < stack.size()) {
            stack[size++] = value;
        } else {
            overflow = true;
        }
    };
    for (size_t pc = 0; pc < code.size();) {
        const HandleOp op = static_cast<HandleOp>(code[pc++]);
        const auto operand = [&]() -> u32 { return pc < code.size() ? code[pc++] : 0; };
        if (op == HandleOp::Immediate) {
            push(operand());
            continue;
        }
        if (op == HandleOp::Cbuf) {
            const u32 index = operand();
            push(read_cbuf(index, operand()));
            continue;
        }
        if (op == HandleOp::CbufDynamic) {
            const u32 index = operand();
            push(read_cbuf(index, pop()));
            continue;
        }
        if (op == HandleOp::Storage) {
            const u32 binding = operand();
            push(read_storage(binding, pop()));
            continue;
        }
        if (op == HandleOp::Neg || op == HandleOp::Not || op == HandleOp::LNot) {
            const u32 a = pop();
            push(op == HandleOp::Neg ? 0U - a : op == HandleOp::Not ? ~a : (a == 0 ? 1U : 0U));
            continue;
        }
        if (op == HandleOp::Tee) {
            const u32 slot = operand();
            if (slot < slots.size() && size > 0) slots[slot] = stack[size - 1];
            continue;
        }
        if (op == HandleOp::Load) {
            const u32 slot = operand();
            push(slot < slots.size() ? slots[slot] : 0U);
            continue;
        }
        if (op == HandleOp::Index) {
            push(element);
            continue;
        }
        if (op == HandleOp::Select) {
            const u32 false_value = pop(), true_value = pop(), condition = pop();
            push(condition != 0 ? true_value : false_value);
            continue;
        }
        const u32 b = pop(), a = pop();
        const s32 sa = static_cast<s32>(a), sb = static_cast<s32>(b);
        switch (op) {
        case HandleOp::Add: push(a + b); break;
        case HandleOp::Sub: push(a - b); break;
        case HandleOp::Mul: push(a * b); break;
        case HandleOp::And: push(a & b); break;
        case HandleOp::Or: push(a | b); break;
        case HandleOp::Xor: push(a ^ b); break;
        case HandleOp::Shl: push(b >= 32 ? 0U : a << b); break;
        case HandleOp::Shr: push(b >= 32 ? 0U : a >> b); break;
        case HandleOp::Sar: push(static_cast<u32>(sa >> (b >= 32 ? 31 : b))); break;
        case HandleOp::UMin: push(a < b ? a : b); break;
        case HandleOp::UMax: push(a > b ? a : b); break;
        case HandleOp::SMin: push(static_cast<u32>(sa < sb ? sa : sb)); break;
        case HandleOp::SMax: push(static_cast<u32>(sa > sb ? sa : sb)); break;
        case HandleOp::SLt: push(sa < sb); break;
        case HandleOp::SLe: push(sa <= sb); break;
        case HandleOp::SGt: push(sa > sb); break;
        case HandleOp::SGe: push(sa >= sb); break;
        case HandleOp::ULt: push(a < b); break;
        case HandleOp::ULe: push(a <= b); break;
        case HandleOp::UGt: push(a > b); break;
        case HandleOp::UGe: push(a >= b); break;
        case HandleOp::Eq: push(a == b); break;
        case HandleOp::Ne: push(a != b); break;
        case HandleOp::LAnd: push(a != 0 && b != 0); break;
        case HandleOp::LOr: push(a != 0 || b != 0); break;
        case HandleOp::LXor: push((a != 0) != (b != 0)); break;
        default: return std::nullopt;
        }
    }
    if (size != 1 || overflow) return std::nullopt;
    return stack[0];
}

} // namespace Shader
