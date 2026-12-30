// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2021 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <algorithm>
#include <array>
#include <bit>
#include <deque>
#include <limits>
#include <map>
#include <optional>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <boost/container/flat_set.hpp>
#include <boost/container/small_vector.hpp>

#include "common/alignment.h"
#include "shader_recompiler/environment.h"
#include "shader_recompiler/frontend/ir/basic_block.h"
#include "shader_recompiler/frontend/ir/breadth_first_search.h"
#include "shader_recompiler/frontend/ir/ir_emitter.h"
#include "shader_recompiler/frontend/ir/value.h"
#include "shader_recompiler/host_translate_info.h"
#include "shader_recompiler/ir_opt/passes.h"

namespace Shader::Optimization {
namespace {
/// Address in constant buffers to the storage buffer descriptor
struct StorageBufferAddr {
    auto operator<=>(const StorageBufferAddr&) const noexcept = default;

    u32 index;
    u32 offset;
    /// Offset of the buffer pointer in the memory the constant buffer pointer points to
    u32 indirect{~0U};
};

/// Block iterator to a global memory instruction and the storage buffer it uses
struct StorageInst {
    StorageBufferAddr storage_buffer;
    IR::Inst* inst;
    IR::Block* block;
    /// For a loaded pointer: the load whose low word is the buffer's base, else the base is the
    /// constant buffer word.
    const IR::Inst* base_load{};
};

/// Bias towards a certain range of constant buffers when looking for storage buffers
struct Bias {
    u32 index;
    u32 offset_begin;
    u32 offset_end;
    u32 alignment;
};

using boost::container::flat_set;
using boost::container::small_vector;
using StorageBufferSet =
    flat_set<StorageBufferAddr, std::less<StorageBufferAddr>, small_vector<StorageBufferAddr, 16>>;
using StorageInstVector = small_vector<StorageInst, 24>;
using StorageWritesSet =
    flat_set<StorageBufferAddr, std::less<StorageBufferAddr>, small_vector<StorageBufferAddr, 16>>;

struct StorageInfo {
    StorageBufferSet set;
    StorageInstVector to_replace;
    StorageWritesSet writes;
    /// Constant buffer words that step strided iterators, see CollectIteratorWords
    StorageBufferSet iterator_words;
    /// Constant buffer pointers a global atomic uses as its address, see CollectAtomicPointers
    StorageBufferSet atomic_pointers;
    /// Track results by the instruction the search starts from, with and without the NVN bias:
    /// accesses through the same address share them, and a search can walk thousands of
    /// instructions (the IR does not change while storage buffers are collected).
    std::unordered_map<const IR::Inst*, std::optional<StorageBufferAddr>> biased_tracks;
    std::unordered_map<const IR::Inst*, std::optional<StorageBufferAddr>> unbiased_tracks;
    /// Instructions from which a search with (or without) the bias cannot succeed, so later
    /// searches from other addresses skip what failed ones walked.
    std::unordered_set<const IR::Inst*> biased_exhausted;
    std::unordered_set<const IR::Inst*> unbiased_exhausted;
    /// Global writes/atomics whose address could not be tracked to an NVN storage buffer.
    u32 untracked_writes{};
    /// Every access left global without a pointer (Info::untracked_global_accesses), and stores.
    u32 untracked_accesses{};
    u32 untracked_stores{};
    std::unordered_map<const IR::Inst*, small_vector<StorageBufferAddr, 4>> native_candidates;
    /// Native accesses whose candidates include slots of a dynamically indexed pointer array.
    std::unordered_set<const IR::Inst*> native_dynamic;
    /// Native accesses based on one loaded pointer only: the load that produced it.
    std::unordered_map<const IR::Inst*, const IR::Inst*> native_loaded;
    /// A native access with several candidate pointers was left global.
    bool native_runtime_bounds{};
    /// Paired accesses bind the loaded pointers that compete with their pair; cleared when those
    /// leave too few bindings.
    bool bind_competing_loaded{true};
    /// A paired access bound the loaded pointers that compete with its pair.
    bool competing_loaded_bound{};
    /// The paired pointers and the pointers loaded from them: range-checked on their own
    /// (StorageBufferDescriptor::paired_range).
    StorageBufferSet paired_range_bindings;
    /// Per storage buffer: the end of the furthest access at a constant offset from its pointer.
    std::map<StorageBufferAddr, u32> static_ends;
    /// Buffers with an access at a computed offset, or read through by the backend (pointer
    /// holders, run-time candidates): StorageBufferDescriptor::access_size is unknown for them.
    StorageBufferSet dynamic_accesses;
    /// Per written storage buffer: the end of the furthest write at a constant offset, and the
    /// buffers with a write at a computed offset (StorageBufferDescriptor::written_size).
    std::map<StorageBufferAddr, u32> static_write_ends;
    StorageBufferSet dynamic_writes;
    /// Per written buffer: each write's WriteBoundOp program, and the buffers with a write
    /// WriteBoundContext cannot bound (StorageBufferDescriptor::written_bound).
    std::map<StorageBufferAddr, std::vector<std::vector<u32>>> write_bounds;
    StorageBufferSet unbounded_writes;
    /// Per written buffer: why its first unbounded write has no bound (WRITE_BOUND_REJECT_*).
    std::map<StorageBufferAddr, u32> write_rejects;
    /// The same for every access at a computed offset, any kind (StorageBufferDescriptor::
    /// read_bound): each one's program, the buffers with one unbounded, and the first reason.
    std::map<StorageBufferAddr, std::vector<std::vector<u32>>> access_bounds;
    StorageBufferSet unbounded_accesses;
    std::map<StorageBufferAddr, u32> access_rejects;
    /// Some access was routed to the buffer of the one pointer it loads (native_loaded).
    bool loaded_routed{};
    /// Pointer table entries reached through a phi or select of table pointers, or through a
    /// table pointer read from a dynamically indexed constant buffer array. They are bound only
    /// in the bindings the program's other storage buffers leave free (table_budget).
    bool tables_enabled{};
    bool tables_seen{};
    size_t table_budget{};
    size_t table_used{};
    /// The storage buffers the pass without table entries bound; bound again, they take nothing
    /// from table_budget, which they were left out of.
    StorageBufferSet counted;
    small_vector<StorageBufferAddr, 8> table_candidates;
    /// Dynamic array slots and loaded pointers are candidates (off when they need more bindings
    /// than a program has).
    bool dynamic_enabled{true};
};

/// Returns true when the instruction is a global memory instruction
bool IsGlobalMemory(const IR::Inst& inst) {
    switch (inst.GetOpcode()) {
    case IR::Opcode::LoadGlobalS8:
    case IR::Opcode::LoadGlobalU8:
    case IR::Opcode::LoadGlobalS16:
    case IR::Opcode::LoadGlobalU16:
    case IR::Opcode::LoadGlobal32:
    case IR::Opcode::LoadGlobal64:
    case IR::Opcode::LoadGlobal128:
    case IR::Opcode::WriteGlobalS8:
    case IR::Opcode::WriteGlobalU8:
    case IR::Opcode::WriteGlobalS16:
    case IR::Opcode::WriteGlobalU16:
    case IR::Opcode::WriteGlobal32:
    case IR::Opcode::WriteGlobal64:
    case IR::Opcode::WriteGlobal128:
    case IR::Opcode::GlobalAtomicIAdd32:
    case IR::Opcode::GlobalAtomicSMin32:
    case IR::Opcode::GlobalAtomicUMin32:
    case IR::Opcode::GlobalAtomicSMax32:
    case IR::Opcode::GlobalAtomicUMax32:
    case IR::Opcode::GlobalAtomicInc32:
    case IR::Opcode::GlobalAtomicDec32:
    case IR::Opcode::GlobalAtomicAnd32:
    case IR::Opcode::GlobalAtomicOr32:
    case IR::Opcode::GlobalAtomicXor32:
    case IR::Opcode::GlobalAtomicExchange32:
    case IR::Opcode::GlobalAtomicCompareExchange32:
    case IR::Opcode::GlobalAtomicIAdd64:
    case IR::Opcode::GlobalAtomicSMin64:
    case IR::Opcode::GlobalAtomicUMin64:
    case IR::Opcode::GlobalAtomicSMax64:
    case IR::Opcode::GlobalAtomicUMax64:
    case IR::Opcode::GlobalAtomicAnd64:
    case IR::Opcode::GlobalAtomicOr64:
    case IR::Opcode::GlobalAtomicXor64:
    case IR::Opcode::GlobalAtomicExchange64:
    case IR::Opcode::GlobalAtomicIAdd32x2:
    case IR::Opcode::GlobalAtomicSMin32x2:
    case IR::Opcode::GlobalAtomicUMin32x2:
    case IR::Opcode::GlobalAtomicSMax32x2:
    case IR::Opcode::GlobalAtomicUMax32x2:
    case IR::Opcode::GlobalAtomicAnd32x2:
    case IR::Opcode::GlobalAtomicOr32x2:
    case IR::Opcode::GlobalAtomicXor32x2:
    case IR::Opcode::GlobalAtomicExchange32x2:
    case IR::Opcode::GlobalAtomicAddF32:
    case IR::Opcode::GlobalAtomicAddF16x2:
    case IR::Opcode::GlobalAtomicAddF32x2:
    case IR::Opcode::GlobalAtomicMinF16x2:
    case IR::Opcode::GlobalAtomicMinF32x2:
    case IR::Opcode::GlobalAtomicMaxF16x2:
    case IR::Opcode::GlobalAtomicMaxF32x2:
        return true;
    default:
        return false;
    }
}

/// Returns true when the backend can pick a global access's buffer among the bound ones at run time
bool IsRuntimeRoutable(const IR::Inst& inst) {
    switch (inst.GetOpcode()) {
    case IR::Opcode::LoadGlobal32:
    case IR::Opcode::LoadGlobal64:
    case IR::Opcode::LoadGlobal128:
    case IR::Opcode::WriteGlobal32:
    case IR::Opcode::WriteGlobal64:
    case IR::Opcode::WriteGlobal128:
    case IR::Opcode::GlobalAtomicIAdd32:
    case IR::Opcode::GlobalAtomicUMax32:
    case IR::Opcode::GlobalAtomicCompareExchange32:
        return true;
    default:
        return false;
    }
}

/// Returns true when the instruction is a global memory instruction
bool IsGlobalMemoryWrite(const IR::Inst& inst) {
    switch (inst.GetOpcode()) {
    case IR::Opcode::WriteGlobalS8:
    case IR::Opcode::WriteGlobalU8:
    case IR::Opcode::WriteGlobalS16:
    case IR::Opcode::WriteGlobalU16:
    case IR::Opcode::WriteGlobal32:
    case IR::Opcode::WriteGlobal64:
    case IR::Opcode::WriteGlobal128:
    case IR::Opcode::GlobalAtomicIAdd32:
    case IR::Opcode::GlobalAtomicSMin32:
    case IR::Opcode::GlobalAtomicUMin32:
    case IR::Opcode::GlobalAtomicSMax32:
    case IR::Opcode::GlobalAtomicUMax32:
    case IR::Opcode::GlobalAtomicInc32:
    case IR::Opcode::GlobalAtomicDec32:
    case IR::Opcode::GlobalAtomicAnd32:
    case IR::Opcode::GlobalAtomicOr32:
    case IR::Opcode::GlobalAtomicXor32:
    case IR::Opcode::GlobalAtomicExchange32:
    case IR::Opcode::GlobalAtomicCompareExchange32:
    case IR::Opcode::GlobalAtomicIAdd64:
    case IR::Opcode::GlobalAtomicSMin64:
    case IR::Opcode::GlobalAtomicUMin64:
    case IR::Opcode::GlobalAtomicSMax64:
    case IR::Opcode::GlobalAtomicUMax64:
    case IR::Opcode::GlobalAtomicAnd64:
    case IR::Opcode::GlobalAtomicOr64:
    case IR::Opcode::GlobalAtomicXor64:
    case IR::Opcode::GlobalAtomicExchange64:
    case IR::Opcode::GlobalAtomicIAdd32x2:
    case IR::Opcode::GlobalAtomicSMin32x2:
    case IR::Opcode::GlobalAtomicUMin32x2:
    case IR::Opcode::GlobalAtomicSMax32x2:
    case IR::Opcode::GlobalAtomicUMax32x2:
    case IR::Opcode::GlobalAtomicAnd32x2:
    case IR::Opcode::GlobalAtomicOr32x2:
    case IR::Opcode::GlobalAtomicXor32x2:
    case IR::Opcode::GlobalAtomicExchange32x2:
    case IR::Opcode::GlobalAtomicAddF32:
    case IR::Opcode::GlobalAtomicAddF16x2:
    case IR::Opcode::GlobalAtomicAddF32x2:
    case IR::Opcode::GlobalAtomicMinF16x2:
    case IR::Opcode::GlobalAtomicMinF32x2:
    case IR::Opcode::GlobalAtomicMaxF16x2:
    case IR::Opcode::GlobalAtomicMaxF32x2:
        return true;
    default:
        return false;
    }
}


/// Converts a global memory opcode to its storage buffer equivalent
IR::Opcode GlobalToStorage(IR::Opcode opcode) {
    switch (opcode) {
    case IR::Opcode::LoadGlobalS8:
        return IR::Opcode::LoadStorageS8;
    case IR::Opcode::LoadGlobalU8:
        return IR::Opcode::LoadStorageU8;
    case IR::Opcode::LoadGlobalS16:
        return IR::Opcode::LoadStorageS16;
    case IR::Opcode::LoadGlobalU16:
        return IR::Opcode::LoadStorageU16;
    case IR::Opcode::LoadGlobal32:
        return IR::Opcode::LoadStorage32;
    case IR::Opcode::LoadGlobal64:
        return IR::Opcode::LoadStorage64;
    case IR::Opcode::LoadGlobal128:
        return IR::Opcode::LoadStorage128;
    case IR::Opcode::WriteGlobalS8:
        return IR::Opcode::WriteStorageS8;
    case IR::Opcode::WriteGlobalU8:
        return IR::Opcode::WriteStorageU8;
    case IR::Opcode::WriteGlobalS16:
        return IR::Opcode::WriteStorageS16;
    case IR::Opcode::WriteGlobalU16:
        return IR::Opcode::WriteStorageU16;
    case IR::Opcode::WriteGlobal32:
        return IR::Opcode::WriteStorage32;
    case IR::Opcode::WriteGlobal64:
        return IR::Opcode::WriteStorage64;
    case IR::Opcode::WriteGlobal128:
        return IR::Opcode::WriteStorage128;
    case IR::Opcode::GlobalAtomicIAdd32:
        return IR::Opcode::StorageAtomicIAdd32;
    case IR::Opcode::GlobalAtomicSMin32:
        return IR::Opcode::StorageAtomicSMin32;
    case IR::Opcode::GlobalAtomicUMin32:
        return IR::Opcode::StorageAtomicUMin32;
    case IR::Opcode::GlobalAtomicSMax32:
        return IR::Opcode::StorageAtomicSMax32;
    case IR::Opcode::GlobalAtomicUMax32:
        return IR::Opcode::StorageAtomicUMax32;
    case IR::Opcode::GlobalAtomicInc32:
        return IR::Opcode::StorageAtomicInc32;
    case IR::Opcode::GlobalAtomicDec32:
        return IR::Opcode::StorageAtomicDec32;
    case IR::Opcode::GlobalAtomicAnd32:
        return IR::Opcode::StorageAtomicAnd32;
    case IR::Opcode::GlobalAtomicOr32:
        return IR::Opcode::StorageAtomicOr32;
    case IR::Opcode::GlobalAtomicXor32:
        return IR::Opcode::StorageAtomicXor32;
    case IR::Opcode::GlobalAtomicExchange32:
        return IR::Opcode::StorageAtomicExchange32;
    case IR::Opcode::GlobalAtomicCompareExchange32:
        return IR::Opcode::StorageAtomicCompareExchange32;
    case IR::Opcode::GlobalAtomicIAdd64:
        return IR::Opcode::StorageAtomicIAdd64;
    case IR::Opcode::GlobalAtomicSMin64:
        return IR::Opcode::StorageAtomicSMin64;
    case IR::Opcode::GlobalAtomicUMin64:
        return IR::Opcode::StorageAtomicUMin64;
    case IR::Opcode::GlobalAtomicSMax64:
        return IR::Opcode::StorageAtomicSMax64;
    case IR::Opcode::GlobalAtomicUMax64:
        return IR::Opcode::StorageAtomicUMax64;
    case IR::Opcode::GlobalAtomicAnd64:
        return IR::Opcode::StorageAtomicAnd64;
    case IR::Opcode::GlobalAtomicOr64:
        return IR::Opcode::StorageAtomicOr64;
    case IR::Opcode::GlobalAtomicXor64:
        return IR::Opcode::StorageAtomicXor64;
    case IR::Opcode::GlobalAtomicExchange64:
        return IR::Opcode::StorageAtomicExchange64;
    case IR::Opcode::GlobalAtomicIAdd32x2:
        return IR::Opcode::StorageAtomicIAdd32x2;
    case IR::Opcode::GlobalAtomicSMin32x2:
        return IR::Opcode::StorageAtomicSMin32x2;
    case IR::Opcode::GlobalAtomicUMin32x2:
        return IR::Opcode::StorageAtomicUMin32x2;
    case IR::Opcode::GlobalAtomicSMax32x2:
        return IR::Opcode::StorageAtomicSMax32x2;
    case IR::Opcode::GlobalAtomicUMax32x2:
        return IR::Opcode::StorageAtomicUMax32x2;
    case IR::Opcode::GlobalAtomicAnd32x2:
        return IR::Opcode::StorageAtomicAnd32x2;
    case IR::Opcode::GlobalAtomicOr32x2:
        return IR::Opcode::StorageAtomicOr32x2;
    case IR::Opcode::GlobalAtomicXor32x2:
        return IR::Opcode::StorageAtomicXor32x2;
    case IR::Opcode::GlobalAtomicExchange32x2:
        return IR::Opcode::StorageAtomicExchange32x2;
    case IR::Opcode::GlobalAtomicAddF32:
        return IR::Opcode::StorageAtomicAddF32;
    case IR::Opcode::GlobalAtomicAddF16x2:
        return IR::Opcode::StorageAtomicAddF16x2;
    case IR::Opcode::GlobalAtomicMinF16x2:
        return IR::Opcode::StorageAtomicMinF16x2;
    case IR::Opcode::GlobalAtomicMaxF16x2:
        return IR::Opcode::StorageAtomicMaxF16x2;
    case IR::Opcode::GlobalAtomicAddF32x2:
        return IR::Opcode::StorageAtomicAddF32x2;
    case IR::Opcode::GlobalAtomicMinF32x2:
        return IR::Opcode::StorageAtomicMinF32x2;
    case IR::Opcode::GlobalAtomicMaxF32x2:
        return IR::Opcode::StorageAtomicMaxF32x2;
    default:
        throw InvalidArgument("Invalid global memory opcode {}", opcode);
    }
}

/// Returns true when a storage buffer address satisfies a bias
bool MeetsBias(const StorageBufferAddr& storage_buffer, const Bias& bias) noexcept {
    return storage_buffer.index == bias.index && storage_buffer.offset >= bias.offset_begin &&
           storage_buffer.offset < bias.offset_end;
}

struct LowAddrInfo {
    IR::U32 value;
    IR::U32 high;
    s32 imm_offset;
};

/// Tries to track the first 32-bits of a global memory instruction
std::optional<LowAddrInfo> TrackLowAddress(IR::Inst* inst) {
    // The first argument is the low level GPU pointer to the global memory instruction
    const IR::Value addr{inst->Arg(0)};
    if (addr.IsImmediate()) {
        // Not much we can do if it's an immediate
        return std::nullopt;
    }
    // This address is expected to either be a PackUint2x32, a IAdd64, or a CompositeConstructU32x2
    IR::Inst* addr_inst{addr.InstRecursive()};
    s32 imm_offset{0};
    if (addr_inst->GetOpcode() == IR::Opcode::IAdd64) {
        // If it's an IAdd64, get the immediate offset it is applying and grab the address
        // instruction. This expects for the instruction to be canonicalized having the address on
        // the first argument and the immediate offset on the second one.
        const IR::U64 imm_offset_value{addr_inst->Arg(1)};
        if (!imm_offset_value.IsImmediate()) {
            return std::nullopt;
        }
        imm_offset = static_cast<s32>(static_cast<s64>(imm_offset_value.U64()));
        const IR::U64 iadd_addr{addr_inst->Arg(0)};
        if (iadd_addr.IsImmediate()) {
            return std::nullopt;
        }
        addr_inst = iadd_addr.InstRecursive();
    }
    // With IAdd64 handled, now PackUint2x32 is expected
    if (addr_inst->GetOpcode() == IR::Opcode::PackUint2x32) {
        // PackUint2x32 is expected to be generated from a vector
        const IR::Value vector{addr_inst->Arg(0)};
        if (vector.IsImmediate()) {
            return std::nullopt;
        }
        addr_inst = vector.InstRecursive();
    }
    // The vector is expected to be a CompositeConstructU32x2
    if (addr_inst->GetOpcode() != IR::Opcode::CompositeConstructU32x2) {
        return std::nullopt;
    }
    // Grab the first argument from the CompositeConstructU32x2, this is the low address.
    return LowAddrInfo{
        .value{IR::U32{addr_inst->Arg(0)}},
        .high{IR::U32{addr_inst->Arg(1)}},
        .imm_offset = imm_offset,
    };
}

/// Tries to track the storage buffer address used by a global memory instruction
std::optional<StorageBufferAddr> Track(const IR::Value& value, const Bias* bias,
                                       std::unordered_set<const IR::Inst*>& exhausted) {
    const auto pred{[bias](const IR::Inst* inst) -> std::optional<StorageBufferAddr> {
        if (inst->GetOpcode() != IR::Opcode::GetCbufU32 &&
            inst->GetOpcode() != IR::Opcode::GetCbufU32x2) {
            return std::nullopt;
        }
        const IR::Value index{inst->Arg(0)};
        const IR::Value offset{inst->Arg(1)};
        if (!index.IsImmediate()) {
            // Definitely not a storage buffer if it's read from a
            // non-immediate index
            return std::nullopt;
        }
        if (!offset.IsImmediate()) {
            // TODO: Support SSBO arrays
            return std::nullopt;
        }
        const StorageBufferAddr storage_buffer{
            .index = index.U32(),
            .offset = offset.U32(),
        };
        const u32 alignment{bias ? bias->alignment : 8U};
        if (!Common::IsAligned(storage_buffer.offset, alignment)) {
            // The SSBO pointer has to be aligned
            return std::nullopt;
        }
        if (bias && !MeetsBias(storage_buffer, *bias)) {
            // We have to blacklist some addresses in case we wrongly
            // point to them
            return std::nullopt;
        }
        return storage_buffer;
    }};
    // A pointer loaded from memory is a new address, not an offset into the buffer that supplied
    // it. Do not follow that load back to its own constant-buffer descriptor.
    const auto stop_at_memory = [](IR::Value operand) {
        if (!operand.IsImmediate() && IsGlobalMemory(*operand.InstRecursive())) {
            return IR::Value{u32{0}};
        }
        return operand;
    };
    return BreadthFirstSearchPruned(value, pred, exhausted, stop_at_memory);
}

/// Finds the one constant buffer word added directly into the low address, which is the base
/// pointer even when other constant buffer reads feed the computed offset
std::optional<StorageBufferAddr> TrackAddend(const IR::Value& value) {
    std::optional<StorageBufferAddr> result;
    bool ambiguous{};
    // Explicit stack, not recursion: a long IAdd32 chain would take one host frame per addition
    // (the same overflow as CollectIteratorWords). Pushing Arg(1) first keeps Arg(0) first.
    std::vector<IR::Value> pending{value};
    while (!pending.empty() && !ambiguous) {
        const IR::Value term{pending.back()};
        pending.pop_back();
        if (term.IsImmediate()) {
            continue;
        }
        const IR::Inst* const inst{term.InstRecursive()};
        if (inst->GetOpcode() == IR::Opcode::IAdd32) {
            pending.push_back(inst->Arg(1));
            pending.push_back(inst->Arg(0));
            continue;
        }
        if (inst->GetOpcode() != IR::Opcode::GetCbufU32 || !inst->Arg(0).IsImmediate() ||
            !inst->Arg(1).IsImmediate() || !Common::IsAligned(inst->Arg(1).U32(), 8)) {
            continue;
        }
        const StorageBufferAddr found{.index = inst->Arg(0).U32(), .offset = inst->Arg(1).U32()};
        ambiguous = result.has_value();
        result = found;
    }
    return ambiguous ? std::nullopt : result;
}

/// Returns the constant buffer word an instruction reads, including one half of a 64-bit read
std::optional<StorageBufferAddr> CbufWord(const IR::Inst* inst) {
    if (inst->GetOpcode() == IR::Opcode::CompositeExtractU32x2 && !inst->Arg(0).IsImmediate()) {
        const IR::Inst* const vector{inst->Arg(0).InstRecursive()};
        if (vector->GetOpcode() != IR::Opcode::GetCbufU32x2 || !vector->Arg(0).IsImmediate() ||
            !vector->Arg(1).IsImmediate()) {
            return std::nullopt;
        }
        return StorageBufferAddr{
            .index = vector->Arg(0).U32(),
            .offset = vector->Arg(1).U32() + inst->Arg(1).U32() * 4,
        };
    }
    if (inst->GetOpcode() != IR::Opcode::GetCbufU32 || !inst->Arg(0).IsImmediate() ||
        !inst->Arg(1).IsImmediate()) {
        return std::nullopt;
    }
    return StorageBufferAddr{.index = inst->Arg(0).U32(), .offset = inst->Arg(1).U32()};
}

struct TrackingConditions {
    using Predicate = std::pair<IR::Value, bool>;

    struct Scope {
        Predicate condition;
        IR::Block* header;
        IR::Block* merge;
    };
    std::unordered_map<const IR::Inst*, IR::Block*> owners;
    std::unordered_map<const IR::Inst*, IR::Block*> loads; ///< Blocks of the 64-bit loads
    std::unordered_map<IR::Block*, std::vector<Scope>> scopes;
    std::unordered_map<IR::Block*, std::vector<Scope>> merges;
    std::unordered_map<IR::Block*, IR::Block*> loops;
    IR::Block* current{};
    using BitKey = std::tuple<const IR::Inst*, u32, const IR::Inst*, int>;
    mutable std::map<BitKey, std::optional<Predicate>> bit_cache;

    explicit TrackingConditions(IR::Program& program) {
        for (IR::Block* block : program.post_order_blocks) {
            for (IR::Inst& inst : block->Instructions()) {
                if (inst.GetOpcode() == IR::Opcode::Phi) {
                    owners.emplace(&inst, block);
                } else if (inst.GetOpcode() == IR::Opcode::LoadGlobal64) {
                    loads.emplace(&inst, block);
                }
            }
        }
        std::vector<Scope> active;
        std::vector<IR::Block*> loop_stack;
        IR::Block* previous{};
        for (const auto& node : program.syntax_list) {
            switch (node.type) {
            case IR::AbstractSyntaxNode::Type::Block:
                previous = node.data.block;
                scopes[previous] = active;
                loops[previous] = loop_stack.empty() ? nullptr : loop_stack.back();
                break;
            case IR::AbstractSyntaxNode::Type::If: {
                bit_cache.clear();
                const Scope scope{Literal(node.data.if_node.cond), previous,
                                  node.data.if_node.merge};
                merges[scope.merge].push_back(scope);
                active.push_back(scope);
                break;
            }
            case IR::AbstractSyntaxNode::Type::EndIf:
                active.pop_back();
                break;
            case IR::AbstractSyntaxNode::Type::Loop:
                loop_stack.push_back(node.data.loop.body);
                break;
            case IR::AbstractSyntaxNode::Type::Repeat:
                loop_stack.pop_back();
                break;
            default:
                break;
            }
        }
    }

    static std::optional<bool> Constant(Predicate value) {
        if (value.first.IsImmediate() && value.first.Type() == IR::Type::U1) {
            return value.first.U1() == value.second;
        }
        return std::nullopt;
    }

    std::optional<Predicate> Bit(IR::Value value, u32 bit, u32 depth,
                                 std::optional<Predicate> assumed = {}) const {
        if (value.IsImmediate())
            return BitImpl(value, bit, depth, assumed);
        const BitKey key{
            value.InstRecursive(), bit, assumed ? assumed->first.TryInstRecursive() : nullptr,
            assumed
                ? (Constant(*assumed).has_value() ? 4 + *Constant(*assumed) : 1 + assumed->second)
                : 0};
        if (const auto found = bit_cache.find(key); found != bit_cache.end())
            return found->second;
        bit_cache[key] = std::nullopt;
        const auto result = BitImpl(value, bit, depth, assumed);
        bit_cache[key] = result;
        return result;
    }

    std::optional<Predicate> BitImpl(IR::Value value, u32 bit, u32 depth,
                                     std::optional<Predicate> assumed) const {
        if (bit >= 32 || depth == 0) {
            return std::nullopt;
        }
        if (value.IsImmediate()) {
            return Predicate{IR::Value{((value.U32() >> bit) & 1) != 0}, true};
        }
        const auto* inst = value.InstRecursive();
        if (inst->GetOpcode() == IR::Opcode::Phi && inst->NumArgs() == 2) {
            const auto owner = owners.find(inst);
            if (owner != owners.end()) {
                const auto merge = merges.find(owner->second);
                if (merge != merges.end() && merge->second.size() == 1) {
                    const auto& branch = merge->second.front();
                    size_t bypass = inst->PhiBlock(0) == branch.header ? 0 : 1;
                    if (inst->PhiBlock(bypass) == branch.header &&
                        inst->PhiBlock(1 - bypass)->GetOrder() < owner->second->GetOrder()) {
                        if (assumed && assumed->first == branch.condition.first) {
                            const bool take_body = assumed->second == branch.condition.second;
                            return Bit(inst->Arg(take_body ? 1 - bypass : bypass), bit, depth - 1,
                                       assumed);
                        }
                        auto false_guard = branch.condition;
                        false_guard.second = !false_guard.second;
                        const auto no = Bit(inst->Arg(bypass), bit, depth - 1, false_guard);
                        const auto yes =
                            Bit(inst->Arg(1 - bypass), bit, depth - 1, branch.condition);
                        if (no && yes) {
                            if (*no == *yes)
                                return no;
                            const auto nc = Constant(*no);
                            const auto yc = Constant(*yes);
                            if (nc && yc) {
                                if (*nc == *yc)
                                    return Predicate{IR::Value{*yc}, true};
                                auto result = branch.condition;
                                result.second = result.second == *yc;
                                return result;
                            }
                        }
                    }
                }
            }
            return std::nullopt;
        }
        if (inst->GetOpcode() == IR::Opcode::SelectU32) {
            const auto yes = Bit(inst->Arg(1), bit, depth - 1, assumed);
            const auto no = Bit(inst->Arg(2), bit, depth - 1, assumed);
            if (yes && no) {
                if (*yes == *no)
                    return yes;
                const auto yc = Constant(*yes);
                const auto nc = Constant(*no);
                if (yc && nc) {
                    if (*nc == *yc)
                        return Predicate{IR::Value{*yc}, true};
                    auto cond = Literal(inst->Arg(0), depth - 1);
                    cond.second = cond.second == *yc;
                    return cond;
                }
            }
        }
        if (inst->GetOpcode() == IR::Opcode::BitwiseOr32 ||
            inst->GetOpcode() == IR::Opcode::BitwiseAnd32) {
            const auto lhs = Bit(inst->Arg(0), bit, depth - 1, assumed);
            const auto rhs = Bit(inst->Arg(1), bit, depth - 1, assumed);
            const bool is_or = inst->GetOpcode() == IR::Opcode::BitwiseOr32;
            if (lhs) {
                if (const auto c = Constant(*lhs))
                    return *c == is_or ? lhs : rhs;
            }
            if (rhs) {
                if (const auto c = Constant(*rhs))
                    return *c == is_or ? rhs : lhs;
            }
        }
        if (inst->GetOpcode() == IR::Opcode::BitFieldUExtract && inst->Arg(1).IsImmediate() &&
            inst->Arg(2).IsImmediate()) {
            if (bit >= inst->Arg(2).U32())
                return Predicate{IR::Value{false}, true};
            return Bit(inst->Arg(0), bit + inst->Arg(1).U32(), depth - 1, assumed);
        }
        return std::nullopt;
    }

    Predicate Literal(IR::Value value, u32 depth = 256) const {
        value = value.Resolve();
        if (value.IsImmediate() || depth == 0) {
            return {value, true};
        }
        const auto* inst = value.InstRecursive();
        switch (inst->GetOpcode()) {
        case IR::Opcode::ConditionRef:
            return Literal(inst->Arg(0), depth - 1);
        case IR::Opcode::LogicalNot: {
            auto result = Literal(inst->Arg(0), depth - 1);
            result.second = !result.second;
            return result;
        }
        case IR::Opcode::SelectU1: {
            if (const auto c = Constant(Literal(inst->Arg(0), depth - 1))) {
                return Literal(inst->Arg(*c ? 1 : 2), depth - 1);
            }
            break;
        }
        case IR::Opcode::IEqual:
        case IR::Opcode::INotEqual:
            if (!inst->Arg(1).IsImmediate() || inst->Arg(1).U32() != 0) {
                break;
            }
            [[fallthrough]];
        case IR::Opcode::GetZeroFromOp: {
            const bool is_zero = inst->GetOpcode() != IR::Opcode::INotEqual;
            const auto input = inst->Arg(0).Resolve();
            if (input.IsImmediate() && input.Type() == IR::Type::U32) {
                return {IR::Value{input.U32() == 0}, is_zero};
            }
            if (!input.IsImmediate()) {
                const auto* extract = input.InstRecursive();
                if (extract->GetOpcode() == IR::Opcode::BitwiseAnd32) {
                    for (size_t arg = 0; arg < 2; ++arg) {
                        const auto mask = extract->Arg(arg).Resolve();
                        if (mask.IsImmediate() && std::has_single_bit(mask.U32())) {
                            if (auto result = Bit(extract->Arg(1 - arg),
                                                  std::countr_zero(mask.U32()), depth - 1)) {
                                result->second = result->second != is_zero;
                                return *result;
                            }
                        }
                    }
                }
                if (extract->GetOpcode() == IR::Opcode::BitFieldUExtract &&
                    extract->Arg(2).IsImmediate() && extract->Arg(2).U32() == 1) {
                    if (auto result = Bit(input, 0, depth - 1)) {
                        result->second = result->second != is_zero;
                        return *result;
                    }
                }
            }
            break;
        }
        default:
            break;
        }
        return {IR::Value{const_cast<IR::Inst*>(inst)}, true};
    }

    bool IsBackEdge(const IR::Inst* phi, size_t arg) const {
        const auto owner = owners.find(phi);
        return owner != owners.end() && phi->PhiBlock(arg)->GetOrder() >= owner->second->GetOrder();
    }

    bool AllowsPhi(const IR::Inst* phi, size_t arg) const {
        const auto owner = owners.find(phi);
        if (owner == owners.end() || !loops.contains(owner->second) || !loops.contains(current) ||
            loops.at(owner->second) != loops.at(current)) {
            return true;
        }
        const auto merge = merges.find(owner->second);
        const auto current_scopes = scopes.find(current);
        if (merge == merges.end() || current_scopes == scopes.end()) {
            return true;
        }
        for (const auto& branch : merge->second) {
            const auto [condition, positive] = branch.condition;
            for (const auto& known : current_scopes->second) {
                const auto [known_condition, known_positive] = known.condition;
                if (condition != known_condition) {
                    continue;
                }
                const bool taken = positive == known_positive;
                const bool bypass = phi->PhiBlock(arg) == branch.header;
                if (bypass == taken) {
                    return false;
                }
            }
        }
        return true;
    }

    /// A condition that was kept as one bit of a word (a predicate stored and read again) as the
    /// condition itself: "-bit & 0xffffffff" is not zero exactly where the bit is set.
    Predicate Unpacked(Predicate condition) const {
        const auto value = condition.first.Resolve();
        if (value.IsImmediate()) {
            return condition;
        }
        const auto* const compare = value.InstRecursive();
        const bool is_equal = compare->GetOpcode() == IR::Opcode::IEqual;
        if ((!is_equal && compare->GetOpcode() != IR::Opcode::INotEqual) ||
            !compare->Arg(1).IsImmediate() || compare->Arg(1).U32() != 0) {
            return condition;
        }
        IR::Value word = compare->Arg(0).Resolve();
        for (u32 depth = 0; depth < 8 && !word.IsImmediate(); ++depth) {
            const auto* const inst = word.InstRecursive();
            if (inst->GetOpcode() == IR::Opcode::INeg32) {
                word = inst->Arg(0).Resolve();
                continue;
            }
            if (inst->GetOpcode() != IR::Opcode::BitwiseAnd32) {
                break;
            }
            const auto all = [&](size_t arg) {
                const auto mask = inst->Arg(arg).Resolve();
                return mask.IsImmediate() && mask.U32() == ~u32{0};
            };
            if (!all(0) && !all(1)) {
                break;
            }
            word = inst->Arg(all(0) ? 1 : 0).Resolve();
        }
        if (word.IsImmediate() ||
            word.InstRecursive()->GetOpcode() != IR::Opcode::BitFieldUExtract ||
            !word.InstRecursive()->Arg(2).IsImmediate() ||
            word.InstRecursive()->Arg(2).U32() != 1) {
            return condition;
        }
        auto bit = Bit(word, 0, 256);
        if (!bit) {
            return condition;
        }
        bit->second = bit->second == (condition.second != is_equal);
        return *bit;
    }

    /// Whether a load can never have read the address that a phi took from this argument: the load stands
    /// in a branch on the very condition whose other arm the argument comes from. Only for the plain join
    /// of one branch (as BitImpl): with several at one block an argument need not belong to this one.
    bool RulesOut(const IR::Inst* phi, size_t arg, const IR::Inst* load) const {
        const auto at = loads.find(load);
        const auto owner = owners.find(phi);
        if (at == loads.end() || owner == owners.end() || phi->NumArgs() != 2) {
            return false;
        }
        const auto merge = merges.find(owner->second);
        if (merge == merges.end() || merge->second.size() != 1 ||
            (phi->PhiBlock(0) == merge->second.front().header) ==
                (phi->PhiBlock(1) == merge->second.front().header)) {
            return false;
        }
        const auto scope = scopes.find(at->second);
        if (scope == scopes.end() || !loops.contains(owner->second) ||
            !loops.contains(at->second) || loops.at(owner->second) != loops.at(at->second)) {
            return false;
        }
        const auto& branch = merge->second.front();
        const auto [condition, positive] = Unpacked(branch.condition);
        if (condition.IsImmediate()) {
            return false;
        }
        const bool bypass = phi->PhiBlock(arg) == branch.header;
        return std::ranges::any_of(scope->second, [&](const Scope& known) {
            const auto [known_condition, known_positive] = Unpacked(known.condition);
            return known_condition == condition && (positive == known_positive) == bypass;
        });
    }
};

/// Bounds of written storage offsets (StorageBufferDescriptor::written_bound): unsigned interval
/// programs (WriteBoundOp) over constants, constant buffer words, the binding's own pointer,
/// workgroup, invocation and lane ids. Early exits at the top level of the program,
/// `if (v >= x) return;`, bound v by x - 1 in every block after them: no path reaches those
/// blocks with the condition true.
class WriteBoundContext {
public:
    /// `single_lane`: a geometry program after GeometryCompactionPass, on a host that runs each
    /// invocation in a subgroup of its own; `dead_args`: phi arguments no invocation takes then.
    explicit WriteBoundContext(const IR::Program& program, bool single_lane_ = false,
                               std::span<const std::pair<const IR::Inst*, size_t>> dead_args_ = {})
        : workgroup_size{program.workgroup_size}, stage{program.stage},
          compute{program.stage == Stage::Compute}, invocations{program.invocations},
          single_lane{single_lane_}, dead_args{dead_args_} {
        const auto& list{program.syntax_list};
        size_t depth{};
        for (size_t index = 0; index < list.size(); ++index) {
            const auto& node{list[index]};
            switch (node.type) {
            case IR::AbstractSyntaxNode::Type::Block:
                order.emplace(node.data.block, index);
                break;
            case IR::AbstractSyntaxNode::Type::If:
                if (depth == 0) {
                    AddGuard(list, index);
                }
                ++depth;
                break;
            case IR::AbstractSyntaxNode::Type::Loop:
                ++depth;
                break;
            case IR::AbstractSyntaxNode::Type::EndIf:
            case IR::AbstractSyntaxNode::Type::Repeat:
                depth = depth > 0 ? depth - 1 : 0;
                break;
            default:
                break;
            }
        }
    }

    /// The program giving the end of a write to `buffer`, at low address word `low` plus
    /// `imm_offset`, from the binding's aligned base; nothing when it is unbounded, with the reason
    /// in `reject` (WRITE_BOUND_REJECT_*). conditions.current must be the write's block: phi
    /// arguments its enclosing branches rule out are skipped (TrackingConditions::AllowsPhi).
    std::optional<std::vector<u32>> WriteEnd(const IR::Block& block, const IR::U32& low,
                                             s32 imm_offset, u32 bytes, StorageBufferAddr buffer,
                                             const TrackingConditions& conditions,
                                             u32& reject) const {
        const auto it{order.find(&block)};
        if (bytes == 0 || it == order.end()) {
            reject = WRITE_BOUND_REJECT_STAGE;
            return std::nullopt;
        }
        Emitter emitter{*this, conditions, it->second, buffer};
        if (!emitter.Emit(low)) {
            reject = emitter.reject != 0 ? emitter.reject : WRITE_BOUND_REJECT_SIZE;
            return std::nullopt;
        }
        emitter.Op(WriteBoundOp::End, static_cast<u32>(imm_offset), bytes);
        if (emitter.out.size() > MaxWords) {
            reject = WRITE_BOUND_REJECT_SIZE;
            return std::nullopt;
        }
        return std::move(emitter.out);
    }

private:
    static constexpr size_t MaxWords = 256;
    static constexpr int MaxDepth = 48;
    /// Emit calls per write at most: AND and UMIN try both operands.
    static constexpr u32 MaxSteps = 4096;
    /// Lanes of a host subgroup, at most (the guest warp is 32; hosts have up to 128).
    static constexpr u32 MaxLane = 127;

    struct Guard {
        const IR::Inst* value;
        IR::Value limit;
        bool inclusive; ///< value <= limit; otherwise value < limit
        size_t after;   ///< syntax index of the EndIf
    };

    void AddGuard(const IR::AbstractSyntaxList& list, size_t if_index) {
        // The body: only blocks and a return, then the EndIf.
        bool returns{};
        size_t index{if_index + 1};
        for (; index < list.size(); ++index) {
            const auto type{list[index].type};
            if (type == IR::AbstractSyntaxNode::Type::Block) {
                continue;
            }
            if (type == IR::AbstractSyntaxNode::Type::Return) {
                returns = true;
                continue;
            }
            break;
        }
        if (!returns || index >= list.size() ||
            list[index].type != IR::AbstractSyntaxNode::Type::EndIf) {
            return;
        }
        // Exits when the condition holds: after it, its negation does.
        IR::Value cond{list[if_index].data.if_node.cond.Resolve()};
        bool negated{};
        while (!cond.IsImmediate()) {
            const IR::Opcode opcode{cond.InstRecursive()->GetOpcode()};
            if (opcode == IR::Opcode::LogicalNot) {
                negated = !negated;
            } else if (opcode != IR::Opcode::ConditionRef) {
                break;
            }
            cond = cond.InstRecursive()->Arg(0).Resolve();
        }
        if (cond.IsImmediate()) {
            return;
        }
        const IR::Inst* const compare{cond.InstRecursive()};
        // After the exit: lhs < rhs or lhs <= rhs. Only these unsigned compares have the two
        // operands read below.
        std::optional<bool> inclusive;
        switch (compare->GetOpcode()) {
        case IR::Opcode::UGreaterThanEqual: // exits on lhs >= rhs
            if (!negated) inclusive = false;
            break;
        case IR::Opcode::UGreaterThan: // exits on lhs > rhs
            if (!negated) inclusive = true;
            break;
        case IR::Opcode::ULessThan: // exits on !(lhs < rhs)
            if (negated) inclusive = false;
            break;
        case IR::Opcode::ULessThanEqual: // exits on !(lhs <= rhs)
            if (negated) inclusive = true;
            break;
        default:
            break;
        }
        if (!inclusive) {
            return;
        }
        const IR::Value lhs{compare->Arg(0).Resolve()};
        const IR::Value rhs{compare->Arg(1).Resolve()};
        if (lhs.IsImmediate()) {
            return;
        }
        guards.push_back({lhs.InstRecursive(), rhs, *inclusive, index});
    }

    struct Emitter {
        const WriteBoundContext& context;
        const TrackingConditions& conditions;
        size_t position;
        StorageBufferAddr buffer;
        std::vector<u32> out;
        std::unordered_set<const IR::Inst*> visiting;
        int depth{};
        u32 steps{};
        /// The last failure (WRITE_BOUND_REJECT_*): the one that ends the walk when it fails.
        u32 reject{};

        void Op(WriteBoundOp op) {
            out.push_back(static_cast<u32>(op));
        }
        void Op(WriteBoundOp op, u32 word) {
            out.push_back(static_cast<u32>(op));
            out.push_back(word);
        }
        void Op(WriteBoundOp op, u32 first, u32 second) {
            out.push_back(static_cast<u32>(op));
            out.push_back(first);
            out.push_back(second);
        }
        bool Reject(const IR::Inst& inst) {
            reject = static_cast<u32>(inst.GetOpcode()) + 1;
            return false;
        }

        bool Emit(const IR::Value& raw) {
            if (out.size() > MaxWords || depth > MaxDepth || ++steps > MaxSteps) {
                reject = WRITE_BOUND_REJECT_SIZE;
                return false;
            }
            const IR::Value value{raw.Resolve()};
            if (value.IsImmediate()) {
                if (value.Type() != IR::Type::U32) {
                    reject = WRITE_BOUND_REJECT_IMMEDIATE;
                    return false;
                }
                Op(WriteBoundOp::Const, value.U32());
                return true;
            }
            const IR::Inst* const inst{value.InstRecursive()};
            if (!visiting.insert(inst).second) {
                reject = WRITE_BOUND_REJECT_LOOP; // a cycle through a loop phi
                return false;
            }
            ++depth;
            const size_t mark{out.size()};
            bool bounded{EmitInst(*inst)};
            if (!bounded) {
                out.resize(mark);
            }
            // Early exits that dominate the write bound this value too.
            for (const Guard& guard : context.guards) {
                if (guard.value != inst || guard.after >= position) {
                    continue;
                }
                const size_t before{out.size()};
                if (!bounded) {
                    Op(WriteBoundOp::Unknown);
                }
                if (!Emit(guard.limit)) {
                    out.resize(before);
                    continue;
                }
                Op(WriteBoundOp::Clamp, guard.inclusive ? 0U : 1U);
                bounded = true;
            }
            --depth;
            visiting.erase(inst);
            return bounded;
        }

        bool Binary(const IR::Inst& inst, WriteBoundOp op) {
            if (!Emit(inst.Arg(0)) || !Emit(inst.Arg(1))) {
                return false;
            }
            Op(op);
            return true;
        }

        /// x & y and min(x, y) are at most either operand: one bounded operand is enough, the
        /// other is unknown.
        bool AtMostEither(const IR::Inst& inst, WriteBoundOp op) {
            bool any{};
            for (size_t arg = 0; arg < 2; ++arg) {
                const size_t mark{out.size()};
                if (Emit(inst.Arg(arg))) {
                    any = true;
                } else {
                    out.resize(mark);
                    Op(WriteBoundOp::Unknown);
                }
            }
            if (!any) {
                return false;
            }
            Op(op);
            return true;
        }

        /// A constant buffer word: the binding's own pointer (as the binding read it), or a word
        /// of the dispatch's uniform buffer.
        void Word(u32 index, u32 offset) {
            if (buffer.indirect == ~0U && index == buffer.index && offset == buffer.offset) {
                Op(WriteBoundOp::Base, index, offset);
            } else {
                Op(WriteBoundOp::Cbuf, index, offset);
            }
        }

        bool EmitInst(const IR::Inst& inst) {
            switch (inst.GetOpcode()) {
            case IR::Opcode::GetCbufU32:
                if (!inst.Arg(0).IsImmediate() || !inst.Arg(1).IsImmediate()) {
                    return Reject(inst);
                }
                Word(inst.Arg(0).U32(), inst.Arg(1).U32());
                return true;
            case IR::Opcode::CompositeExtractU32x2: {
                // One word of a 64-bit constant buffer read.
                const IR::Value vector{inst.Arg(0).Resolve()};
                const IR::Value element{inst.Arg(1).Resolve()};
                if (vector.IsImmediate() || !element.IsImmediate() || element.U32() >= 2) {
                    return Reject(inst);
                }
                const IR::Inst& read{*vector.InstRecursive()};
                if (read.GetOpcode() != IR::Opcode::GetCbufU32x2 || !read.Arg(0).IsImmediate() ||
                    !read.Arg(1).IsImmediate()) {
                    return Reject(read);
                }
                Word(read.Arg(0).U32(), read.Arg(1).U32() + element.U32() * 4);
                return true;
            }
            case IR::Opcode::IAdd32:
                return Binary(inst, WriteBoundOp::Add);
            case IR::Opcode::ISub32:
                return Binary(inst, WriteBoundOp::Sub);
            case IR::Opcode::IMul32:
                return Binary(inst, WriteBoundOp::Mul);
            case IR::Opcode::BitwiseOr32:
                return Binary(inst, WriteBoundOp::Or);
            case IR::Opcode::BitwiseXor32:
                return Binary(inst, WriteBoundOp::Xor);
            case IR::Opcode::UMax32:
                return Binary(inst, WriteBoundOp::UMax);
            case IR::Opcode::BitwiseAnd32:
                return AtMostEither(inst, WriteBoundOp::And);
            case IR::Opcode::UMin32:
                return AtMostEither(inst, WriteBoundOp::UMin);
            case IR::Opcode::SelectU32:
                if (!Emit(inst.Arg(1)) || !Emit(inst.Arg(2))) {
                    return false;
                }
                Op(WriteBoundOp::Hull);
                return true;
            case IR::Opcode::ShiftLeftLogical32: {
                const IR::Value shift{inst.Arg(1).Resolve()};
                if (!shift.IsImmediate() || shift.U32() >= 32) {
                    return Reject(inst);
                }
                if (!Emit(inst.Arg(0))) {
                    return false;
                }
                Op(WriteBoundOp::Shl, shift.U32());
                return true;
            }
            case IR::Opcode::ShiftRightLogical32: {
                if (!Emit(inst.Arg(0))) {
                    return false;
                }
                const IR::Value shift{inst.Arg(1).Resolve()};
                if (shift.IsImmediate() && shift.U32() < 32) {
                    Op(WriteBoundOp::Shr, shift.U32());
                } else {
                    // x >> s <= x
                    Op(WriteBoundOp::Unknown);
                    Op(WriteBoundOp::And);
                }
                return true;
            }
            case IR::Opcode::BitFieldUExtract: {
                const IR::Value offset{inst.Arg(1).Resolve()};
                const IR::Value count{inst.Arg(2).Resolve()};
                if (!offset.IsImmediate() || !count.IsImmediate() || offset.U32() >= 32 ||
                    count.U32() > 32 - offset.U32()) {
                    return Reject(inst);
                }
                const size_t mark{out.size()};
                if (!Emit(inst.Arg(0))) {
                    out.resize(mark);
                    Op(WriteBoundOp::Unknown); // still at most the field's mask
                }
                Op(WriteBoundOp::Bfe, offset.U32(), count.U32());
                return true;
            }
            case IR::Opcode::BitFieldInsert: {
                const IR::Value offset{inst.Arg(2).Resolve()};
                const IR::Value count{inst.Arg(3).Resolve()};
                if (!offset.IsImmediate() || !count.IsImmediate() || offset.U32() >= 32 ||
                    count.U32() > 32 - offset.U32()) {
                    return Reject(inst);
                }
                if (!Emit(inst.Arg(0)) || !Emit(inst.Arg(1))) {
                    return false;
                }
                Op(WriteBoundOp::Bfi, offset.U32(), count.U32());
                return true;
            }
            case IR::Opcode::Phi: {
                // Arguments from paths the write's own branches exclude do not reach it (an
                // undefined value from the path where the store is skipped).
                bool any{};
                for (size_t arg = 0; arg < inst.NumArgs(); ++arg) {
                    if (!conditions.AllowsPhi(&inst, arg) || context.IsDead(&inst, arg)) {
                        continue;
                    }
                    if (!Emit(inst.Arg(arg))) {
                        return false;
                    }
                    if (any) {
                        Op(WriteBoundOp::Hull);
                    }
                    any = true;
                }
                return any ? true : Reject(inst);
            }
            case IR::Opcode::CompositeExtractU32x3: {
                const IR::Value vector{inst.Arg(0).Resolve()};
                const IR::Value element{inst.Arg(1).Resolve()};
                if (vector.IsImmediate() || !element.IsImmediate() || element.U32() >= 3) {
                    return Reject(inst);
                }
                const u32 axis{element.U32()};
                switch (vector.InstRecursive()->GetOpcode()) {
                case IR::Opcode::WorkgroupId:
                    if (!context.compute) {
                        return Reject(*vector.InstRecursive()); // a draw has no grid
                    }
                    Op(WriteBoundOp::Grid, axis);
                    return true;
                case IR::Opcode::LocalInvocationId:
                    if (context.workgroup_size[axis] == 0 ||
                        (!context.compute && context.stage != Stage::Mesh &&
                         context.stage != Stage::Task)) {
                        return Reject(*vector.InstRecursive());
                    }
                    Op(WriteBoundOp::Range, context.workgroup_size[axis] - 1);
                    return true;
                default:
                    return Reject(*vector.InstRecursive());
                }
            }
            case IR::Opcode::LaneId:
                Op(WriteBoundOp::Range, MaxLane);
                return true;
            case IR::Opcode::BitCount32:
                // Alone in its subgroup an invocation counts at most its own vote.
                if (!context.CountsOwnVote(inst.Arg(0))) {
                    return Reject(inst);
                }
                Op(WriteBoundOp::Range, 1);
                return true;
            case IR::Opcode::ShuffleIndex:
                // Alone in its subgroup an invocation gets its own value back (EmitShuffleIndex).
                return context.single_lane ? Emit(inst.Arg(0)) : Reject(inst);
            case IR::Opcode::InvocationId:
                if (context.stage != Stage::Geometry || context.invocations == 0) {
                    return Reject(inst);
                }
                Op(WriteBoundOp::Range, context.invocations - 1);
                return true;
            case IR::Opcode::GetAttributeU32: {
                // The vertex index and instance id of a vertex program, a geometry program's input
                // primitive (the host knows them for the draw: WriteBoundOp::Vertex, Instance,
                // Primitive).
                const IR::Value attribute{inst.Arg(0)};
                if (context.stage == Stage::Geometry && attribute.IsImmediate() &&
                    attribute.Attribute() == IR::Attribute::PrimitiveId) {
                    Op(WriteBoundOp::Primitive);
                    return true;
                }
                const bool vertex{context.stage == Stage::VertexA ||
                                  context.stage == Stage::VertexB};
                if (!vertex || !attribute.IsImmediate()) {
                    return Reject(inst);
                }
                if (attribute.Attribute() == IR::Attribute::VertexId) {
                    Op(WriteBoundOp::Vertex);
                    return true;
                }
                if (attribute.Attribute() == IR::Attribute::InstanceId) {
                    Op(WriteBoundOp::Instance);
                    return true;
                }
                return Reject(inst);
            }
            default:
                return Reject(inst);
            }
        }
    };

    [[nodiscard]] bool IsDead(const IR::Inst* phi, size_t arg) const {
        return std::ranges::find(dead_args, std::pair{phi, arg}) != dead_args.end();
    }

    /// The value is a subgroup vote, or one masked: with a single lane bit 0 alone can be set.
    [[nodiscard]] bool CountsOwnVote(const IR::Value& raw) const {
        const IR::Value value{raw.Resolve()};
        if (!single_lane || value.IsImmediate()) {
            return false;
        }
        const IR::Inst* const inst{value.InstRecursive()};
        return inst->GetOpcode() == IR::Opcode::SubgroupBallot ||
               (inst->GetOpcode() == IR::Opcode::BitwiseAnd32 &&
                (CountsOwnVote(inst->Arg(0)) || CountsOwnVote(inst->Arg(1))));
    }

    std::unordered_map<const IR::Block*, size_t> order;
    std::vector<Guard> guards;
    std::array<u32, 3> workgroup_size;
    Stage stage;
    bool compute;
    u32 invocations;
    bool single_lane;
    std::span<const std::pair<const IR::Inst*, size_t>> dead_args;
};

/// Visits the constant buffer words summed into a value, nearest first, looking through phis
template <typename Func>
void ForEachSummedWord(const IR::Value& value, Func&& func,
                       const TrackingConditions* conditions = nullptr) {
    std::deque<std::tuple<IR::Value, u32, bool>> queue{{value, 0, true}};
    std::array<std::unordered_set<const IR::Inst*>, 2> visited;
    while (!queue.empty()) {
        const auto [term, depth, same_iteration] = queue.front();
        queue.pop_front();
        if (term.IsImmediate()) {
            continue;
        }
        const IR::Inst* const inst{term.InstRecursive()};
        if (!visited[same_iteration].insert(inst).second) {
            continue;
        }
        if (const auto word{CbufWord(inst)}) {
            func(*word, depth);
            continue;
        }
        if (inst->GetOpcode() == IR::Opcode::IAdd32 || inst->GetOpcode() == IR::Opcode::Phi ||
            inst->GetOpcode() == IR::Opcode::SelectU32) {
            for (size_t arg = inst->GetOpcode() == IR::Opcode::SelectU32 ? 1 : 0;
                 arg < inst->NumArgs(); ++arg) {
                if (inst->GetOpcode() == IR::Opcode::Phi && conditions && same_iteration &&
                    !conditions->AllowsPhi(inst, arg)) {
                    continue;
                }
                const bool next_iteration =
                    same_iteration && !(conditions && inst->GetOpcode() == IR::Opcode::Phi &&
                                        conditions->IsBackEdge(inst, arg));
                queue.emplace_back(inst->Arg(arg), depth + 1, next_iteration);
            }
        }
    }
}

struct WordSum {
    StorageBufferSet words;
    u32 count{};
    u32 budget{64};
    bool reaches_loop{};
};

/// Collects the constant buffer words of an addition tree and returns false when another value
/// feeds it. Reaching the phi given as the loop variable is recorded in the sum.
bool SumWords(const IR::Value& value, const IR::Inst* loop, WordSum& sum) {
    if (value.IsImmediate()) {
        return true;
    }
    if (sum.budget == 0) {
        return false;
    }
    --sum.budget;
    const IR::Inst* const inst{value.InstRecursive()};
    if (inst == loop) {
        sum.reaches_loop = true;
        return false;
    }
    if (const auto word{CbufWord(inst)}) {
        sum.words.insert(*word);
        ++sum.count;
        return true;
    }
    if (inst->GetOpcode() != IR::Opcode::IAdd32) {
        return false;
    }
    const bool lhs{SumWords(inst->Arg(0), loop, sum)};
    if (!lhs && !loop) {
        return false;
    }
    const bool rhs{SumWords(inst->Arg(1), loop, sum)};
    return lhs && rhs;
}

/// Finds the constant buffer words that step strided iterators (CUTLASS-style kernel parameters):
/// words added to a loop-carried value on its back edge, and words summed with two or more other
/// words into an offset table. A base pointer is neither.
StorageBufferSet CollectIteratorWords(IR::Program& program) {
    StorageBufferSet result;
    for (IR::Block* const block : program.post_order_blocks) {
        for (IR::Inst& inst : block->Instructions()) {
            if (inst.GetOpcode() == IR::Opcode::Phi) {
                for (size_t arg = 0; arg < inst.NumArgs(); ++arg) {
                    WordSum sum;
                    SumWords(inst.Arg(arg), &inst, sum);
                    if (sum.reaches_loop) {
                        result.insert(sum.words.begin(), sum.words.end());
                    }
                }
            } else if (inst.GetOpcode() == IR::Opcode::IAdd32) {
                WordSum sum;
                if (SumWords(IR::Value{&inst}, nullptr, sum) && sum.words.size() >= 3) {
                    result.insert(sum.words.begin(), sum.words.end());
                }
            }
        }
    }
    std::unordered_map<const IR::Inst*, u32> indices;
    std::unordered_map<const IR::Inst*, u32> lowlinks;
    std::unordered_set<const IR::Inst*> on_stack;
    std::vector<const IR::Inst*> stack;
    u32 next_index{};
    struct VisitFrame {
        const IR::Inst* inst;
        size_t next_arg;
    };
    std::vector<VisitFrame> pending;
    const auto enter = [&](const IR::Inst* inst) {
        const u32 index = next_index++;
        indices[inst] = lowlinks[inst] = index;
        stack.push_back(inst);
        on_stack.insert(inst);
        pending.push_back({inst, inst->GetOpcode() == IR::Opcode::SelectU32 ? 1U : 0U});
    };
    const auto visit = [&](const IR::Inst* root) {
        if (indices.contains(root)) {
            return;
        }
        enter(root);
        while (!pending.empty()) {
            auto& frame = pending.back();
            const IR::Inst* inst = frame.inst;
            const auto op = inst->GetOpcode();
            const bool follows_args = op == IR::Opcode::IAdd32 || op == IR::Opcode::Phi ||
                                      op == IR::Opcode::SelectU32;
            if (follows_args && frame.next_arg < inst->NumArgs()) {
                const auto& arg = inst->Arg(frame.next_arg++);
                if (arg.IsImmediate()) {
                    continue;
                }
                const IR::Inst* next = arg.InstRecursive();
                if (!indices.contains(next)) {
                    enter(next);
                } else if (on_stack.contains(next)) {
                    lowlinks[inst] = std::min(lowlinks[inst], indices[next]);
                }
                continue;
            }
            pending.pop_back();
            if (!pending.empty()) {
                const IR::Inst* parent = pending.back().inst;
                lowlinks[parent] = std::min(lowlinks[parent], lowlinks[inst]);
            }
            if (lowlinks[inst] != indices[inst]) {
                continue;
            }
            std::vector<const IR::Inst*> component;
            const IR::Inst* member;
            do {
                member = stack.back();
                stack.pop_back();
                on_stack.erase(member);
                component.push_back(member);
            } while (member != inst);
            if (component.size() < 2) {
                continue;
            }
            const std::unordered_set<const IR::Inst*> members(component.begin(), component.end());
            for (const IR::Inst* add : component) {
                if (add->GetOpcode() != IR::Opcode::IAdd32) {
                    continue;
                }
                for (size_t arg = 0; arg < add->NumArgs(); ++arg) {
                    const auto& term = add->Arg(arg);
                    if (!term.IsImmediate() && members.contains(term.InstRecursive())) {
                        continue;
                    }
                    ForEachSummedWord(term, [&](StorageBufferAddr word, u32) { result.insert(word); });
                }
            }
        }
    };
    for (IR::Block* block : program.post_order_blocks) {
        for (IR::Inst& inst : block->Instructions()) {
            if (inst.GetOpcode() == IR::Opcode::Phi) {
                visit(&inst);
            }
        }
    }
    return result;
}

/// Returns true when a condition reads a constant buffer word, as the carry out of an addition to
/// that word does
bool ReadsCbufWord(const IR::Value& condition, StorageBufferAddr word) {
    std::deque<IR::Value> queue{condition};
    std::unordered_set<const IR::Inst*> visited;
    while (!queue.empty() && visited.size() < 64) {
        const IR::Value value{queue.front()};
        queue.pop_front();
        if (value.IsImmediate()) {
            continue;
        }
        const IR::Inst* const inst{value.InstRecursive()};
        if (!visited.insert(inst).second) {
            continue;
        }
        if (CbufWord(inst) == word) {
            return true;
        }
        for (size_t arg = 0; arg < inst->NumArgs(); ++arg) {
            queue.push_back(inst->Arg(arg));
        }
    }
    return false;
}

/// Finds the 64-bit constant buffer pointers a global atomic's address is based on: the whole
/// address apart from an immediate offset, or a 64-bit sum whose high half adds the pointer's high
/// word and the carry out of its low word. An atomic has no global fallback, so such a pointer is a
/// buffer even while it is unmapped. A 32-bit scalar added to a pointer carries nothing.
StorageBufferSet CollectAtomicPointers(IR::Program& program) {
    const auto word = [](const IR::U32& value) {
        return value.IsImmediate() ? std::nullopt : CbufWord(value.InstRecursive());
    };
    StorageBufferSet result;
    for (IR::Block* const block : program.post_order_blocks) {
        for (IR::Inst& inst : block->Instructions()) {
            if (!IsGlobalMemoryWrite(inst) || inst.Type() == IR::Type::Void) {
                continue;
            }
            const std::optional<LowAddrInfo> addr{TrackLowAddress(&inst)};
            if (!addr) {
                continue;
            }
            const std::optional<StorageBufferAddr> low{word(addr->value)};
            if (low && Common::IsAligned(low->offset, 8) &&
                word(addr->high) ==
                    StorageBufferAddr{.index = low->index, .offset = low->offset + 4}) {
                result.insert(*low);
                continue;
            }
            StorageBufferSet high_words;
            small_vector<IR::Value, 2> carries;
            std::vector<IR::Value> pending{addr->high};
            std::unordered_set<const IR::Inst*> visited;
            while (!pending.empty()) {
                const IR::Value term{pending.back()};
                pending.pop_back();
                if (term.IsImmediate() || !visited.insert(term.InstRecursive()).second) {
                    continue;
                }
                const IR::Inst* const term_inst{term.InstRecursive()};
                if (const auto high_word{CbufWord(term_inst)}) {
                    high_words.insert(*high_word);
                    continue;
                }
                switch (term_inst->GetOpcode()) {
                case IR::Opcode::IAdd32:
                case IR::Opcode::Phi:
                    for (size_t arg = 0; arg < term_inst->NumArgs(); ++arg) {
                        pending.push_back(term_inst->Arg(arg));
                    }
                    break;
                case IR::Opcode::SelectU32:
                    if (term_inst->Arg(1).IsImmediate() && term_inst->Arg(2).IsImmediate()) {
                        carries.push_back(term_inst->Arg(0));
                    }
                    break;
                default:
                    break;
                }
            }
            if (carries.empty()) {
                continue;
            }
            ForEachSummedWord(addr->value, [&](StorageBufferAddr pointer, u32) {
                if (Common::IsAligned(pointer.offset, 8) &&
                    high_words.contains({.index = pointer.index, .offset = pointer.offset + 4}) &&
                    std::ranges::any_of(carries, [&](const IR::Value& carry) {
                        return ReadsCbufWord(carry, pointer);
                    })) {
                    result.insert(pointer);
                }
            });
        }
    }
    return result;
}

/// Finds the 64-bit constant buffer pointer summed into an address: its low word is summed into
/// the low half and its high word into the high half. Iterator steps and 32-bit scalars such as
/// strides and sizes are skipped. Competing bases require the legacy nearest-word fallback.
std::optional<StorageBufferAddr> TrackPointerAddend(const LowAddrInfo& addr,
                                                    const StorageBufferSet& iterator_words,
                                                    const TrackingConditions& conditions,
                                                    bool legacy_nearest = false) {
    StorageBufferSet high_words;
    ForEachSummedWord(
        addr.high, [&](StorageBufferAddr word, u32) { high_words.insert(word); }, &conditions);
    std::optional<StorageBufferAddr> result;
    u32 result_depth{};
    bool tied{};
    StorageBufferSet candidates;
    ForEachSummedWord(
        addr.value,
        [&](StorageBufferAddr word, u32 depth) {
            if (!Common::IsAligned(word.offset, 8) || iterator_words.contains(word) ||
                !high_words.contains({.index = word.index, .offset = word.offset + 4})) {
                return;
            }
            candidates.insert(word);
            if (!result || depth < result_depth) {
                result = word;
                result_depth = depth;
                tied = false;
            } else if (depth == result_depth && *result != word) {
                tied = true;
            }
        },
        &conditions);
    return tied || (!legacy_nearest && candidates.size() != 1) ? std::nullopt : result;
}

/// The first slot and stride of a pointer array read at a dynamic constant buffer offset:
/// (index << shift) + base or index * stride + base.
std::optional<std::pair<u32, u32>> DynamicPointerSlots(const IR::Value& offset) {
    const auto stride_of = [](const IR::Value& value) -> std::optional<u32> {
        if (value.IsImmediate()) {
            return std::nullopt;
        }
        const IR::Inst* const inst{value.InstRecursive()};
        if (inst->GetOpcode() == IR::Opcode::ShiftLeftLogical32 && inst->Arg(1).IsImmediate() &&
            inst->Arg(1).U32() < 16) {
            return 1U << inst->Arg(1).U32();
        }
        if (inst->GetOpcode() == IR::Opcode::IMul32 && inst->Arg(1).IsImmediate()) {
            return inst->Arg(1).U32();
        }
        return std::nullopt;
    };
    u32 base{};
    std::optional<u32> stride{stride_of(offset)};
    if (!stride && !offset.IsImmediate() &&
        offset.InstRecursive()->GetOpcode() == IR::Opcode::IAdd32) {
        const IR::Inst* const add{offset.InstRecursive()};
        for (size_t arg = 0; arg < 2 && !stride; ++arg) {
            if (add->Arg(arg ^ 1).IsImmediate()) {
                base = add->Arg(arg ^ 1).U32();
                stride = stride_of(add->Arg(arg));
            }
        }
    }
    if (!stride || *stride < 8 || !Common::IsAligned(*stride, 8)) {
        return std::nullopt;
    }
    return std::pair{base, *stride};
}

/// Slots of a pointer array read at a dynamic offset, following phis and selects of the offset.
/// A stride of zero is a single slot.
void CollectPointerSlots(const IR::Value& offset, small_vector<std::pair<u32, u32>, 4>& slots,
                         std::unordered_set<const IR::Inst*>& visited) {
    if (offset.IsImmediate()) {
        if (std::ranges::find(slots, std::pair{offset.U32(), 0U}) == slots.end()) {
            slots.emplace_back(offset.U32(), 0U);
        }
        return;
    }
    const IR::Inst* const inst{offset.InstRecursive()};
    if (!visited.insert(inst).second) {
        return;
    }
    if (const auto pattern{DynamicPointerSlots(offset)}) {
        if (std::ranges::find(slots, *pattern) == slots.end()) {
            slots.push_back(*pattern);
        }
        return;
    }
    switch (inst->GetOpcode()) {
    case IR::Opcode::Phi:
        for (size_t arg = 0; arg < inst->NumArgs(); ++arg) {
            CollectPointerSlots(inst->Arg(arg), slots, visited);
        }
        break;
    case IR::Opcode::SelectU32:
        CollectPointerSlots(inst->Arg(1), slots, visited);
        CollectPointerSlots(inst->Arg(2), slots, visited);
        break;
    default:
        break;
    }
}

/// Native programs: every constant buffer pointer the low address can come from, following only
/// additions, selects and phis. A predicated address assignment becomes a phi whose other input
/// can point into a different buffer, so the search does not stop at the first pointer. A pointer
/// read from an array at a dynamic offset contributes every mapped slot of the array.
small_vector<StorageBufferAddr, 4> NativePointerCandidates(const IR::U32& low_addr,
                                                           Environment& env, bool& dynamic,
                                                           StorageInfo& info,
                                                           const TrackingConditions& conditions) {
    small_vector<StorageBufferAddr, 4> candidates;
    small_vector<const IR::Inst*, 16> pending{low_addr.InstRecursive()};
    // Whether the walk reached the instruction through a phi, select or shuffle: a load found
    // that way need not dominate the access, or give this invocation's value.
    small_vector<bool, 16> pending_branch{false};
    std::unordered_set<const IR::Inst*> visited{pending.front()};
    bool branch{};
    const auto enqueue = [&](const IR::Value& value, bool through_branch = false) {
        if (!value.IsImmediate() && visited.insert(value.InstRecursive()).second) {
            pending.push_back(value.InstRecursive());
            pending_branch.push_back(branch || through_branch);
        }
    };
    // The one load that produced every loaded pointer candidate (nullptr: none, or several).
    const IR::Inst* loaded{};
    bool loaded_unique{true};
    for (size_t next = 0; next < pending.size(); ++next) {
        const IR::Inst* const inst{pending[next]};
        branch = pending_branch[next];
        switch (inst->GetOpcode()) {
        case IR::Opcode::GetCbufU32:
        case IR::Opcode::GetCbufU32x2: {
            const IR::Value index{inst->Arg(0)};
            const IR::Value offset{inst->Arg(1)};
            if (index.IsImmediate() && !offset.IsImmediate()) {
                if (!info.dynamic_enabled) {
                    break;
                }
                static constexpr u32 max_slots{16};
                small_vector<std::pair<u32, u32>, 4> slots;
                std::unordered_set<const IR::Inst*> slot_visited;
                CollectPointerSlots(offset, slots, slot_visited);
                for (const auto& [first, stride] : slots) {
                    for (u32 slot = 0; slot < (stride ? max_slots : 1U); ++slot) {
                        const StorageBufferAddr pointer{.index = index.U32(),
                                                        .offset = first + slot * stride};
                        if (Common::IsAligned(pointer.offset, 8) &&
                            std::ranges::find(candidates, pointer) == candidates.end() &&
                            env.IsCbufStorageBufferPointer(pointer.index, pointer.offset)) {
                            candidates.push_back(pointer);
                            dynamic = true;
                        }
                    }
                }
                break;
            }
            if (!index.IsImmediate() || !offset.IsImmediate()) {
                break;
            }
            const StorageBufferAddr pointer{.index = index.U32(), .offset = offset.U32()};
            if (Common::IsAligned(pointer.offset, 8) &&
                std::ranges::find(candidates, pointer) == candidates.end() &&
                env.IsCbufStorageBufferPointer(pointer.index, pointer.offset)) {
                candidates.push_back(pointer);
            }
            break;
        }
        case IR::Opcode::IAdd32:
        case IR::Opcode::Phi:
            for (size_t arg = inst->NumArgs(); arg--;) {
                enqueue(inst->Arg(arg), inst->GetOpcode() == IR::Opcode::Phi);
            }
            break;
        case IR::Opcode::SelectU32:
            enqueue(inst->Arg(1), true);
            enqueue(inst->Arg(2), true);
            break;
        case IR::Opcode::ShuffleIndex:
            // A pointer made uniform (R2UR broadcasts the first active lane's value).
            enqueue(inst->Arg(0), true);
            break;
        case IR::Opcode::CompositeExtractU32x2:
            if (inst->Arg(1).IsImmediate() && inst->Arg(1).U32() == 0) {
                enqueue(inst->Arg(0));
            }
            break;
        case IR::Opcode::LoadGlobal64: {
            // A pointer loaded from the memory a constant buffer pointer points to (the binding
            // reads it again for every dispatch and draw).
            if (!info.dynamic_enabled) {
                break;
            }
            // The table address: a tracked low word, or a constant buffer pointer packed whole.
            const IR::Inst* holder_root{};
            s32 holder_offset{};
            const auto holder_addr{TrackLowAddress(const_cast<IR::Inst*>(inst))};
            if (holder_addr) {
                if (holder_addr->value.IsImmediate()) {
                    break;
                }
                holder_root = holder_addr->value.InstRecursive();
                holder_offset = holder_addr->imm_offset;
            } else {
                IR::Value address{inst->Arg(0)};
                if (!address.IsImmediate() &&
                    address.InstRecursive()->GetOpcode() == IR::Opcode::IAdd64 &&
                    address.InstRecursive()->Arg(1).IsImmediate()) {
                    holder_offset =
                        static_cast<s32>(static_cast<s64>(address.InstRecursive()->Arg(1).U64()));
                    address = address.InstRecursive()->Arg(0);
                }
                if (address.IsImmediate() ||
                    address.InstRecursive()->GetOpcode() != IR::Opcode::PackUint2x32 ||
                    address.InstRecursive()->Arg(0).IsImmediate()) {
                    break;
                }
                holder_root = address.InstRecursive()->Arg(0).InstRecursive();
            }
            // The environment keys table classifications by 22 bits of the offset.
            if (holder_offset < 0 || holder_offset >= 0x400000 ||
                !Common::IsAligned(holder_offset, 8)) {
                break;
            }
            const u32 indirect{static_cast<u32>(holder_offset)};
            // The table pointer can also be one of several constant buffer pointers (a phi or
            // select of them), or an entry of a constant buffer array indexed at run time (one
            // table per object type: every slot whose table entry is a pointer). Those are table
            // candidates, bound only in the bindings the other storage buffers leave free.
            // A holder behind a phi or select with an immediate arm: that arm keeps the cbuf
            // pointer's high word, so it can be another table in the same pool.
            bool constant_arm{};
            const auto add = [&](const StorageBufferAddr& pointer, bool table) {
                if (table || branch || constant_arm || (loaded && loaded != inst)) {
                    loaded_unique = false;
                }
                loaded = inst;
                if (std::ranges::find(candidates, pointer) != candidates.end()) {
                    return;
                }
                if (table && env.ShaderStage() != Stage::Compute) {
                    // Graphics programs bind every candidate for every draw: table entries
                    // multiply the storage buffers of draws that never read them.
                    return;
                }
                if (table) {
                    info.tables_seen = true;
                    if (!info.tables_enabled) {
                        return;
                    }
                    if (std::ranges::find(info.table_candidates, pointer) ==
                        info.table_candidates.end()) {
                        info.table_candidates.push_back(pointer);
                    }
                }
                candidates.push_back(pointer);
                dynamic = true;
            };
            // An address the load itself rules out is no table: the branch it stands in was taken
            // on the condition that chose the other one (Ocarina: a register holds a table or the
            // group counts of an indirect dispatch, and only the arm of the table loads through
            // it). Behind a loop's back edge the choice is an earlier turn's: nothing is ruled out.
            std::unordered_set<const IR::Inst*> earlier_turn;
            small_vector<std::pair<const IR::Inst*, bool>, 4> holders{{holder_root, false}};
            std::unordered_set<const IR::Inst*> holder_visited{holder_root};
            for (size_t pending_holder = 0; pending_holder < holders.size(); ++pending_holder) {
                const auto [holder, via_phi] = holders[pending_holder];
                const bool is_earlier{earlier_turn.contains(holder)};
                const auto enqueue_holder = [&](const IR::Value& value, bool branch,
                                                bool back_edge = false) {
                    if (value.IsImmediate() || holders.size() >= 8) {
                        return;
                    }
                    // (met again behind a back edge: once more, for what was ruled out before)
                    const IR::Inst* const next_holder{value.InstRecursive()};
                    const bool fresh{holder_visited.insert(next_holder).second};
                    const bool now_earlier{(is_earlier || back_edge) &&
                                           earlier_turn.insert(next_holder).second};
                    if (fresh || now_earlier) {
                        holders.emplace_back(next_holder, via_phi || branch);
                    }
                };
                switch (holder->GetOpcode()) {
                case IR::Opcode::CompositeExtractU32x2:
                    if (holder->Arg(1).IsImmediate() && holder->Arg(1).U32() == 0) {
                        enqueue_holder(holder->Arg(0), false);
                    }
                    continue;
                case IR::Opcode::Phi:
                case IR::Opcode::SelectU32: {
                    // With one non-immediate arm there is one cbuf table to bind, also in
                    // graphics programs (Ocarina's vegetation mesh programs: Phi(c0[0x780].lo,
                    // 0x3f000000)). The immediate arm can be another table, which no binding
                    // names: the access is not routed to this one alone (constant_arm), the
                    // backend picks among the bound buffers at run time.
                    const bool is_phi{holder->GetOpcode() == IR::Opcode::Phi};
                    const size_t first{is_phi ? 0U : 1U};
                    size_t pointers{};
                    for (size_t arg = first; arg < holder->NumArgs(); ++arg) {
                        pointers += holder->Arg(arg).IsImmediate() ? 0U : 1U;
                    }
                    if (pointers < holder->NumArgs() - first) {
                        constant_arm = true;
                    }
                    for (size_t arg = first; arg < holder->NumArgs(); ++arg) {
                        // (one that is ruled out still counts in `pointers`: the other tables
                        // stay what they were)
                        if (is_phi && !is_earlier && conditions.RulesOut(holder, arg, inst)) {
                            continue;
                        }
                        enqueue_holder(holder->Arg(arg), pointers > 1,
                                       is_phi && conditions.IsBackEdge(holder, arg));
                    }
                    continue;
                }
                case IR::Opcode::GetCbufU32:
                case IR::Opcode::GetCbufU32x2:
                    break;
                default:
                    continue;
                }
                if (!holder->Arg(0).IsImmediate()) {
                    continue;
                }
                const u32 index{holder->Arg(0).U32()};
                if (holder->Arg(1).IsImmediate()) {
                    const StorageBufferAddr pointer{
                        .index = index, .offset = holder->Arg(1).U32(), .indirect = indirect};
                    if (Common::IsAligned(pointer.offset, 8) &&
                        env.IsCbufStorageBufferPointer(pointer.index, pointer.offset)) {
                        add(pointer, via_phi || !holder_addr);
                    }
                    continue;
                }
                if (env.ShaderStage() != Stage::Compute) {
                    // Array entries are table candidates, which graphics programs never bind.
                    continue;
                }
                static constexpr u32 max_slots{16};
                small_vector<std::pair<u32, u32>, 4> slots;
                std::unordered_set<const IR::Inst*> slot_visited;
                CollectPointerSlots(holder->Arg(1), slots, slot_visited);
                for (const auto& [first, stride] : slots) {
                    for (u32 slot = 0; slot < (stride ? max_slots : 1U); ++slot) {
                        const StorageBufferAddr pointer{
                            .index = index, .offset = first + slot * stride, .indirect = indirect};
                        if (Common::IsAligned(pointer.offset, 8) &&
                            env.IsCbufIndirectStorageBufferPointer(pointer.index, pointer.offset,
                                                                   pointer.indirect)) {
                            add(pointer, true);
                        }
                    }
                }
            }
            break;
        }
        default:
            break;
        }
    }
    if (candidates.size() == 1 && candidates.front().indirect != ~0U && loaded && loaded_unique) {
        info.native_loaded.emplace(low_addr.InstRecursive(), loaded);
    }
    return candidates;
}

/// Bytes a global memory instruction accesses
u32 AccessBytes(IR::Opcode opcode) {
    switch (opcode) {
    case IR::Opcode::LoadGlobalS8:
    case IR::Opcode::LoadGlobalU8:
    case IR::Opcode::WriteGlobalS8:
    case IR::Opcode::WriteGlobalU8:
        return 1;
    case IR::Opcode::LoadGlobalS16:
    case IR::Opcode::LoadGlobalU16:
    case IR::Opcode::WriteGlobalS16:
    case IR::Opcode::WriteGlobalU16:
        return 2;
    case IR::Opcode::LoadGlobal32:
    case IR::Opcode::WriteGlobal32:
    case IR::Opcode::GlobalAtomicIAdd32:
    case IR::Opcode::GlobalAtomicSMin32:
    case IR::Opcode::GlobalAtomicUMin32:
    case IR::Opcode::GlobalAtomicSMax32:
    case IR::Opcode::GlobalAtomicUMax32:
    case IR::Opcode::GlobalAtomicInc32:
    case IR::Opcode::GlobalAtomicDec32:
    case IR::Opcode::GlobalAtomicAnd32:
    case IR::Opcode::GlobalAtomicOr32:
    case IR::Opcode::GlobalAtomicXor32:
    case IR::Opcode::GlobalAtomicExchange32:
    case IR::Opcode::GlobalAtomicCompareExchange32:
    case IR::Opcode::GlobalAtomicAddF32:
    case IR::Opcode::GlobalAtomicAddF16x2:
    case IR::Opcode::GlobalAtomicMinF16x2:
    case IR::Opcode::GlobalAtomicMaxF16x2:
        return 4;
    case IR::Opcode::LoadGlobal64:
    case IR::Opcode::WriteGlobal64:
    case IR::Opcode::GlobalAtomicIAdd64:
    case IR::Opcode::GlobalAtomicSMin64:
    case IR::Opcode::GlobalAtomicUMin64:
    case IR::Opcode::GlobalAtomicSMax64:
    case IR::Opcode::GlobalAtomicUMax64:
    case IR::Opcode::GlobalAtomicAnd64:
    case IR::Opcode::GlobalAtomicOr64:
    case IR::Opcode::GlobalAtomicXor64:
    case IR::Opcode::GlobalAtomicExchange64:
    case IR::Opcode::GlobalAtomicIAdd32x2:
    case IR::Opcode::GlobalAtomicSMin32x2:
    case IR::Opcode::GlobalAtomicUMin32x2:
    case IR::Opcode::GlobalAtomicSMax32x2:
    case IR::Opcode::GlobalAtomicUMax32x2:
    case IR::Opcode::GlobalAtomicAnd32x2:
    case IR::Opcode::GlobalAtomicOr32x2:
    case IR::Opcode::GlobalAtomicXor32x2:
    case IR::Opcode::GlobalAtomicExchange32x2:
    // Two floats in guest memory (the backend packs them into one word today).
    case IR::Opcode::GlobalAtomicAddF32x2:
    case IR::Opcode::GlobalAtomicMinF32x2:
    case IR::Opcode::GlobalAtomicMaxF32x2:
        return 8;
    case IR::Opcode::LoadGlobal128:
    case IR::Opcode::WriteGlobal128:
        return 16;
    default:
        return 0; // not a global access: no size known
    }
}

/// The end of an access at a constant offset from its storage buffer's pointer: the low address
/// is the pointer's low word, plus immediates. Nothing for a computed offset.
std::optional<u32> StaticAccessEnd(const LowAddrInfo& addr, StorageBufferAddr buffer,
                                   const IR::Inst& inst) {
    s64 offset{addr.imm_offset};
    IR::Value value{addr.value};
    if (!value.IsImmediate() && value.InstRecursive()->GetOpcode() == IR::Opcode::IAdd32) {
        const IR::Inst* const add{value.InstRecursive()};
        const size_t imm = add->Arg(1).IsImmediate() ? 1 : add->Arg(0).IsImmediate() ? 0 : 2;
        if (imm == 2) {
            return std::nullopt;
        }
        offset += static_cast<s32>(add->Arg(imm).U32());
        value = add->Arg(1 - imm);
    }
    if (value.IsImmediate() || CbufWord(value.InstRecursive()) != buffer) {
        return std::nullopt;
    }
    const u32 bytes{AccessBytes(inst.GetOpcode())};
    const s64 end{offset + bytes};
    if (bytes == 0 || offset < 0 || end > s64{std::numeric_limits<u32>::max()}) {
        return std::nullopt;
    }
    return static_cast<u32>(end);
}

/// Collects the storage buffer used by a global memory instruction and the instruction itself
void CollectStorageBuffers(IR::Block& block, IR::Inst& inst, StorageInfo& info, Environment& env,
                           const TrackingConditions& conditions,
                           const WriteBoundContext& write_bound_context) {
    // NVN puts storage buffers in a specific range, we have to bias towards these addresses to
    // avoid getting false positives
    static constexpr Bias nvn_bias{
        .index = 0,
        .offset_begin = 0x100,
        .offset_end = 0x700,
        .alignment = 16,
    };
    // Track the low address of the instruction
    const std::optional<LowAddrInfo> low_addr_info{TrackLowAddress(&inst)};
    const auto untracked = [&] {
        ++info.untracked_accesses;
        info.untracked_stores += IsGlobalMemoryWrite(inst) ? 1 : 0;
    };
    if (!low_addr_info) {
        // Failed to track the low address, use NVN fallbacks
        info.untracked_writes += IsGlobalMemoryWrite(inst) ? 1 : 0;
        untracked();
        return;
    }
    // First try to find storage buffers in the NVN address
    const IR::U32 low_addr{low_addr_info->value};
    const std::optional<StorageBufferAddr> paired_pointer{
        TrackPointerAddend(*low_addr_info, info.iterator_words, conditions)};
    std::optional<StorageBufferAddr> storage_buffer{paired_pointer};
    const bool native = env.IsNativeProgram();
    if (native && storage_buffer &&
        !env.IsCbufStorageBufferPointer(storage_buffer->index, storage_buffer->offset)) {
        storage_buffer.reset();
    }
    // A paired constant buffer pointer can be only one input of a select or phi whose other input
    // is a pointer loaded from that buffer (Ocarina of Time's foliage unit placement records are
    // read from c0[12] or from *c0[12]). Rebasing on the constant buffer pointer then reads the
    // loaded path's records out of bounds, as zeros, so look for loaded pointers here as well.
    const bool paired_found{storage_buffer.has_value()};
    if (native && !low_addr.IsImmediate()) {
        const IR::Inst* const start{low_addr.InstRecursive()};
        auto it{info.native_candidates.find(start)};
        if (it == info.native_candidates.end()) {
            bool dynamic{};
            it = info.native_candidates
                     .emplace(start, NativePointerCandidates(low_addr, env, dynamic, info, conditions))
                     .first;
            if (dynamic) {
                info.native_dynamic.insert(start);
            }
        }
        const auto& candidates{it->second};
        const bool has_loaded_pointer{std::ranges::any_of(
            candidates, [](const StorageBufferAddr& c) { return c.indirect != ~0U; })};
        bool paired_bound{};
        if (paired_found &&
            (!has_loaded_pointer || !info.bind_competing_loaded || !IsRuntimeRoutable(inst))) {
            // No pointer loaded from memory competes with the paired one, or the access cannot
            // stay global: keep the pair.
        } else if (paired_found) {
            // Upstream 9b48ab45ae: the paired pointer keeps every address its binding covers; a
            // loaded pointer is a second binding, used only where its own binding covers the
            // whole access (the backend range-checks them, StorageBufferDescriptor::paired_range).
            // Other candidates stay out of this route and the program is not routed by nearest
            // base for it: a nearer short binding read the paired buffer's records as zeros.
            const auto bind_paired = [&](const StorageBufferAddr& addr) {
                info.set.insert(addr);
                info.paired_range_bindings.insert(addr);
                // The backend picks the buffer and offset at run time: unbounded.
                info.dynamic_accesses.insert(addr);
                info.unbounded_accesses.insert(addr);
                info.access_rejects.emplace(addr, WRITE_BOUND_REJECT_CANDIDATES);
                if (IsGlobalMemoryWrite(inst)) {
                    info.writes.insert(addr);
                    info.dynamic_writes.insert(addr);
                    info.unbounded_writes.insert(addr);
                    info.write_rejects.emplace(addr, WRITE_BOUND_REJECT_CANDIDATES);
                }
            };
            for (const StorageBufferAddr& candidate : candidates) {
                if (candidate.indirect == ~0U) {
                    continue;
                }
                const StorageBufferAddr holder{.index = candidate.index,
                                               .offset = candidate.offset};
                if (std::ranges::find(info.table_candidates, candidate) !=
                    info.table_candidates.end()) {
                    const auto takes_binding = [&info](const StorageBufferAddr& buffer) {
                        return info.set.find(buffer) == info.set.end() &&
                               !info.counted.contains(buffer);
                    };
                    const size_t added{(takes_binding(candidate) ? 1U : 0U) +
                                       (takes_binding(holder) ? 1U : 0U)};
                    if (info.table_used + added > info.table_budget) {
                        continue;
                    }
                    info.table_used += added;
                }
                if (!paired_bound) {
                    bind_paired(*storage_buffer);
                    paired_bound = true;
                }
                bind_paired(candidate);
                // The backend reads the pointer through the buffer that holds it.
                bind_paired(holder);
            }
            if (paired_bound) {
                info.competing_loaded_bound = true;
                return;
            }
            // Only table entries, and no free binding for them: keep the pair.
        } else if (const auto loaded{info.native_loaded.find(start)};
                   !paired_found && loaded != info.native_loaded.end()) {
            // Based on one loaded pointer: the access goes to that pointer's buffer, at its offset
            // from the loaded value. Picking the closest base at run time can land in another
            // candidate's buffer that ends before the address.
            const StorageBufferAddr candidate{candidates.front()};
            info.set.insert(candidate);
            info.set.insert(StorageBufferAddr{.index = candidate.index, .offset = candidate.offset});
            info.dynamic_accesses.insert(candidate);
            info.dynamic_accesses.insert(
                StorageBufferAddr{.index = candidate.index, .offset = candidate.offset});
            info.loaded_routed = true;
            info.unbounded_accesses.insert(candidate);
            info.access_rejects.emplace(candidate, WRITE_BOUND_REJECT_LOADED);
            if (IsGlobalMemoryWrite(inst)) {
                // Its offset is from the loaded value, not the binding's pointer: unbounded.
                info.writes.insert(candidate);
                info.dynamic_writes.insert(candidate);
                info.unbounded_writes.insert(candidate);
                info.write_rejects.emplace(candidate, WRITE_BOUND_REJECT_LOADED);
            }
            info.to_replace.push_back(StorageInst{
                .storage_buffer{candidate},
                .inst = &inst,
                .block = &block,
                .base_load = loaded->second,
            });
            return;
        } else if (!paired_found &&
                   (candidates.size() > 1 ||
                    (!candidates.empty() && info.native_dynamic.contains(start)))) {
            // Bind every candidate and keep the access global; the backend picks the buffer at
            // run time. Rebasing on one of them drops the other path's accesses.
            bool accepted{};
            for (const StorageBufferAddr& candidate : candidates) {
                if (std::ranges::find(info.table_candidates, candidate) !=
                    info.table_candidates.end()) {
                    const StorageBufferAddr holder{.index = candidate.index,
                                                   .offset = candidate.offset};
                    const auto takes_binding = [&info](const StorageBufferAddr& buffer) {
                        return info.set.find(buffer) == info.set.end() &&
                               !info.counted.contains(buffer);
                    };
                    const size_t added{
                        (takes_binding(candidate) ? 1U : 0U) +
                        (candidate.indirect != ~0U && takes_binding(holder) ? 1U : 0U)};
                    if (info.table_used + added > info.table_budget) {
                        continue;
                    }
                    info.table_used += added;
                }
                info.set.insert(candidate);
                info.dynamic_accesses.insert(candidate);
                info.unbounded_accesses.insert(candidate);
                info.access_rejects.emplace(candidate, WRITE_BOUND_REJECT_CANDIDATES);
                if (IsGlobalMemoryWrite(inst)) {
                    info.writes.insert(candidate);
                    // The backend picks the buffer and offset at run time.
                    info.dynamic_writes.insert(candidate);
                    info.unbounded_writes.insert(candidate);
                    info.write_rejects.emplace(candidate, WRITE_BOUND_REJECT_CANDIDATES);
                }
                if (candidate.indirect != ~0U) {
                    // The backend reads the pointer through the buffer that holds it.
                    info.set.insert(StorageBufferAddr{.index = candidate.index,
                                                      .offset = candidate.offset});
                    info.dynamic_accesses.insert(StorageBufferAddr{.index = candidate.index,
                                                                   .offset = candidate.offset});
                }
                accepted = true;
            }
            if (accepted) {
                info.native_runtime_bounds = true;
                return;
            }
            // Only table entries, and no free binding for them: as if none had been found.
        } else if (candidates.size() == 1 && !paired_found) {
            // The one pointer the address is built from. The NVN search below only takes 16-byte
            // aligned slots, so for a pointer at an 8-byte slot it can return a dimension or stride
            // the address arithmetic reads instead, and the access then lands in the wrong buffer.
            storage_buffer = candidates.front();
        }
    }
    if (native && !storage_buffer) {
        // A pointer that is an atomic's address keeps its buffer while unmapped, for the atomic
        // and every access based on it: Bananza's append counters and the records stored after
        // them were unmapped when their pipelines were first built. The binding reads the pointer
        // again for every dispatch.
        // Graphics translations are cached across root-table uploads. Keep a unique aligned
        // low/high pair proven by TrackPointerAddend even if its first draw saw a null slot.
        // Do not promote speculative candidates or an out-of-range pair.
        const bool root_pair = paired_pointer && env.ShaderStage() != Stage::Compute &&
                               paired_pointer->index == 17 && paired_pointer->offset <= 8 * 256 - 8;
        if (!paired_pointer || (!root_pair && !info.atomic_pointers.contains(*paired_pointer))) {
            untracked();
            return;
        }
        storage_buffer = paired_pointer;
    }
    const auto cached_track = [&](const Bias* bias, auto& cache, auto& exhausted) {
        if (low_addr.IsImmediate()) {
            return Track(low_addr, bias, exhausted);
        }
        const IR::Inst* const start{low_addr.InstRecursive()};
        if (const auto it = cache.find(start); it != cache.end()) {
            return it->second;
        }
        const std::optional<StorageBufferAddr> result{Track(low_addr, bias, exhausted)};
        cache.emplace(start, result);
        return result;
    };
    if (!storage_buffer) {
        storage_buffer = TrackPointerAddend(*low_addr_info, info.iterator_words, conditions, true);
    }
    if (!storage_buffer) {
        storage_buffer = TrackAddend(low_addr);
    }
    if (!storage_buffer) {
        storage_buffer = cached_track(&nvn_bias, info.biased_tracks, info.biased_exhausted);
    }
    if (!storage_buffer) {
        // If it fails, track without a bias
        storage_buffer = cached_track(nullptr, info.unbiased_tracks, info.unbiased_exhausted);
        if (!storage_buffer) {
            // If that also fails, use NVN fallbacks
            LOG_WARNING(Shader, "Storage buffer failed to track, using global memory fallbacks");
            info.untracked_writes += IsGlobalMemoryWrite(inst) ? 1 : 0;
            untracked();
            return;
        }
        LOG_DEBUG(Shader, "Storage buffer tracked without bias, index {} offset {}",
                    storage_buffer->index, storage_buffer->offset);
    }
    // Collect storage buffer and the instruction
    if (IsGlobalMemoryWrite(inst)) {
        info.writes.insert(*storage_buffer);
    }
    info.set.insert(*storage_buffer);
    const std::optional<u32> static_end{StaticAccessEnd(*low_addr_info, *storage_buffer, inst)};
    if (static_end) {
        u32& known{info.static_ends[*storage_buffer]};
        known = std::max(known, *static_end);
    } else {
        info.dynamic_accesses.insert(*storage_buffer);
        u32 reject{};
        if (storage_buffer->indirect != ~0U) {
            // Its offsets start at a pointer read from memory, not the constant buffer word.
            info.unbounded_accesses.insert(*storage_buffer);
            info.access_rejects.emplace(*storage_buffer, WRITE_BOUND_REJECT_LOADED);
        } else if (auto bound{write_bound_context.WriteEnd(
                       block, low_addr_info->value, low_addr_info->imm_offset,
                       AccessBytes(inst.GetOpcode()), *storage_buffer, conditions, reject)}) {
            info.access_bounds[*storage_buffer].push_back(std::move(*bound));
        } else {
            info.unbounded_accesses.insert(*storage_buffer);
            info.access_rejects.emplace(*storage_buffer, reject);
        }
    }
    if (IsGlobalMemoryWrite(inst)) {
        if (static_end) {
            u32& known{info.static_write_ends[*storage_buffer]};
            known = std::max(known, *static_end);
        } else {
            info.dynamic_writes.insert(*storage_buffer);
        }
        u32 reject{};
        if (auto bound{write_bound_context.WriteEnd(
                block, low_addr_info->value, low_addr_info->imm_offset,
                AccessBytes(inst.GetOpcode()), *storage_buffer, conditions, reject)}) {
            info.write_bounds[*storage_buffer].push_back(std::move(*bound));
        } else {
            info.unbounded_writes.insert(*storage_buffer);
            info.write_rejects.emplace(*storage_buffer, reject);
        }
    }
    info.to_replace.push_back(StorageInst{
        .storage_buffer{*storage_buffer},
        .inst = &inst,
        .block = &block,
    });
}

/// Returns the offset in indices (not bytes) for an equivalent storage instruction
IR::U32 StorageOffset(IR::Block& block, IR::Inst& inst, StorageBufferAddr buffer, u32 alignment,
                      const IR::Inst* base_load, std::optional<u32> host_base_index) {
    IR::IREmitter ir{block, IR::Block::InstructionList::s_iterator_to(inst)};
    IR::U32 offset;
    if (const std::optional<LowAddrInfo> low_addr{TrackLowAddress(&inst)}) {
        offset = low_addr->value;
        if (low_addr->imm_offset != 0) {
            offset = ir.IAdd(offset, ir.Imm32(low_addr->imm_offset));
        }
    } else {
        offset = ir.UConvert(32, IR::U64{inst.Arg(0)});
    }
    // Subtract the least significant 32 bits from the guest offset. The result is the storage
    // buffer offset in bytes.
    IR::U32 low_cbuf{base_load ? IR::U32{ir.CompositeExtract(
                                     IR::Value{const_cast<IR::Inst*>(base_load)}, 0)}
                               : ir.GetCbuf(ir.Imm32(buffer.index), ir.Imm32(buffer.offset))};

    // Align the offset base to match the host alignment requirements
    low_cbuf = ir.BitwiseAnd(low_cbuf, ir.Imm32(~(alignment - 1U)));
    if (host_base_index) {
        // Direct guest memory: the host bound the buffer before a pending GPU write of the
        // pointer word had run, from where the pointer was then; offsets count from what it bound.
        low_cbuf = ir.StorageBufferBase(*host_base_index, low_cbuf);
    }
    return ir.ISub(offset, low_cbuf);
}

/// Replace a global memory load instruction with its storage buffer equivalent
void ReplaceLoad(IR::Block& block, IR::Inst& inst, const IR::U32& storage_index,
                 const IR::U32& offset) {
    const IR::Opcode new_opcode{GlobalToStorage(inst.GetOpcode())};
    const auto it{IR::Block::InstructionList::s_iterator_to(inst)};
    const IR::Value value{
        &*block.PrependNewInst(it, new_opcode, {storage_index, offset}, inst.Flags<u32>())};
    inst.ReplaceUsesWith(value);
}

/// Replace a global memory write instruction with its storage buffer equivalent
void ReplaceWrite(IR::Block& block, IR::Inst& inst, const IR::U32& storage_index,
                  const IR::U32& offset) {
    const IR::Opcode new_opcode{GlobalToStorage(inst.GetOpcode())};
    const auto it{IR::Block::InstructionList::s_iterator_to(inst)};
    block.PrependNewInst(it, new_opcode, {storage_index, offset, inst.Arg(1)});
    inst.Invalidate();
}

/// Replace an atomic operation on global memory instruction with its storage buffer equivalent
void ReplaceAtomic(IR::Block& block, IR::Inst& inst, const IR::U32& storage_index,
                   const IR::U32& offset) {
    const IR::Opcode new_opcode{GlobalToStorage(inst.GetOpcode())};
    const auto it{IR::Block::InstructionList::s_iterator_to(inst)};
    const IR::Value value{
        &*block.PrependNewInst(it, new_opcode, {storage_index, offset, inst.Arg(1)})};
    inst.ReplaceUsesWith(value);
}

/// Replace a global compare-exchange with its storage buffer equivalent, keeping both operands
void ReplaceAtomicCompareExchange(IR::Block& block, IR::Inst& inst, const IR::U32& storage_index,
                                  const IR::U32& offset) {
    const IR::Opcode new_opcode{GlobalToStorage(inst.GetOpcode())};
    const auto it{IR::Block::InstructionList::s_iterator_to(inst)};
    const IR::Value value{&*block.PrependNewInst(
        it, new_opcode, {storage_index, offset, inst.Arg(1), inst.Arg(2)})};
    inst.ReplaceUsesWith(value);
}

/// Replace a global memory instruction with its storage buffer equivalent
void Replace(IR::Block& block, IR::Inst& inst, const IR::U32& storage_index,
             const IR::U32& offset) {
    switch (inst.GetOpcode()) {
    case IR::Opcode::LoadGlobalS8:
    case IR::Opcode::LoadGlobalU8:
    case IR::Opcode::LoadGlobalS16:
    case IR::Opcode::LoadGlobalU16:
    case IR::Opcode::LoadGlobal32:
    case IR::Opcode::LoadGlobal64:
    case IR::Opcode::LoadGlobal128:
        return ReplaceLoad(block, inst, storage_index, offset);
    case IR::Opcode::WriteGlobalS8:
    case IR::Opcode::WriteGlobalU8:
    case IR::Opcode::WriteGlobalS16:
    case IR::Opcode::WriteGlobalU16:
    case IR::Opcode::WriteGlobal32:
    case IR::Opcode::WriteGlobal64:
    case IR::Opcode::WriteGlobal128:
        return ReplaceWrite(block, inst, storage_index, offset);
    case IR::Opcode::GlobalAtomicIAdd32:
    case IR::Opcode::GlobalAtomicSMin32:
    case IR::Opcode::GlobalAtomicUMin32:
    case IR::Opcode::GlobalAtomicSMax32:
    case IR::Opcode::GlobalAtomicUMax32:
    case IR::Opcode::GlobalAtomicInc32:
    case IR::Opcode::GlobalAtomicDec32:
    case IR::Opcode::GlobalAtomicAnd32:
    case IR::Opcode::GlobalAtomicOr32:
    case IR::Opcode::GlobalAtomicXor32:
    case IR::Opcode::GlobalAtomicExchange32:
    case IR::Opcode::GlobalAtomicIAdd64:
    case IR::Opcode::GlobalAtomicSMin64:
    case IR::Opcode::GlobalAtomicUMin64:
    case IR::Opcode::GlobalAtomicSMax64:
    case IR::Opcode::GlobalAtomicUMax64:
    case IR::Opcode::GlobalAtomicAnd64:
    case IR::Opcode::GlobalAtomicOr64:
    case IR::Opcode::GlobalAtomicXor64:
    case IR::Opcode::GlobalAtomicExchange64:
    case IR::Opcode::GlobalAtomicIAdd32x2:
    case IR::Opcode::GlobalAtomicSMin32x2:
    case IR::Opcode::GlobalAtomicUMin32x2:
    case IR::Opcode::GlobalAtomicSMax32x2:
    case IR::Opcode::GlobalAtomicUMax32x2:
    case IR::Opcode::GlobalAtomicAnd32x2:
    case IR::Opcode::GlobalAtomicOr32x2:
    case IR::Opcode::GlobalAtomicXor32x2:
    case IR::Opcode::GlobalAtomicExchange32x2:
    case IR::Opcode::GlobalAtomicAddF32:
    case IR::Opcode::GlobalAtomicAddF16x2:
    case IR::Opcode::GlobalAtomicAddF32x2:
    case IR::Opcode::GlobalAtomicMinF16x2:
    case IR::Opcode::GlobalAtomicMinF32x2:
    case IR::Opcode::GlobalAtomicMaxF16x2:
    case IR::Opcode::GlobalAtomicMaxF32x2:
        return ReplaceAtomic(block, inst, storage_index, offset);
    case IR::Opcode::GlobalAtomicCompareExchange32:
        return ReplaceAtomicCompareExchange(block, inst, storage_index, offset);
    default:
        throw InvalidArgument("Invalid global memory opcode {}", inst.GetOpcode());
    }
}
} // Anonymous namespace

/// The program bounding every write to a buffer at a computed offset (each write's end, combined
/// with UMax), or empty when one of them is unbounded or every write is at a constant offset.
std::vector<u32> WrittenBound(const StorageInfo& info, const StorageBufferAddr& storage_buffer) {
    if (!info.writes.contains(storage_buffer) || !info.dynamic_writes.contains(storage_buffer) ||
        info.unbounded_writes.contains(storage_buffer)) {
        return {};
    }
    const auto it{info.write_bounds.find(storage_buffer)};
    if (it == info.write_bounds.end() || it->second.empty()) {
        return {};
    }
    std::vector<u32> program;
    for (const std::vector<u32>& write : it->second) {
        program.insert(program.end(), write.begin(), write.end());
        if (&write != &it->second.front()) {
            program.push_back(static_cast<u32>(WriteBoundOp::UMax));
        }
        if (program.size() > 1024) {
            return {};
        }
    }
    return program;
}

/// Why a written buffer got neither written_size nor written_bound (0: it has one, or is read-only).
u32 WrittenBoundReject(const StorageInfo& info, const StorageBufferAddr& storage_buffer,
                       const std::vector<u32>& bound) {
    if (!info.writes.contains(storage_buffer) || !bound.empty() ||
        !info.dynamic_writes.contains(storage_buffer)) {
        return 0;
    }
    const auto it{info.write_rejects.find(storage_buffer)};
    return it != info.write_rejects.end() ? it->second : WRITE_BOUND_REJECT_SIZE;
}

/// The program bounding every access to a buffer at a computed offset (StorageBufferDescriptor::
/// read_bound), or empty with the reason in `reject` (0 when every access is at a constant offset).
std::vector<u32> ReadBound(const StorageInfo& info, const StorageBufferAddr& storage_buffer,
                           bool accesses_bounded, u32& reject) {
    reject = 0;
    if (!accesses_bounded) {
        // An access left global may reach any byte of the buffer (the backend's fallback), even
        // one whose own accesses are all at constant offsets.
        reject = WRITE_BOUND_REJECT_UNTRACKED;
        return {};
    }
    if (!info.dynamic_accesses.contains(storage_buffer)) {
        return {};
    }
    const auto it{info.access_bounds.find(storage_buffer)};
    if (info.unbounded_accesses.contains(storage_buffer) || it == info.access_bounds.end() ||
        it->second.empty()) {
        const auto why{info.access_rejects.find(storage_buffer)};
        // No access of its own but read through (a pointer table holder).
        reject = why != info.access_rejects.end() ? why->second : WRITE_BOUND_REJECT_LOADED;
        return {};
    }
    std::vector<u32> program;
    for (const std::vector<u32>& access : it->second) {
        program.insert(program.end(), access.begin(), access.end());
        if (&access != &it->second.front()) {
            program.push_back(static_cast<u32>(WriteBoundOp::UMax));
        }
        if (program.size() > 1024) {
            reject = WRITE_BOUND_REJECT_SIZE;
            return {};
        }
    }
    return program;
}

void GlobalMemoryToStorageBufferPass(Environment& env, IR::Program& program,
                                     const HostTranslateInfo& host_info) {
    const bool has_global_memory =
        std::ranges::any_of(program.post_order_blocks, [](const auto* block) {
            return std::ranges::any_of(block->Instructions(), IsGlobalMemory);
        });
    if (!has_global_memory) {
        return;
    }
    const size_t max_ssbos{StorageBufferLimit(host_info)};
    TrackingConditions conditions{program};
    const WriteBoundContext write_bound_context{program};
    StorageInfo info;
    // Without 64-bit integers the backend cannot route global accesses among bound buffers.
    info.bind_competing_loaded = host_info.support_int64;
    info.iterator_words = CollectIteratorWords(program);
    info.atomic_pointers = CollectAtomicPointers(program);
    const auto collect = [&] {
        for (IR::Block* const block : program.post_order_blocks) {
            for (IR::Inst& inst : block->Instructions()) {
                if (!IsGlobalMemory(inst)) {
                    continue;
                }
                conditions.current = block;
                CollectStorageBuffers(*block, inst, info, env, conditions, write_bound_context);
            }
        }
    };
    collect();
    if (info.competing_loaded_bound && info.set.size() > max_ssbos) {
        // Not enough bindings for the loaded pointers that compete with paired ones: keep the
        // pairs, as if no loaded pointer competed.
        StorageInfo paired;
        paired.iterator_words = std::move(info.iterator_words);
        paired.atomic_pointers = std::move(info.atomic_pointers);
        paired.bind_competing_loaded = false;
        info = std::move(paired);
        collect();
    }
    if (info.tables_seen && info.set.size() < max_ssbos) {
        // Again with pointer table entries, in the bindings the first pass left free.
        StorageInfo with_tables;
        with_tables.iterator_words = info.iterator_words;
        with_tables.atomic_pointers = info.atomic_pointers;
        with_tables.bind_competing_loaded = info.bind_competing_loaded;
        with_tables.tables_enabled = true;
        with_tables.table_budget = max_ssbos - info.set.size();
        with_tables.counted = info.set;
        std::swap(info, with_tables);
        collect();
        if (info.set.size() > max_ssbos) {
            // Never more storage buffers than a stage binds: without the table entries, then.
            info = std::move(with_tables);
        }
    }
    if (info.set.size() > max_ssbos) {
        // Every slot of the dynamic pointer arrays needs more bindings than there are: collect
        // without dynamic and loaded pointers, as before they were candidates.
        LOG_WARNING(Shader, "{} storage buffer candidates, binding fixed pointers only",
                    info.set.size());
        StorageInfo fixed;
        fixed.iterator_words = std::move(info.iterator_words);
        fixed.atomic_pointers = std::move(info.atomic_pointers);
        fixed.dynamic_enabled = false;
        fixed.bind_competing_loaded = false;
        info = std::move(fixed);
        collect();
    }
    if (info.set.size() > max_ssbos) {
        // Binding only some of them would drop the accesses through the others.
        throw NotImplementedException("Binding {} storage buffers to a stage that binds {}",
                                      info.set.size(), max_ssbos);
    }
    if (info.loaded_routed && info.untracked_accesses != 0) {
        // Loaded-pointer routing no longer leaves those accesses global, but the untracked ones
        // still need the nearest-base fallback they had then (else they read 0 or are dropped).
        info.native_runtime_bounds = true;
    }
    program.info.native_global_bounds |= info.native_runtime_bounds;
    // An access left global reaches whichever buffer the backend's fallback picks, anywhere in it.
    const bool accesses_bounded{info.untracked_accesses == 0 && !program.info.native_global_bounds};
    for (const StorageBufferAddr& storage_buffer : info.set) {
        std::vector<u32> written_bound{WrittenBound(info, storage_buffer)};
        const u32 written_bound_reject{WrittenBoundReject(info, storage_buffer, written_bound)};
        u32 read_bound_reject{};
        std::vector<u32> read_bound{
            ReadBound(info, storage_buffer, accesses_bounded, read_bound_reject)};
        program.info.storage_buffers_descriptors.push_back({
            .cbuf_index = storage_buffer.index,
            .cbuf_offset = storage_buffer.offset,
            .count = 1,
            .is_written = info.writes.contains(storage_buffer),
            .static_size = info.static_ends.contains(storage_buffer)
                               ? info.static_ends.at(storage_buffer)
                               : 0,
            .indirect_offset = storage_buffer.indirect,
            .written_size = info.writes.contains(storage_buffer) &&
                                    !info.dynamic_writes.contains(storage_buffer) &&
                                    info.static_write_ends.contains(storage_buffer)
                                ? info.static_write_ends.at(storage_buffer)
                                : 0,
            .written_bound = std::move(written_bound),
            .written_bound_reject = written_bound_reject,
            .read_bound = std::move(read_bound),
            .read_bound_reject = read_bound_reject,
            .access_size = accesses_bounded && storage_buffer.indirect == ~0U &&
                                   !info.dynamic_accesses.contains(storage_buffer) &&
                                   info.static_ends.contains(storage_buffer)
                               ? info.static_ends.at(storage_buffer)
                               : 0,
            .paired_range = info.paired_range_bindings.contains(storage_buffer),
        });
    }
    for (const StorageInst& storage_inst : info.to_replace) {
        const StorageBufferAddr storage_buffer{storage_inst.storage_buffer};
        const auto it{info.set.find(storage_inst.storage_buffer)};
        const u32 buffer_index{static_cast<u32>(info.set.index_of(it))};
        const IR::U32 index{IR::Value{buffer_index}};
        IR::Block* const block{storage_inst.block};
        IR::Inst* const inst{storage_inst.inst};
        IR::U32 offset{StorageOffset(
            *block, *inst, storage_buffer, u32(host_info.min_ssbo_alignment),
            storage_inst.base_load,
            host_info.storage_host_bases ? std::optional<u32>{buffer_index} : std::nullopt)};
        Replace(*block, *inst, index, offset);
    }
    program.info.uses_storage_host_bases =
        host_info.storage_host_bases && !program.info.storage_buffers_descriptors.empty();
    program.info.untracked_global_writes = info.untracked_writes;
    program.info.untracked_global_accesses = info.untracked_accesses;
    program.info.untracked_global_stores = info.untracked_stores;
}

namespace {
/// Bytes a storage buffer write or atomic stores at most (0: another instruction).
u32 StorageWriteBytes(IR::Opcode opcode) {
    switch (opcode) {
    case IR::Opcode::WriteStorageU8:
    case IR::Opcode::WriteStorageS8:
        return 1;
    case IR::Opcode::WriteStorageU16:
    case IR::Opcode::WriteStorageS16:
        return 2;
    case IR::Opcode::WriteStorage32:
        return 4;
    case IR::Opcode::WriteStorage64:
        return 8;
    case IR::Opcode::WriteStorage128:
        return 16;
    default:
        return opcode >= IR::Opcode::StorageAtomicIAdd32 &&
                       opcode <= IR::Opcode::StorageAtomicMaxF32x2
                   ? 8
                   : 0;
    }
}
} // Anonymous namespace

void BoundCompactedWrites(IR::Program& program,
                          std::span<const std::pair<const IR::Inst*, size_t>> dead_args) {
    if (program.info.native_global_bounds || program.info.untracked_global_stores != 0) {
        return; // a store may reach any buffer
    }
    TrackingConditions conditions{program};
    const WriteBoundContext context{program, true, dead_args};
    auto& descriptors{program.info.storage_buffers_descriptors};
    for (size_t index = 0; index < descriptors.size(); ++index) {
        StorageBufferDescriptor& desc{descriptors[index]};
        if (!desc.is_written || desc.written_size != 0 || !desc.written_bound.empty() ||
            desc.indirect_offset != ~0U || desc.paired_range) {
            continue;
        }
        const StorageBufferAddr buffer{.index = desc.cbuf_index, .offset = desc.cbuf_offset};
        std::vector<u32> bound;
        u32 reject{};
        bool bounded{true};
        for (IR::Block* const block : program.post_order_blocks) {
            for (IR::Inst& inst : block->Instructions()) {
                const u32 bytes{StorageWriteBytes(inst.GetOpcode())};
                if (!bounded || bytes == 0) {
                    continue;
                }
                const IR::Value binding{inst.Arg(0).Resolve()};
                if (binding.IsImmediate() && binding.U32() != index) {
                    continue;
                }
                // The address less the binding's base (StorageOffset)
                const IR::Value offset{inst.Arg(1).Resolve()};
                if (!binding.IsImmediate() || offset.IsImmediate() ||
                    offset.InstRecursive()->GetOpcode() != IR::Opcode::ISub32) {
                    bounded = false;
                    continue;
                }
                conditions.current = block;
                const auto end{context.WriteEnd(*block, IR::U32{offset.InstRecursive()->Arg(0)}, 0,
                                                bytes, buffer, conditions, reject)};
                if (!end || bound.size() + end->size() > 1024) {
                    bounded = false;
                    continue;
                }
                const bool first{bound.empty()};
                bound.insert(bound.end(), end->begin(), end->end());
                if (!first) {
                    bound.push_back(static_cast<u32>(WriteBoundOp::UMax));
                }
            }
        }
        if (bounded && !bound.empty()) {
            desc.written_bound = std::move(bound);
            desc.written_bound_reject = 0;
        } else if (reject != 0) {
            desc.written_bound_reject = reject;
        }
    }
}

void ProveStorageUnread(IR::Program& program) {
    if (program.info.native_global_bounds || program.info.untracked_global_accesses != 0) {
        return; // a global access may read any buffer
    }
    auto& descriptors{program.info.storage_buffers_descriptors};
    std::vector<bool> read(descriptors.size());
    for (const IR::Block* const block : program.post_order_blocks) {
        for (const IR::Inst& inst : block->Instructions()) {
            const IR::Opcode opcode{inst.GetOpcode()};
            const bool load{opcode >= IR::Opcode::LoadStorageU8 &&
                            opcode <= IR::Opcode::LoadStorage128};
            if (!load && (StorageWriteBytes(opcode) == 0 || !inst.HasUses())) {
                continue;
            }
            const IR::Value binding{inst.Arg(0).Resolve()};
            if (!binding.IsImmediate() || binding.U32() >= read.size()) {
                return; // picked at run time
            }
            read[binding.U32()] = true;
        }
    }
    for (size_t index = 0; index < read.size(); ++index) {
        descriptors[index].is_read = read[index];
    }
}

void ProveStorageNeverLoaded(IR::Program& program, const HostTranslateInfo& host_info) {
    auto& descriptors{program.info.storage_buffers_descriptors};
    if (program.info.native_global_bounds || program.info.untracked_global_accesses != 0 ||
        std::ranges::any_of(descriptors, [](const StorageBufferDescriptor& desc) {
            return desc.indirect_offset != ~0U || desc.count != 1; // its pointer stands in a buffer, or it is one of several
        })) {
        return;
    }
    const auto within{[](IR::Opcode opcode, IR::Opcode first, IR::Opcode last) {
        return opcode >= first && opcode <= last;
    }};
    std::vector<bool> loaded(descriptors.size());
    for (const IR::Block* const block : program.post_order_blocks) {
        for (const IR::Inst& inst : block->Instructions()) {
            const IR::Opcode opcode{inst.GetOpcode()};
            if (within(opcode, IR::Opcode::LoadGlobalU8, IR::Opcode::LoadGlobal128) ||
                within(opcode, IR::Opcode::GlobalAtomicIAdd32, IR::Opcode::GlobalAtomicMaxF32x2) ||
                within(opcode, IR::Opcode::WriteGlobalU8, IR::Opcode::WriteGlobal128)) {
                return; // it may take a byte of any buffer (a narrow store: where the backend swaps the word around it)
            }
            // (without them the backend loads the word around it and swaps it)
            const bool swaps{!host_info.support_narrow_storage &&
                             within(opcode, IR::Opcode::WriteStorageU8, IR::Opcode::WriteStorageS16)};
            if (!swaps && !within(opcode, IR::Opcode::LoadStorageU8, IR::Opcode::LoadStorage128) &&
                !within(opcode, IR::Opcode::StorageAtomicIAdd32,
                        IR::Opcode::StorageAtomicMaxF32x2)) {
                continue;
            }
            const IR::Value binding{inst.Arg(0).Resolve()};
            if (!binding.IsImmediate() || binding.U32() >= loaded.size()) {
                return; // picked at run time
            }
            loaded[binding.U32()] = true;
        }
    }
    for (size_t index = 0; index < loaded.size(); ++index) {
        descriptors[index].never_loaded = !loaded[index];
    }
}

size_t StorageBufferLimit(const HostTranslateInfo& host_info) {
    size_t limit{Info::MAX_SSBOS};
    for (const u32 device_limit : {host_info.max_per_stage_descriptor_storage_buffers,
                                   host_info.max_descriptor_set_storage_buffers}) {
        if (device_limit != 0) {
            limit = (std::min)(limit, size_t{device_limit});
        }
    }
    return limit;
}

void JoinStorageInfo(Info& base, Info& source, size_t limit) {
    base.requires_coherent_global_memory |= source.requires_coherent_global_memory;
    base.native_global_bounds |= source.native_global_bounds;
    base.uses_storage_host_bases |= source.uses_storage_host_bases;
    auto& descriptors = base.storage_buffers_descriptors;
    // Proven for each half alone: the other one may load from any of them.
    for (auto& desc : descriptors) desc.never_loaded = false;
    for (auto& desc : source.storage_buffers_descriptors) desc.never_loaded = false;
    for (auto& desc : source.storage_buffers_descriptors) {
        auto it{std::ranges::find_if(descriptors, [&desc](const auto& existing) {
            return desc.cbuf_index == existing.cbuf_index &&
                   desc.cbuf_offset == existing.cbuf_offset && desc.count == existing.count &&
                   desc.indirect_offset == existing.indirect_offset;
        })};
        if (it != descriptors.end()) {
            if (desc.is_written) {
                // Both stages' writes at constant offsets: the further end; else unknown (0).
                it->written_size = !it->is_written ? desc.written_size
                                   : it->written_size != 0 && desc.written_size != 0 &&
                                           it->written_bound.empty() && desc.written_bound.empty()
                                       ? std::max(it->written_size, desc.written_size)
                                       : 0;
            }
            // Bound programs (compute only) are not joined: unknown.
            if (it->is_written || desc.is_written) {
                it->written_bound.clear();
                it->written_bound_reject = WRITE_BOUND_REJECT_STAGE;
            }
            // Read bounds of both halves: either access may be the furthest.
            if (it->read_bound_reject != 0 || desc.read_bound_reject != 0) {
                it->read_bound.clear();
                it->read_bound_reject = it->read_bound_reject != 0 ? it->read_bound_reject
                                                                   : desc.read_bound_reject;
            } else if (!desc.read_bound.empty()) {
                const bool both{!it->read_bound.empty()};
                it->read_bound.insert(it->read_bound.end(), desc.read_bound.begin(),
                                      desc.read_bound.end());
                if (both) {
                    it->read_bound.push_back(static_cast<u32>(WriteBoundOp::UMax));
                }
            }
            it->is_written |= desc.is_written;
            it->paired_range |= desc.paired_range;
            it->static_size = std::max(it->static_size, desc.static_size);
            // Both stages' accesses at constant offsets: the further end; else unknown (0).
            it->access_size = it->access_size != 0 && desc.access_size != 0
                                  ? std::max(it->access_size, desc.access_size)
                                  : 0;
            continue;
        }
        if (descriptors.size() >= limit) {
            throw NotImplementedException("Binding {} storage buffers to a stage that binds {}",
                                          descriptors.size() + 1, limit);
        }
        descriptors.push_back(desc);
        if (desc.is_written && !desc.written_bound.empty()) {
            descriptors.back().written_bound.clear();
            descriptors.back().written_bound_reject = WRITE_BOUND_REJECT_STAGE;
        }
    }
    base.untracked_global_writes += source.untracked_global_writes;
    base.untracked_global_accesses += source.untracked_global_accesses;
    base.untracked_global_stores += source.untracked_global_stores;
    if (base.untracked_global_accesses != 0 || base.native_global_bounds) {
        // Either half's global fallback may now reach the other half's buffers too.
        for (auto& desc : descriptors) {
            desc.access_size = 0;
            desc.read_bound.clear();
            desc.read_bound_reject = WRITE_BOUND_REJECT_UNTRACKED;
        }
    }
}

} // namespace Shader::Optimization
