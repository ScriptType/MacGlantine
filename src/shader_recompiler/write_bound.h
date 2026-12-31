// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <bit>
#include <optional>
#include <span>
#include <utility>

#include <boost/container/small_vector.hpp>

#include "common/common_types.h"
#include "shader_recompiler/frontend/ir/opcodes.h"
#include "shader_recompiler/shader_info.h"

namespace Shader {

/// Whether a bound (WriteBoundOp) takes a value from guest memory: a constant buffer word, or the vertex numbers of an indexed draw. The pointer
/// itself (Base) does not count: it is the one the binding was made from. An op this does not know counts.
[[nodiscard]] constexpr bool BoundReadsMemory(std::span<const u32> program) noexcept {
    using Op = WriteBoundOp;
    for (size_t at = 0; at < program.size(); ++at) {
        switch (static_cast<Op>(program[at])) {
        case Op::Const: case Op::Grid: case Op::Range: case Op::Shl: case Op::Shr: case Op::Clamp:
            at += 1;
            break;
        case Op::Base: case Op::Bfe: case Op::Bfi: case Op::End:
            at += 2;
            break;
        case Op::Unknown: case Op::Add: case Op::Sub: case Op::Mul: case Op::And: case Op::Or: case Op::Xor: case Op::UMin: case Op::UMax: case Op::Hull:
        case Op::Instance: case Op::Primitive:
            break;
        default:
            return true;
        }
    }
    return false;
}

[[nodiscard]] inline StoresOnly FindStoresOnly(const Info& info) noexcept {
    StoresOnly found;
    for (size_t index = 0; index < info.storage_buffers_descriptors.size() && index < 64; ++index) {
        const StorageBufferDescriptor& desc = info.storage_buffers_descriptors[index];
        if (!desc.never_loaded || desc.paired_range) continue; // (paired: global accesses try its range too)
        if (!desc.is_written || (desc.written_size == 0 && desc.written_bound.empty())) continue;
        const bool by_memory = desc.written_size != 0 || BoundReadsMemory(desc.written_bound);
        (by_memory ? found.by_memory : found.known) |= u64{1} << index;
    }
    return found;
}

/// The binding's pointer stands in a constant buffer.
struct NoRecord {
    std::optional<u32> operator()(u32) const noexcept {
        return std::nullopt;
    }
};

/// Evaluates a StorageBufferDescriptor::written_bound program (WriteBoundOp) for one dispatch.
///  - pointer: low word of the pointer the binding was made from (WriteBoundOp::Base)
///  - aligned: low word of the binding's aligned base, which the shader's offsets start from
///  - cbuf(index, offset) -> std::optional<u32>: the word the dispatch's uniform buffer holds
///  - grid(axis) -> std::optional<u32>: workgroups on that axis, nothing for an indirect dispatch
///  - draw(kind) -> std::optional<std::pair<u32, u32>>: the [lo, hi] of the draw's vertex index
///    (kind 0, WriteBoundOp::Vertex), instance id (kind 1) or input primitive id (kind 2),
///    nothing when unknown
///  - record(offset) -> std::optional<u32>: the word `offset` bytes behind the place in guest memory
///    the binding's pointer was read from (WriteBoundOp::Record), nothing when that is not known;
///    where it also takes (index, offset, bytes): the word of WriteBoundOp::Behind
/// Returns the bytes from the aligned base past every write, 0 when the dispatch launches no
/// workgroup, and nothing when a write can land anywhere. Read bounds
/// (StorageBufferDescriptor::read_bound) evaluate the same way.
template <typename CbufFn, typename GridFn, typename DrawFn, typename RecordFn = NoRecord>
[[nodiscard]] std::optional<u64> EvaluateBound(std::span<const u32> program, u32 pointer,
                                               u32 aligned, CbufFn&& cbuf, GridFn&& grid,
                                               DrawFn&& draw, RecordFn&& record = {}) {
    using Op = WriteBoundOp;
    constexpr u64 MAX = 0xffffffffULL;
    struct Interval {
        u64 lo;
        u64 hi;
        bool Exact() const {
            return lo == hi;
        }
    };
    constexpr Interval UNKNOWN{0, MAX};
    // All ones up to the highest set bit: x | y and x ^ y stay below it.
    const auto ones = [](u64 value) { return value == 0 ? 0 : (u64{1} << std::bit_width(value)) - 1; };
    boost::container::small_vector<Interval, 16> stack;
    size_t pc = 0;
    bool malformed = false;
    const auto word = [&]() -> u32 {
        if (pc >= program.size()) {
            malformed = true;
            return 0;
        }
        return program[pc++];
    };
    const auto pop = [&]() -> Interval {
        if (stack.empty()) {
            malformed = true;
            return UNKNOWN;
        }
        const Interval value = stack.back();
        stack.pop_back();
        return value;
    };
    while (pc < program.size()) {
        const Op op = static_cast<Op>(program[pc++]);
        Interval result{UNKNOWN};
        switch (op) {
        case Op::Const: {
            const u64 value = word();
            result = {value, value};
            break;
        }
        case Op::Cbuf: {
            const u32 index = word();
            const u32 offset = word();
            if (const std::optional<u32> value = cbuf(index, offset)) {
                result = {*value, *value};
            }
            break;
        }
        case Op::Base: {
            // The shader's offsets start at its own copy of the pointer: the binding's.
            const u32 index = word();
            const u32 offset = word();
            const std::optional<u32> value = cbuf(index, offset);
            if (!value || *value != pointer) {
                return std::nullopt;
            }
            result = {pointer, pointer};
            break;
        }
        case Op::Record: {
            const u32 offset = word();
            const std::optional<u32> value = record(offset);
            if (offset == 0 && value != pointer) {
                return std::nullopt; // offsets count from another pointer
            }
            // (a number of 0 would mean that nothing is written: not believed, the whole binding counts)
            if (value && *value != 0) {
                result = {*value, *value};
            }
            break;
        }
        case Op::Behind: {
            const u32 index = word();
            const u32 offset = word();
            const u32 bytes = word();
            if constexpr (requires { record(index, offset, bytes); }) {
                if (const std::optional<u32> value = record(index, offset, bytes)) {
                    result = {*value, *value};
                }
            }
            break;
        }
        case Op::Grid: {
            const u32 axis = word();
            if (axis >= 3) {
                return std::nullopt;
            }
            if (const std::optional<u32> groups = grid(axis)) {
                if (*groups == 0) {
                    return u64{0}; // no invocation runs
                }
                result = {0, u64{*groups} - 1};
            }
            break;
        }
        case Op::Range:
            result = {0, word()};
            break;
        case Op::Vertex:
        case Op::Instance:
        case Op::Primitive:
            if (const std::optional<std::pair<u32, u32>> range =
                    draw(static_cast<u32>(op) - static_cast<u32>(Op::Vertex))) {
                if (range->first > range->second) {
                    return u64{0}; // no vertex, instance or primitive runs
                }
                result = {range->first, range->second};
            }
            break;
        case Op::Unknown:
            break;
        case Op::Add:
        case Op::Sub:
        case Op::Mul:
        case Op::And:
        case Op::Or:
        case Op::Xor:
        case Op::UMin:
        case Op::UMax:
        case Op::Hull:
        case Op::Bfi:
        case Op::Clamp: {
            const u32 first = op == Op::Bfi ? word() : 0;
            const u32 second = op == Op::Bfi || op == Op::Clamp ? word() : 0;
            const Interval b = pop();
            const Interval a = pop();
            const bool exact = a.Exact() && b.Exact();
            switch (op) {
            case Op::Add:
                if (a.hi + b.hi <= MAX) {
                    result = {a.lo + b.lo, a.hi + b.hi};
                } else if (exact) {
                    result = {(a.lo + b.lo) & MAX, (a.lo + b.lo) & MAX};
                }
                break;
            case Op::Sub:
                if (a.lo >= b.hi) {
                    result = {a.lo - b.hi, a.hi - b.lo};
                } else if (exact) {
                    result = {(a.lo - b.lo) & MAX, (a.lo - b.lo) & MAX};
                }
                break;
            case Op::Mul:
                if (a.hi * b.hi <= MAX) {
                    result = {a.lo * b.lo, a.hi * b.hi};
                } else if (exact) {
                    result = {(a.lo * b.lo) & MAX, (a.lo * b.lo) & MAX};
                }
                break;
            case Op::And:
                result = exact ? Interval{a.lo & b.lo, a.lo & b.lo}
                               : Interval{0, (std::min)(a.hi, b.hi)};
                break;
            case Op::Or:
                result = exact ? Interval{a.lo | b.lo, a.lo | b.lo}
                               : Interval{(std::max)(a.lo, b.lo),
                                          (std::min)(ones((std::max)(a.hi, b.hi)), a.hi + b.hi)};
                break;
            case Op::Xor:
                result = exact ? Interval{a.lo ^ b.lo, a.lo ^ b.lo}
                               : Interval{0, ones((std::max)(a.hi, b.hi))};
                break;
            case Op::UMin:
                result = {(std::min)(a.lo, b.lo), (std::min)(a.hi, b.hi)};
                break;
            case Op::UMax:
                result = {(std::max)(a.lo, b.lo), (std::max)(a.hi, b.hi)};
                break;
            case Op::Hull:
                result = {(std::min)(a.lo, b.lo), (std::max)(a.hi, b.hi)};
                break;
            case Op::Bfi: {
                // (base & ~mask) | ((insert << offset) & mask)
                const u32 offset = first;
                const u32 count = second;
                if (offset >= 32 || count > 32 - offset) {
                    return std::nullopt;
                }
                const u64 mask = ((u64{1} << count) - 1) << offset;
                if (exact) {
                    const u64 value = ((a.lo & ~mask) | ((b.lo << offset) & mask)) & MAX;
                    result = {value, value};
                } else {
                    const u64 field = (std::min)(mask, b.hi << offset);
                    result = {0, (std::min)(MAX, a.hi + field)};
                }
                break;
            }
            case Op::Clamp: {
                // After `if (value >= limit) return;` (exclusive) or `> limit` (inclusive).
                const u64 top = second != 0 ? (b.hi == 0 ? 0 : b.hi - 1) : b.hi;
                result = {(std::min)(a.lo, top), (std::min)(a.hi, top)};
                break;
            }
            default:
                break;
            }
            break;
        }
        case Op::Shl:
        case Op::Shr:
        case Op::Bfe:
        case Op::End: {
            const u32 first = word();
            const u32 second = op == Op::Bfe || op == Op::End ? word() : 0;
            const Interval a = pop();
            if (op == Op::Shl) {
                if (first >= 32) {
                    return std::nullopt;
                }
                if ((a.hi << first) <= MAX) {
                    result = {a.lo << first, a.hi << first};
                } else if (a.Exact()) {
                    result = {(a.lo << first) & MAX, (a.lo << first) & MAX};
                }
            } else if (op == Op::Shr) {
                if (first >= 32) {
                    return std::nullopt;
                }
                result = {a.lo >> first, a.hi >> first};
            } else if (op == Op::Bfe) {
                const u32 offset = first;
                const u32 count = second;
                if (offset >= 32 || count > 32 - offset) {
                    return std::nullopt;
                }
                const u64 mask = (u64{1} << count) - 1;
                if (a.Exact()) {
                    result = {(a.lo >> offset) & mask, (a.lo >> offset) & mask};
                } else if ((a.hi >> offset) <= mask) {
                    result = {a.lo >> offset, a.hi >> offset};
                } else {
                    result = {0, mask};
                }
            } else {
                // The shader's offset is (value + immediate - aligned) modulo 2^32: below the
                // base it would wrap, and past 2^32 - 1 the start would.
                const s64 immediate = static_cast<s32>(first);
                const s64 start_lo = static_cast<s64>(a.lo) + immediate;
                const s64 start_hi = static_cast<s64>(a.hi) + immediate;
                if (start_lo < static_cast<s64>(aligned) || start_hi > static_cast<s64>(MAX)) {
                    return std::nullopt;
                }
                const u64 reach = static_cast<u64>(start_hi) + second - aligned;
                result = {reach, reach};
            }
            break;
        }
        default:
            return std::nullopt;
        }
        if (malformed || stack.size() >= 64) {
            return std::nullopt;
        }
        stack.push_back(result);
    }
    if (stack.size() != 1) {
        return std::nullopt;
    }
    return stack.back().hi;
}

/// EvaluateBound for a dispatch (a compute program has no Vertex, Instance or Primitive).
template <typename CbufFn, typename GridFn, typename RecordFn = NoRecord>
[[nodiscard]] std::optional<u64> EvaluateWriteBound(std::span<const u32> program, u32 pointer,
                                                    u32 aligned, CbufFn&& cbuf, GridFn&& grid,
                                                    RecordFn&& record = {}) {
    return EvaluateBound(program, pointer, aligned, cbuf, grid,
                         [](u32) { return std::optional<std::pair<u32, u32>>{}; }, record);
}

/// Coarse class of a storage buffer's read reach (the s_gate_* counters):
/// bounded (constant offsets, a read_bound program) or why not.
enum class ReadBoundClass : u8 {
    Static,   ///< Every access at a constant offset (access_size)
    Bound,    ///< read_bound
    Loop,     ///< An offset carried around a loop
    Wide,     ///< 64-bit address arithmetic
    Data,     ///< An offset or pointer loaded from memory (or picked at run time)
    Float,    ///< An offset made from a float
    Fallback, ///< The global fallback may reach it
    Other,
    Count,
};

[[nodiscard]] inline ReadBoundClass ClassifyReadBound(const StorageBufferDescriptor& desc) {
    using Opcode = IR::Opcode;
    if (desc.access_size != 0) {
        return ReadBoundClass::Static;
    }
    if (!desc.read_bound.empty()) {
        return ReadBoundClass::Bound;
    }
    switch (desc.read_bound_reject) {
    case WRITE_BOUND_REJECT_LOOP:
        return ReadBoundClass::Loop;
    case WRITE_BOUND_REJECT_LOADED:
    case WRITE_BOUND_REJECT_CANDIDATES:
        return ReadBoundClass::Data;
    case WRITE_BOUND_REJECT_UNTRACKED:
        return ReadBoundClass::Fallback;
    default:
        break;
    }
    if (desc.read_bound_reject == 0 || desc.read_bound_reject >= WRITE_BOUND_REJECT_SPECIAL) {
        return ReadBoundClass::Other;
    }
    switch (static_cast<Opcode>(desc.read_bound_reject - 1)) {
    case Opcode::UnpackUint2x32:
    case Opcode::PackUint2x32:
    case Opcode::IAdd64:
    case Opcode::ConvertU32U64:
        return ReadBoundClass::Wide;
    case Opcode::LoadGlobalU8:
    case Opcode::LoadGlobalS8:
    case Opcode::LoadGlobalU16:
    case Opcode::LoadGlobalS16:
    case Opcode::LoadGlobal32:
    case Opcode::LoadGlobal64:
    case Opcode::LoadGlobal128:
    case Opcode::LoadStorageU8:
    case Opcode::LoadStorageS8:
    case Opcode::LoadStorageU16:
    case Opcode::LoadStorageS16:
    case Opcode::LoadStorage32:
    case Opcode::LoadStorage64:
    case Opcode::LoadStorage128:
        return ReadBoundClass::Data;
    case Opcode::BitCastU32F32:
    case Opcode::ConvertS32F32:
    case Opcode::ConvertU32F32:
        return ReadBoundClass::Float;
    default:
        return ReadBoundClass::Other;
    }
}

} // namespace Shader
