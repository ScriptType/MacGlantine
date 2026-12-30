// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <array>
#include <atomic>
#include <span>
#include <vector>

#include <boost/container/static_vector.hpp>

#include "common/common_types.h"

namespace Shader {

/// The stores of a compute program whose reach no WriteBoundOp formula gives
/// (StorageBufferDescriptor::written_size and written_bound both empty): each one's address and
/// the condition it runs under, as one graph over constant buffer words, workgroup and local
/// invocation ids. EvaluateWriteReach runs it for every invocation of a dispatch. Built once by
/// Optimization::BuildWriteReachPass; it never changes and knows no guest address.
struct WriteReachProgram {
    /// A value is 32 bits wide, a condition is bit 0. Operands (a, b, c) are earlier nodes unless
    /// said otherwise. Bits nobody can know (loads, floats, lane ids, matrix instructions, values
    /// that change around a loop) are tracked one by one.
    enum class Op : u8 {
        Const,   ///< a: the value
        Word,    ///< a: index in words
        LocalId, ///< a: axis
        GroupId, ///< a: axis
        Unknown,
        Add,
        Sub,
        Mul,
        And,
        Or,
        Xor,
        Shl,     ///< unknown when b is 32 or more
        Shr,     ///< unknown when b is 32 or more
        Sar,     ///< unknown when b is 32 or more
        Shr64Lo, ///< low word of (b:a) >> c, unknown when c is 64 or more
        Shr64Hi, ///< high word of (b:a) >> c, unknown when c is 64 or more
        Carry,   ///< carry out of a + b
        Eq,
        ULt,
        SLt,
        Select, ///< a ? b : c
        First,  ///< a where all its bits are known, else b
    };
    /// How many of a, b and c are nodes.
    static constexpr int Operands(Op op) {
        switch (op) {
        case Op::Const:
        case Op::Word:
        case Op::LocalId:
        case Op::GroupId:
        case Op::Unknown:
            return 0;
        case Op::Shr64Lo:
        case Op::Shr64Hi:
        case Op::Select:
            return 3;
        default:
            return 2;
        }
    }
    struct Node {
        Op op{};
        u32 a{};
        u32 b{};
        u32 c{};

        auto operator<=>(const Node&) const = default;
    };
    struct Word {
        u32 index;
        u32 offset;

        auto operator<=>(const Word&) const = default;
    };
    static constexpr u32 NoBinding = ~0U;
    struct Store {
        /// The storage buffer it goes through, NoBinding when the translator found none.
        u32 binding;
        /// Offset from the binding's guest pointer (not its aligned base). NoBinding: the low
        /// word of the guest address.
        u32 address;
        /// NoBinding: the high word of the guest address.
        u32 high;
        u32 condition;
        u32 bytes;
        /// It stores all its bytes when it runs (an atomic may leave them as they were).
        bool whole;
    };
    /// A storage buffer pointer, for the stores without a binding: indices in words. In the order
    /// of the bindings.
    struct Pointer {
        u32 binding;
        u32 low;
        u32 high;
    };

    std::vector<Node> nodes;
    /// What a dispatch's result depends on besides its grid, ascending.
    std::vector<Word> words;
    std::vector<Store> stores;
    std::vector<Pointer> pointers;
    /// The bindings the result is for, ascending.
    std::vector<u32> bindings;
    std::array<u32, 3> workgroup_size{};
    u32 alignment{1}; ///< of a storage buffer's start on the host
    bool image_loop{}; ///< synthetic grid.z enumerates iterations of a proved slice loop
};

struct WriteReachPiece {
    u64 begin;
    u64 end;

    auto operator<=>(const WriteReachPiece&) const = default;
};

/// Why a binding has no reach.
enum class WriteReachFailure : u8 {
    None,
    Address, ///< a store whose address nobody can know may run
    Range,   ///< a store may land below the pointer, too far from it, or not on its own alignment
    Work,    ///< too many invocations times values
    Stopped,
};

struct WriteReach {
    static constexpr size_t MaxPieces = 4;

    u32 binding{};
    WriteReachFailure failure{WriteReachFailure::None};
    /// Some byte that may be written lies outside the pieces.
    bool gaps{};
    /// Offsets from the binding's guest pointer: no store lands below lowest or at or past
    /// highest. Both 0 when nothing is written.
    u64 lowest{};
    u64 highest{};
    /// Where the stores without a binding that were taken for this one end, 0: there are none.
    /// Past the range the dispatch bound they lie in no buffer it knows, and then nothing is
    /// known of any of the program's.
    /// (Told of a failed one too.)
    u64 loose{};
    /// The widest store: its offsets from the pointer are multiples of its width. The pointer has
    /// to be one as well, else the host stores to other bytes and nothing is known.
    u32 width{1};
    /// Every byte of a piece is stored by the dispatch, whatever is not known. Ascending.
    boost::container::static_vector<WriteReachPiece, MaxPieces> pieces;

    bool operator==(const WriteReach&) const = default;
};

struct WriteReachLimits {
    /// Values computed (invocations times nodes) for one dispatch.
    u64 work{u64{1} << 32};
    /// Reach the byte maps cover.
    u64 bytes{u64{64} << 20};
};

struct WriteReachCost {
    u64 invocations{};
    u64 values{};
};

/// The reach of each of program.bindings for one dispatch of `grid` workgroups (none 0) whose
/// uniform buffers hold `words` (program.words, in order).
[[nodiscard]] std::vector<WriteReach> EvaluateWriteReach(const WriteReachProgram& program,
                                                         std::span<const u32> words,
                                                         std::array<u32, 3> grid,
                                                         const WriteReachLimits& limits = {},
                                                         const std::atomic<bool>* stop = nullptr,
                                                         WriteReachCost* cost = nullptr);

/// Whether every store without a binding lies in the buffer it was taken for. `room(binding)`:
/// bytes from the binding's pointer to the end of the range that is bound now, 0 when none is.
/// Else such a store may have gone anywhere, and no reach of the program holds.
template <typename Room>
[[nodiscard]] bool LooseStoresInside(std::span<const WriteReach> reaches, Room&& room) {
    for (const WriteReach& reach : reaches) {
        if (reach.loose != 0 && reach.loose > room(reach.binding)) {
            return false;
        }
    }
    return true;
}

} // namespace Shader
