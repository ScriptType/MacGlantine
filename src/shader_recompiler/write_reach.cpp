// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <bit>

#include "shader_recompiler/write_reach.h"

namespace Shader {
namespace {
using Op = WriteReachProgram::Op;
using Node = WriteReachProgram::Node;

/// A value: the bits that are known, and a mask of those that are not (0 in `bits`).
struct Partial {
    u32 bits;
    u32 unknown;
};

constexpr Partial Known(u32 bits) {
    return {bits, 0};
}
constexpr Partial UNKNOWN{0, ~0U};

/// Unknown bits of a sum, difference or product: from the lowest unknown operand bit upwards.
constexpr u32 Upwards(u32 unknown) {
    return unknown | (0U - unknown);
}

constexpr Partial Truth(bool value) {
    return {value ? 1U : 0U, 0};
}
constexpr Partial MAYBE{0, 1};

template <Op op>
Partial Apply(Partial a, Partial b, Partial c) {
    const u32 unknown{a.unknown | b.unknown};
    if constexpr (op == Op::Add || op == Op::Sub || op == Op::Mul) {
        u32 up{Upwards(unknown)};
        if constexpr (op == Op::Mul) {
            if ((a.bits | a.unknown) == 0 || (b.bits | b.unknown) == 0) {
                up = 0;
            }
        }
        const u32 value{op == Op::Add   ? a.bits + b.bits
                        : op == Op::Sub ? a.bits - b.bits
                                        : a.bits * b.bits};
        return {value & ~up, up};
    } else if constexpr (op == Op::And) {
        return {a.bits & b.bits, (a.unknown & (b.bits | b.unknown)) | (b.unknown & a.bits)};
    } else if constexpr (op == Op::Or) {
        const u32 ones{a.bits | b.bits};
        return {ones, unknown & ~ones};
    } else if constexpr (op == Op::Xor) {
        return {(a.bits ^ b.bits) & ~unknown, unknown};
    } else if constexpr (op == Op::Shl || op == Op::Shr || op == Op::Sar) {
        const u32 shift{b.bits & 31};
        const bool bad{b.unknown != 0 || b.bits > 31};
        const auto move{[shift](u32 value) -> u32 {
            if constexpr (op == Op::Shl) {
                return value << shift;
            } else if constexpr (op == Op::Shr) {
                return value >> shift;
            } else {
                return static_cast<u32>(static_cast<s32>(value) >> shift);
            }
        }};
        // An unknown sign bit fills with unknown ones; the known bits have a 0 there.
        const Partial moved{move(a.bits), move(a.unknown)};
        return {bad ? 0U : moved.bits, bad ? ~0U : moved.unknown};
    } else if constexpr (op == Op::Shr64Lo || op == Op::Shr64Hi) {
        const u32 shift{c.bits & 63};
        const bool bad{c.unknown != 0 || c.bits > 63};
        const auto move{[shift](u32 low, u32 high) -> u32 {
            const u64 value{(u64{high} << 32) | low};
            if constexpr (op == Op::Shr64Lo) {
                return static_cast<u32>(value >> shift);
            } else {
                return static_cast<u32>((value >> shift) >> 32);
            }
        }};
        return {bad ? 0U : move(a.bits, b.bits), bad ? ~0U : move(a.unknown, b.unknown)};
    } else if constexpr (op == Op::Carry) {
        return unknown != 0 ? MAYBE : Truth(((u64{a.bits} + b.bits) >> 32) != 0);
    } else if constexpr (op == Op::Eq) {
        const bool differs{((a.bits ^ b.bits) & ~unknown) != 0};
        return differs ? Truth(false) : unknown != 0 ? MAYBE : Truth(true);
    } else if constexpr (op == Op::ULt) {
        return unknown != 0 ? MAYBE : Truth(a.bits < b.bits);
    } else if constexpr (op == Op::SLt) {
        return unknown != 0 ? MAYBE : Truth(static_cast<s32>(a.bits) < static_cast<s32>(b.bits));
    } else if constexpr (op == Op::First) {
        return a.unknown == 0 ? a : b;
    } else {
        static_assert(op == Op::Select);
        const bool yes{(a.bits & 1) != 0};
        const Partial taken{yes ? b : c};
        const u32 either{(b.bits ^ c.bits) | b.unknown | c.unknown};
        const u32 open{(a.unknown & 1) != 0 ? either : taken.unknown};
        return {taken.bits & ~open, open};
    }
}

class Evaluation {
public:
    Evaluation(const WriteReachProgram& program_, std::span<const u32> words_,
               std::array<u32, 3> grid_, const WriteReachLimits& limits_)
        : program{program_}, words{words_}, grid{grid_}, limits{limits_},
          lanes{program_.workgroup_size[0] * program_.workgroup_size[1] *
                program_.workgroup_size[2]} {
        for (const u32 binding : program.bindings) {
            results.push_back({.reach = {.binding = binding}});
        }
        Classify();
    }

    std::vector<WriteReach> Run(const std::atomic<bool>* stop, WriteReachCost* cost) {
        const u64 groups{u64{grid[0]} * grid[1] * grid[2]};
        const u64 per_group{group_nodes.size() + u64{lane_nodes.size()} * lanes +
                            u64{program.stores.size()} * lanes};
        const u64 fixed{u64{program.nodes.size()} * lanes};
        if (cost != nullptr) {
            *cost = {.invocations = groups * lanes, .values = fixed + groups * per_group};
        }
        if (groups != 0 && (per_group > limits.work / groups || fixed > limits.work)) {
            return Fail(WriteReachFailure::Work);
        }
        bits.resize(fixed);
        unknown.resize(fixed);
        for (const u32 node : fixed_nodes) {
            Compute(node, node_lanes[node]);
            Spread(node);
        }
        for (group[2] = 0; group[2] < grid[2]; ++group[2]) {
            for (group[1] = 0; group[1] < grid[1]; ++group[1]) {
                for (group[0] = 0; group[0] < grid[0]; ++group[0]) {
                    if (stop != nullptr && stop->load(std::memory_order_relaxed)) {
                        return Fail(WriteReachFailure::Stopped);
                    }
                    for (const u32 node : group_nodes) {
                        Compute(node, 1);
                        Spread(node);
                    }
                    for (const u32 node : lane_nodes) {
                        Compute(node, lanes);
                    }
                    for (const WriteReachProgram::Store& store : program.stores) {
                        Mark(store);
                    }
                    if (std::ranges::none_of(results, [](const Result& result) {
                            return result.reach.failure == WriteReachFailure::None;
                        })) {
                        return Finish();
                    }
                }
            }
        }
        return Finish();
    }

private:
    struct Result {
        WriteReach reach{};
        std::vector<u64> stored{}; ///< a bit per byte: stored for certain
        std::vector<u64> maybe{};  ///< a bit per byte: perhaps stored
        bool beyond{};             ///< past what the maps cover
    };

    /// What a value depends on decides how often it is computed.
    void Classify() {
        enum : u8 { Local = 1, Group = 2 };
        std::vector<u8> uses(program.nodes.size());
        node_lanes.assign(program.nodes.size(), 1);
        for (u32 index = 0; index < program.nodes.size(); ++index) {
            const Node& node{program.nodes[index]};
            uses[index] = node.op == Op::LocalId ? Local : node.op == Op::GroupId ? Group : 0;
            const u32 operands[3]{node.a, node.b, node.c};
            for (int k = 0; k < WriteReachProgram::Operands(node.op); ++k) {
                uses[index] |= uses[operands[k]];
            }
            if ((uses[index] & Local) != 0) {
                node_lanes[index] = lanes;
            }
            ((uses[index] & Group) == 0 ? fixed_nodes
             : uses[index] == Group     ? group_nodes
                                        : lane_nodes)
                .push_back(index);
        }
    }

    template <Op op>
    void Loop(const Node& node, u32* out_bits, u32* out_unknown, u32 count) const {
        const u32* const ab{&bits[size_t{node.a} * lanes]};
        const u32* const au{&unknown[size_t{node.a} * lanes]};
        const u32* const bb{&bits[size_t{node.b} * lanes]};
        const u32* const bu{&unknown[size_t{node.b} * lanes]};
        const u32* const cb{&bits[size_t{node.c} * lanes]};
        const u32* const cu{&unknown[size_t{node.c} * lanes]};
        for (u32 lane = 0; lane < count; ++lane) {
            const Partial result{
                Apply<op>({ab[lane], au[lane]}, {bb[lane], bu[lane]}, {cb[lane], cu[lane]})};
            out_bits[lane] = result.bits;
            out_unknown[lane] = result.unknown;
        }
    }

    void Compute(u32 index, u32 count) {
        const Node& node{program.nodes[index]};
        u32* const out{&bits[size_t{index} * lanes]};
        u32* const out_unknown{&unknown[size_t{index} * lanes]};
        switch (node.op) {
        case Op::Const:
            out[0] = node.a;
            out_unknown[0] = 0;
            break;
        case Op::Word:
            out[0] = words[node.a];
            out_unknown[0] = 0;
            break;
        case Op::Unknown:
            out[0] = UNKNOWN.bits;
            out_unknown[0] = UNKNOWN.unknown;
            break;
        case Op::GroupId:
            out[0] = group[node.a];
            out_unknown[0] = 0;
            break;
        case Op::LocalId: {
            const auto& size{program.workgroup_size};
            const u32 step{node.a == 0 ? 1 : node.a == 1 ? size[0] : size[0] * size[1]};
            for (u32 lane = 0; lane < count; ++lane) {
                out[lane] = lane / step % size[node.a];
                out_unknown[lane] = 0;
            }
            break;
        }
#define REACH_OP(name)                                                                             \
    case Op::name:                                                                                 \
        Loop<Op::name>(node, out, out_unknown, count);                                             \
        break;
            REACH_OP(Add)
            REACH_OP(Sub)
            REACH_OP(Mul)
            REACH_OP(And)
            REACH_OP(Or)
            REACH_OP(Xor)
            REACH_OP(Shl)
            REACH_OP(Shr)
            REACH_OP(Sar)
            REACH_OP(Shr64Lo)
            REACH_OP(Shr64Hi)
            REACH_OP(Carry)
            REACH_OP(Eq)
            REACH_OP(ULt)
            REACH_OP(SLt)
            REACH_OP(Select)
            REACH_OP(First)
#undef REACH_OP
        }
    }

    /// One value for all invocations of a workgroup, where the users read it.
    void Spread(u32 index) {
        if (node_lanes[index] == 1) {
            const size_t first{size_t{index} * lanes};
            std::fill_n(&bits[first], lanes, u32{bits[first]});
            std::fill_n(&unknown[first], lanes, u32{unknown[first]});
        }
    }

    static void Set(std::vector<u64>& map, u64 begin, u32 bytes) {
        const size_t word{static_cast<size_t>(begin / 64)};
        if (map.size() < word + 2) {
            map.resize((std::max)(word + 2, map.size() * 2));
        }
        const u32 bit{static_cast<u32>(begin % 64)};
        const u64 run{(u64{1} << bytes) - 1};
        map[word] |= run << bit;
        if (bit + bytes > 64) {
            map[word + 1] |= run >> (64 - bit);
        }
    }

    void FailAll(WriteReachFailure failure) {
        for (Result& result : results) {
            if (result.reach.failure == WriteReachFailure::None) {
                result.reach.failure = failure;
            }
        }
    }

    Result* ResultOf(u32 binding) {
        const auto it{std::ranges::find(program.bindings, binding)};
        return it == program.bindings.end()
                   ? nullptr
                   : &results[static_cast<size_t>(it - program.bindings.begin())];
    }

    void Mark(const WriteReachProgram::Store& store) {
        const u32* const address{&bits[size_t{store.address} * lanes]};
        const u32* const address_unknown{&unknown[size_t{store.address} * lanes]};
        const u32* const runs{&bits[size_t{store.condition} * lanes]};
        const u32* const runs_unknown{&unknown[size_t{store.condition} * lanes]};
        const bool global{store.binding == WriteReachProgram::NoBinding};
        Result* result{global ? nullptr : ResultOf(store.binding)};
        if (!global && result->reach.failure != WriteReachFailure::None) {
            return;
        }
        for (u32 lane = 0; lane < lanes; ++lane) {
            const bool certain{(runs[lane] & 1) != 0};
            if (!certain && (runs_unknown[lane] & 1) == 0) {
                continue;
            }
            u64 offset{address[lane]};
            bool open{address_unknown[lane] != 0};
            if (global) {
                const size_t high{size_t{store.high} * lanes + lane};
                open |= unknown[high] != 0;
                if (!open) {
                    result = Nearest((u64{bits[high]} << 32) | address[lane], offset);
                    if (result == nullptr || address[lane] % store.bytes != 0) {
                        FailAll(WriteReachFailure::Range);
                        return;
                    }
                }
            }
            if (open || offset > (u64{1} << 31) || offset % store.bytes != 0) {
                const auto why{open ? WriteReachFailure::Address : WriteReachFailure::Range};
                if (global) {
                    FailAll(why);
                } else {
                    result->reach.failure = why;
                }
                return;
            }
            WriteReach& reach{result->reach};
            const u64 end{offset + store.bytes};
            reach.lowest = reach.highest == 0 ? offset : (std::min)(reach.lowest, offset);
            reach.highest = (std::max)(reach.highest, end);
            reach.width = (std::max)(reach.width, store.bytes);
            if (global) {
                reach.loose = (std::max)(reach.loose, end);
            }
            if (end > limits.bytes) {
                result->beyond = true;
            } else {
                Set(certain && store.whole ? result->stored : result->maybe, offset, store.bytes);
            }
        }
    }

    /// The buffer the program's own code picks: the closest pointer at or below the address, each
    /// aligned down, the first of equal ones.
    Result* Nearest(u64 address, u64& offset) {
        const WriteReachProgram::Pointer* best{};
        u64 base{};
        u64 picked{};
        for (const WriteReachProgram::Pointer& pointer : program.pointers) {
            const u64 value{(u64{words[pointer.high]} << 32) | words[pointer.low]};
            const u64 start{value & ~(u64{program.alignment} - 1)};
            if (start <= address && (best == nullptr || start > base)) {
                best = &pointer;
                base = start;
                picked = value;
            }
        }
        if (best == nullptr || address < picked) {
            return nullptr;
        }
        offset = address - picked;
        return ResultOf(best->binding);
    }

    std::vector<WriteReach> Fail(WriteReachFailure failure) {
        FailAll(failure);
        return Finish();
    }

    std::vector<WriteReach> Finish() {
        std::vector<WriteReach> out;
        for (Result& result : results) {
            WriteReach& reach{result.reach};
            if (reach.failure != WriteReachFailure::None) {
                out.push_back(
                    {.binding = reach.binding, .failure = reach.failure, .loose = reach.loose});
                continue;
            }
            reach.gaps = result.beyond;
            for (size_t word = 0; word < result.maybe.size(); ++word) {
                const u64 stored{word < result.stored.size() ? result.stored[word] : 0};
                reach.gaps |= (result.maybe[word] & ~stored) != 0;
            }
            FindPieces(result.stored, reach);
            out.push_back(reach);
        }
        return out;
    }

    static void FindPieces(const std::vector<u64>& map, WriteReach& reach) {
        const u64 size{u64{map.size()} * 64};
        const auto next{[&](u64 from, bool set) {
            while (from < size) {
                const u64 word{set ? map[from / 64] : ~map[from / 64]};
                const u64 rest{word >> (from % 64)};
                if (rest != 0) {
                    return from + static_cast<u64>(std::countr_zero(rest));
                }
                from = (from / 64 + 1) * 64;
            }
            return size;
        }};
        for (u64 begin = next(0, true); begin < size;) {
            const u64 end{next(begin, false)};
            if (reach.pieces.size() == WriteReach::MaxPieces) {
                reach.pieces.clear();
                reach.gaps = true;
                return;
            }
            reach.pieces.push_back({begin, end});
            begin = next(end, true);
        }
    }

    const WriteReachProgram& program;
    std::span<const u32> words;
    std::array<u32, 3> grid;
    WriteReachLimits limits;
    u32 lanes;
    std::array<u32, 3> group{};
    std::vector<u32> node_lanes;
    std::vector<u32> fixed_nodes; ///< the same for every workgroup
    std::vector<u32> group_nodes; ///< one value for a workgroup
    std::vector<u32> lane_nodes;
    std::vector<u32> bits;
    std::vector<u32> unknown;
    std::vector<Result> results;
};
} // Anonymous namespace

std::vector<WriteReach> EvaluateWriteReach(const WriteReachProgram& program,
                                           std::span<const u32> words, std::array<u32, 3> grid,
                                           const WriteReachLimits& limits,
                                           const std::atomic<bool>* stop, WriteReachCost* cost) {
    return Evaluation{program, words, grid, limits}.Run(stop, cost);
}

} // namespace Shader
