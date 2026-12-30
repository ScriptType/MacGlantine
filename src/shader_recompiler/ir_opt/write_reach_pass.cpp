// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <array>
#include <map>
#include <memory>
#include <optional>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "shader_recompiler/frontend/ir/basic_block.h"
#include "shader_recompiler/frontend/ir/value.h"
#include "shader_recompiler/frontend/ir/modifiers.h"
#include "shader_recompiler/ir_opt/passes.h"
#include "shader_recompiler/write_reach.h"

namespace Shader::Optimization {
namespace {
using Reach = WriteReachProgram;
using Op = Reach::Op;
using Node = Reach::Node;
using Type = IR::AbstractSyntaxNode::Type;

/// Past these the program gets no reach.
constexpr size_t MaxNodes = 1U << 16;
constexpr size_t MaxSteps = 1U << 20;
/// A constant buffer has 64 KiB; what lies behind (a negative offset too) is no word of it.
constexpr u32 MaxCbufOffset = 0xfff8;

struct StoreKind {
    u32 bytes;
    bool whole;
    bool global;
};

std::optional<StoreKind> KindOf(IR::Opcode opcode) {
    switch (opcode) {
    case IR::Opcode::WriteStorageU8:
    case IR::Opcode::WriteStorageS8:
        return StoreKind{1, true, false};
    case IR::Opcode::WriteStorageU16:
    case IR::Opcode::WriteStorageS16:
        return StoreKind{2, true, false};
    case IR::Opcode::WriteStorage32:
        return StoreKind{4, true, false};
    case IR::Opcode::WriteStorage64:
        return StoreKind{8, true, false};
    case IR::Opcode::WriteStorage128:
        return StoreKind{16, true, false};
    case IR::Opcode::WriteGlobalU8:
    case IR::Opcode::WriteGlobalS8:
        return StoreKind{1, true, true};
    case IR::Opcode::WriteGlobalU16:
    case IR::Opcode::WriteGlobalS16:
        return StoreKind{2, true, true};
    case IR::Opcode::WriteGlobal32:
        return StoreKind{4, true, true};
    case IR::Opcode::WriteGlobal64:
        return StoreKind{8, true, true};
    case IR::Opcode::WriteGlobal128:
        return StoreKind{16, true, true};
    default:
        const bool global{opcode >= IR::Opcode::GlobalAtomicIAdd32 &&
                          opcode <= IR::Opcode::GlobalAtomicMaxF32x2};
        if (global || (opcode >= IR::Opcode::StorageAtomicIAdd32 &&
                       opcode <= IR::Opcode::StorageAtomicMaxF32x2)) {
            const IR::Type type{IR::TypeOf(opcode)};
            const bool wide{type == IR::Type::U64 || type == IR::Type::U32x2 ||
                            type == IR::Type::F32x2};
            return StoreKind{wide ? 8U : 4U, false, global};
        }
        return std::nullopt;
    }
}

/// A node says what can be known of a value, not which value it is: every load is the one Unknown
/// node. Equal nodes may be folded, for they are known to the same extent. That two values are
/// equal, or that nobody left a path, never follows from equal nodes.
class Builder {
public:
    Builder(IR::Program& program_, u32 alignment_)
        : program{program_}, list{program_.syntax_list}, alignment{alignment_} {}

    std::shared_ptr<const Reach> Build() {
        const auto& descriptors{program.info.storage_buffers_descriptors};
        bool global_store{};
        for (const IR::Block* const block : program.blocks) {
            for (const IR::Inst& inst : block->Instructions()) {
                const std::optional<StoreKind> kind{KindOf(inst.GetOpcode())};
                global_store |= kind && kind->global;
            }
        }
        for (u32 index = 0; index < descriptors.size(); ++index) {
            const StorageBufferDescriptor& desc{descriptors[index]};
            // A written_bound is only an end, and often past the last byte: this says more. A
            // store without a binding may land in any of them.
            if (global_store || (desc.is_written && desc.written_size == 0)) {
                wanted.push_back(index);
            }
        }
        // Such a store is routed at run time (EmitContext::DefineGlobalMemoryFunctions). Only the
        // plain way is followed: the closest aligned constant buffer pointer.
        if (global_store && (!program.info.native_global_bounds ||
                             std::ranges::any_of(descriptors, [](const auto& desc) {
                                 return desc.paired_range || desc.indirect_offset != ~0U;
                             }))) {
            return nullptr;
        }
        if (wanted.empty() || !IndexSyntax()) {
            return nullptr;
        }
        State state{.condition = Constant(1)};
        if (!Walk(0, list.size(), state) || stores.empty()) {
            return nullptr;
        }
        auto result{std::make_shared<Reach>()};
        if (!global_store) {
            // Offsets do not depend on where the buffers are, and a result is good for every
            // place: what still uses a pointer word otherwise is unknown.
            for (const StorageBufferDescriptor& desc : descriptors) {
                for (const u32 offset : {desc.cbuf_offset, desc.cbuf_offset + 4}) {
                    const auto it{word_indices.find({desc.cbuf_index, offset})};
                    if (it == word_indices.end()) {
                        continue;
                    }
                    for (Node& node : nodes) {
                        if (node.op == Op::Word && node.a == it->second) {
                            node = {Op::Unknown};
                        }
                    }
                }
            }
        }
        if (global_store) {
            for (u32 index = 0; index < descriptors.size(); ++index) {
                const StorageBufferDescriptor& desc{descriptors[index]};
                result->pointers.push_back({index, WordIndex(desc.cbuf_index, desc.cbuf_offset),
                                            WordIndex(desc.cbuf_index, desc.cbuf_offset + 4)});
            }
        }
        Finish(*result);
        return result;
    }

private:
    /// The nodes of a value: up to four words (a U64 is two).
    using Parts = std::array<u32, 4>;

    struct State {
        u32 condition;   ///< the invocations that get here
        bool returned{}; ///< the syntax list ended this path
        bool left{};     ///< some invocations may have left it on the way
    };

    u32 Add(Node node) {
        const auto [it, inserted]{known.try_emplace(node, static_cast<u32>(nodes.size()))};
        if (inserted) {
            nodes.push_back(node);
        }
        return it->second;
    }
    u32 Constant(u32 value) {
        return Add({Op::Const, value});
    }
    u32 Unknown() {
        return Add({Op::Unknown});
    }
    u32 WordIndex(u32 index, u32 offset) {
        const auto [it, inserted]{
            word_indices.try_emplace({index, offset}, static_cast<u32>(words.size()))};
        if (inserted) {
            words.push_back({index, offset});
        }
        return it->second;
    }
    std::optional<u32> ConstantOf(u32 node) const {
        return nodes[node].op == Op::Const ? std::optional{nodes[node].a} : std::nullopt;
    }

    /// Only what keeps equal values equal nodes and drops known conditions.
    u32 Make(Op op, u32 a, u32 b, u32 c = 0) {
        const std::optional<u32> x{ConstantOf(a)};
        const std::optional<u32> y{ConstantOf(b)};
        if ((op == Op::Add || op == Op::Sub) &&
            (nodes[a].op == Op::Unknown || nodes[b].op == Op::Unknown)) {
            return Unknown();
        }
        switch (op) {
        case Op::Add:
            if (x && y) {
                return Constant(*x + *y);
            }
            if (x && *x == 0) {
                return b;
            }
            if (y && *y == 0) {
                return a;
            }
            break;
        case Op::Sub:
            if (x && y) {
                return Constant(*x - *y);
            }
            if (y && *y == 0) {
                return a;
            }
            break;
        case Op::And:
            if (x && y) {
                return Constant(*x & *y);
            }
            if ((x && *x == 0) || (y && *y == ~0U) || a == b) {
                return a;
            }
            if ((y && *y == 0) || (x && *x == ~0U)) {
                return b;
            }
            break;
        case Op::Or:
            if (x && y) {
                return Constant(*x | *y);
            }
            if ((x && *x == ~0U) || (y && *y == 0) || a == b) {
                return a;
            }
            if ((y && *y == ~0U) || (x && *x == 0)) {
                return b;
            }
            break;
        case Op::Xor:
            if (x && y) {
                return Constant(*x ^ *y);
            }
            if (y && *y == 0) {
                return a;
            }
            // (v ^ k) ^ k
            if (y && nodes[a].op == Op::Xor && nodes[a].b == b) {
                return nodes[a].a;
            }
            break;
        case Op::Select:
            if (b == c) {
                return b;
            }
            if (x) {
                return (*x & 1) != 0 ? b : c;
            }
            break;
        default:
            break;
        }
        return Add({op, a, b, c});
    }
    u32 Both(u32 a, u32 b) { // of conditions
        const std::optional<u32> x{ConstantOf(a)};
        const std::optional<u32> y{ConstantOf(b)};
        if (x) {
            return (*x & 1) != 0 ? b : a;
        }
        if (y) {
            return (*y & 1) != 0 ? a : b;
        }
        return Make(Op::And, a, b);
    }
    u32 Either(u32 a, u32 b) {
        const std::optional<u32> x{ConstantOf(a)};
        const std::optional<u32> y{ConstantOf(b)};
        if (x) {
            return (*x & 1) != 0 ? a : b;
        }
        if (y) {
            return (*y & 1) != 0 ? b : a;
        }
        return Make(Op::Or, a, b);
    }
    u32 Negate(u32 a) {
        return Make(Op::Xor, a, Constant(1));
    }

#include "shader_recompiler/ir_opt/image_reach.inc"

    /// Finds each If's end, each loop's header and end, and each block's place.
    bool IndexSyntax() {
        std::vector<size_t> open;
        partner.assign(list.size(), 0);
        for (size_t index = 0; index < list.size(); ++index) {
            const IR::AbstractSyntaxNode& node{list[index]};
            switch (node.type) {
            case Type::Block:
                place.emplace(node.data.block, index);
                break;
            case Type::If:
            case Type::Loop:
                open.push_back(index);
                break;
            case Type::EndIf:
            case Type::Repeat: {
                const Type want{node.type == Type::EndIf ? Type::If : Type::Loop};
                if (open.empty() || list[open.back()].type != want) {
                    return false;
                }
                partner[index] = open.back();
                partner[open.back()] = index;
                open.pop_back();
                break;
            }
            default:
                break;
            }
        }
        return open.empty();
    }

    bool Walk(size_t index, size_t end, State& state) {
        while (index < end) {
            if (++steps > MaxSteps || nodes.size() > MaxNodes) {
                return false;
            }
            const IR::AbstractSyntaxNode& node{list[index]};
            switch (node.type) {
            case Type::Block:
                if (index + 1 < list.size() && list[index + 1].type == Type::Loop) {
                    if (!WalkLoop(index, state)) {
                        return false;
                    }
                    index = partner[index + 1] + 1;
                    continue;
                }
                if (!VisitBlock(index, state)) {
                    return false;
                }
                break;
            case Type::If: {
                const u32 condition{Part(IR::Value{node.data.if_node.cond})};
                conditions[index] = condition;
                const u32 enters{Both(state.condition, condition)};
                State body{.condition = enters};
                if (!Walk(index + 1, partner[index], body)) {
                    return false;
                }
                const u32 passes{Both(state.condition, Negate(condition))};
                state.left |= body.left || body.returned;
                if (body.returned) {
                    state.condition = passes;
                } else if (body.left) {
                    state.condition = Either(passes, body.condition);
                }
                index = partner[index] + 1;
                continue;
            }
            case Type::Break: {
                const u32 condition{Part(IR::Value{node.data.break_node.cond})};
                if (!loops.empty()) {
                    loops.back().leaves =
                        Either(loops.back().leaves, Both(state.condition, condition));
                }
                state.condition = Both(state.condition, Negate(condition));
                state.left = true;
                break;
            }
            case Type::Return:
            case Type::Unreachable:
                state.returned = true;
                ++returns;
                break;
            default:
                return false; // Loop without its header, EndIf or Repeat without a start
            }
            ++index;
        }
        return true;
    }

    /// Values are those of any iteration: what the header's phis carry is taken as unchanged and
    /// that is proven at the back edge; a phi that fails is unknown, and the loop starts again.
    bool WalkLoop(size_t header, State& state) {
        const size_t repeat{partner[header + 1]};
        std::unordered_set<const IR::Inst*> changing;
        const size_t first_store{stores.size()};
        while (true) {
            const size_t returns_before{returns};
            std::vector<std::pair<const IR::Inst*, Parts>> assumed;
            stores.resize(first_store);
            for (const IR::Inst& inst : list[header].data.block->Instructions()) {
                if (inst.GetOpcode() != IR::Opcode::Phi) {
                    break;
                }
                Parts entry{Unknowns()};
                if (&inst == slice_phi) {
                    const u32 first = PhiOf(inst, [&](size_t from) { return from < header; })[0];
                    if (first != Add({Op::LocalId, 2})) return false;
                    slice_id = Make(Op::Add, first, Make(Op::Mul, Add({Op::GroupId, 2}), Constant(program.workgroup_size[2])));
                    entry[0] = slice_id;
                } else
                if (!changing.contains(&inst)) {
                    entry = PhiOf(inst, [&](size_t from) { return from < header; });
                    assumed.emplace_back(&inst, entry);
                }
                values.insert_or_assign(&inst, entry);
            }
            loops.push_back({Constant(0)});
            State body{.condition = state.condition};
            const bool walked{VisitBlock(header, body, true) && Walk(header + 2, repeat, body)};
            const u32 leaves{loops.back().leaves};
            loops.pop_back();
            if (!walked) {
                return false;
            }
            bool again{};
            for (const auto& [inst, entry] : assumed) {
                const Parts back{PhiOf(*inst, [&](size_t from) { return from >= header; })};
                if (back != entry) {
                    changing.insert(inst);
                    again = true;
                }
            }
            if (again) {
                continue;
            }
            if (returns != returns_before) {
                state.left = true;
                state.condition = body.returned ? leaves : Either(leaves, body.condition);
            }
            return true;
        }
    }

    Parts Unknowns() {
        const u32 unknown{Unknown()};
        return {unknown, unknown, unknown, unknown};
    }

    /// The value a phi takes from the blocks `from` accepts, unknown unless it is one value.
    template <typename From>
    Parts PhiOf(const IR::Inst& phi, From&& from) {
        std::optional<Parts> result;
        for (size_t arg = 0; arg < phi.NumArgs(); ++arg) {
            const auto it{place.find(phi.PhiBlock(arg))};
            if (it == place.end()) {
                return Unknowns();
            }
            if (!from(it->second)) {
                continue;
            }
            const Parts parts{PartsOf(phi.Arg(arg))};
            if (result && *result != parts) {
                return Unknowns();
            }
            result = parts;
        }
        return result ? *result : Unknowns();
    }

    Parts VisitPhi(const IR::Inst& phi, size_t index) {
        if (index != 0 && list[index - 1].type == Type::EndIf) {
            const size_t end{index - 1};
            const size_t begin{partner[end]};
            const auto inside{[&](size_t from) { return from > begin && from < end; }};
            bool any_inside{};
            bool any_outside{};
            for (size_t arg = 0; arg < phi.NumArgs(); ++arg) {
                const auto it{place.find(phi.PhiBlock(arg))};
                if (it == place.end()) {
                    return Unknowns();
                }
                (inside(it->second) ? any_inside : any_outside) = true;
            }
            if (any_inside && any_outside) {
                const Parts body{PhiOf(phi, inside)};
                const Parts rest{PhiOf(phi, [&](size_t from) { return !inside(from); })};
                Parts result;
                for (size_t part = 0; part < result.size(); ++part) {
                    result[part] = Make(Op::Select, conditions.at(begin), body[part], rest[part]);
                }
                return result;
            }
        }
        return PhiOf(phi, [](size_t) { return true; });
    }

    bool VisitBlock(size_t index, const State& state, bool loop_header = false) {
        for (const IR::Inst& inst : list[index].data.block->Instructions()) {
            if (++steps > MaxSteps || nodes.size() > MaxNodes) {
                return false;
            }
            const IR::Opcode opcode{inst.GetOpcode()};
            if (opcode == IR::Opcode::Phi) {
                if (!loop_header) {
                    values.insert_or_assign(&inst, VisitPhi(inst, index));
                }
                continue;
            }
            if (image_mode) {
                if (opcode == IR::Opcode::ImageWrite) ImageStore(inst, index, state.condition);
            } else
            if (const std::optional<StoreKind> kind{KindOf(opcode)}) {
                VisitStore(inst, *kind, state.condition);
            }
            if (const std::optional<Parts> parts{Visit(inst)}) {
                values.insert_or_assign(&inst, *parts);
            } else {
                values.erase(&inst);
            }
        }
        return true;
    }

    void VisitStore(const IR::Inst& inst, const StoreKind& kind, u32 condition) {
        if (kind.global) {
            const Parts address{PartsOf(inst.Arg(0))};
            stores.push_back(
                {Reach::NoBinding, address[0], address[1], condition, kind.bytes, kind.whole});
            return;
        }
        const IR::Value binding{inst.Arg(0).Resolve()};
        if (!binding.IsImmediate()) {
            // Any of them: an address nobody knows.
            stores.push_back(
                {Reach::NoBinding, Unknown(), Unknown(), condition, kind.bytes, kind.whole});
            return;
        }
        if (!std::ranges::binary_search(wanted, binding.U32())) {
            return;
        }
        stores.push_back({binding.U32(), FromPointer(Part(inst.Arg(1)), binding.U32()), 0,
                          condition, kind.bytes, kind.whole});
    }

    /// `offset` counts from the binding's aligned base, pointer & ~(alignment - 1): the same from
    /// the pointer itself, without the pointer word. Unknown when that is not how it was made.
    u32 FromPointer(u32 offset, u32 binding) {
        const StorageBufferDescriptor& desc{program.info.storage_buffers_descriptors[binding]};
        const Node root{nodes[offset]};
        if (desc.indirect_offset != ~0U || root.op != Op::Sub) {
            return Unknown();
        }
        const u32 pointer{Add({Op::Word, WordIndex(desc.cbuf_index, desc.cbuf_offset)})};
        const Node base{nodes[root.b]};
        if (root.b != pointer && !(base.op == Op::And && base.a == pointer && ConstantOf(base.b))) {
            return Unknown();
        }
        return Without(root.a, pointer);
    }

    /// A value made from a pointer word, in the two ways a register that held both shows it:
    /// minus: value - pointer; plain: the value itself. Each is unknown in the invocations where
    /// it would need the pointer word, so where both forms of a sum are known they are equal.
    struct Split {
        u32 minus;
        u32 plain;
        bool made; ///< from the pointer, by some path
    };

    /// value - pointer. Operands come before their users: ascending order needs no recursion.
    u32 Without(u32 value, u32 pointer) {
        auto& done{without[pointer]};
        std::vector<u32> pending{value};
        std::vector<u32> order;
        std::unordered_set<u32> seen;
        while (!pending.empty()) {
            const u32 node{pending.back()};
            pending.pop_back();
            if (done.contains(node) || !seen.insert(node).second) {
                continue;
            }
            order.push_back(node);
            const Node& n{nodes[node]};
            if (n.op == Op::Add || n.op == Op::Sub) {
                pending.push_back(n.a);
                pending.push_back(n.b);
            } else if (n.op == Op::Select) {
                pending.push_back(n.b);
                pending.push_back(n.c);
            }
        }
        std::ranges::sort(order);
        const u32 unknown{Unknown()};
        for (const u32 node : order) {
            const Node n{nodes[node]};
            Split split{unknown, node, false};
            if (node == pointer) {
                split = {Constant(0), unknown, true};
            } else if (n.op == Op::Add || n.op == Op::Sub) {
                const Split a{done.at(n.a)};
                const Split b{done.at(n.b)};
                if (a.made || b.made) {
                    const u32 left{Make(n.op, a.minus, b.plain)};
                    const u32 plain{Make(n.op, a.plain, b.plain)};
                    split = n.op == Op::Add
                                ? Split{First(left, Make(Op::Add, a.plain, b.minus)), plain, true}
                                : Split{left, First(plain, Make(Op::Sub, a.minus, b.minus)), true};
                }
            } else if (n.op == Op::Select) {
                const Split b{done.at(n.b)};
                const Split c{done.at(n.c)};
                if (b.made || c.made) {
                    split = {Make(Op::Select, n.a, b.minus, c.minus),
                             Make(Op::Select, n.a, b.plain, c.plain), true};
                }
            }
            done.insert_or_assign(node, split);
        }
        return done.at(value).minus;
    }

    u32 First(u32 a, u32 b) {
        return nodes[a].op == Op::Unknown   ? b
               : nodes[b].op == Op::Unknown ? a
                                            : Make(Op::First, a, b);
    }

    u32 Part(const IR::Value& value, size_t part = 0) {
        return PartsOf(value)[part];
    }

    Parts PartsOf(const IR::Value& raw) {
        const IR::Value value{raw.Resolve()};
        if (value.IsImmediate()) {
            Parts parts{Unknowns()};
            switch (value.Type()) {
            case IR::Type::U1:
                parts[0] = Constant(value.U1() ? 1 : 0);
                break;
            case IR::Type::U32:
                parts[0] = Constant(value.U32());
                break;
            case IR::Type::U64:
                parts[0] = Constant(static_cast<u32>(value.U64()));
                parts[1] = Constant(static_cast<u32>(value.U64() >> 32));
                break;
            default:
                break;
            }
            return parts;
        }
        const auto it{values.find(value.InstRecursive())};
        return it == values.end() ? Unknowns() : it->second;
    }

    u32 Compare(IR::Opcode opcode, u32 a, u32 b) {
        switch (opcode) {
        case IR::Opcode::SLessThan:
            return Make(Op::SLt, a, b);
        case IR::Opcode::ULessThan:
            return Make(Op::ULt, a, b);
        case IR::Opcode::SGreaterThan:
            return Make(Op::SLt, b, a);
        case IR::Opcode::UGreaterThan:
            return Make(Op::ULt, b, a);
        case IR::Opcode::SLessThanEqual:
            return Negate(Make(Op::SLt, b, a));
        case IR::Opcode::ULessThanEqual:
            return Negate(Make(Op::ULt, b, a));
        case IR::Opcode::SGreaterThanEqual:
            return Negate(Make(Op::SLt, a, b));
        case IR::Opcode::UGreaterThanEqual:
            return Negate(Make(Op::ULt, a, b));
        case IR::Opcode::IEqual:
            return Make(Op::Eq, a, b);
        default:
            return Negate(Make(Op::Eq, a, b)); // INotEqual
        }
    }

    /// Word `plus / 4` of a load of `bytes`: only where the host reads that very word.
    u32 Cbuf(const IR::Inst& inst, u32 plus, u32 bytes) {
        const IR::Value index{inst.Arg(0).Resolve()};
        const IR::Value offset{inst.Arg(1).Resolve()};
        if (!index.IsImmediate() || !offset.IsImmediate() || offset.U32() % bytes != 0 ||
            offset.U32() > MaxCbufOffset) {
            return Unknown();
        }
        return Add({Op::Word, WordIndex(index.U32(), offset.U32() + plus)});
    }

    /// The nodes of an instruction's result, nothing when no part of it can be known.
    std::optional<Parts> Visit(const IR::Inst& inst) {
        const auto one{[&](u32 node) {
            Parts parts{Unknowns()};
            parts[0] = node;
            return std::optional{parts};
        }};
        const auto two{[&](u32 low, u32 high) {
            Parts parts{Unknowns()};
            parts[0] = low;
            parts[1] = high;
            return std::optional{parts};
        }};
        const auto arg{[&](size_t index) { return Part(inst.Arg(index)); }};
        const auto binary{[&](Op op) { return one(Make(op, arg(0), arg(1))); }};
        const IR::Opcode opcode{inst.GetOpcode()};
        switch (opcode) {
        case IR::Opcode::Identity:
        case IR::Opcode::ConditionRef:
            return PartsOf(inst.Arg(0));
        case IR::Opcode::GetCbufU32:
            return one(Cbuf(inst, 0, 4));
        case IR::Opcode::GetCbufU32x2:
            return two(Cbuf(inst, 0, 8), Cbuf(inst, 4, 8));
        case IR::Opcode::WorkgroupId:
        case IR::Opcode::LocalInvocationId: {
            const Op op{opcode == IR::Opcode::WorkgroupId ? Op::GroupId : Op::LocalId};
            Parts parts{Unknowns()};
            for (u32 axis = 0; axis < 3; ++axis) {
                parts[axis] = Add({op, axis});
            }
            if (slice_phi && op == Op::GroupId) parts[2] = Constant(0);
            return parts;
        }
        case IR::Opcode::StorageBufferBase:
            // What the host bound the buffer from: the pointer's aligned value. Whoever asks for
            // the reach checks that the word still holds the pointer.
            return one(arg(1));
        case IR::Opcode::CompositeConstructU32x2:
        case IR::Opcode::CompositeConstructU32x3:
        case IR::Opcode::CompositeConstructU32x4: {
            Parts parts{Unknowns()};
            for (size_t part = 0; part < inst.NumArgs(); ++part) {
                parts[part] = arg(part);
            }
            return parts;
        }
        case IR::Opcode::CompositeExtractU32x2:
        case IR::Opcode::CompositeExtractU32x3:
        case IR::Opcode::CompositeExtractU32x4: {
            const IR::Value part{inst.Arg(1).Resolve()};
            if (!part.IsImmediate() || part.U32() >= 4) {
                return std::nullopt;
            }
            return one(Part(inst.Arg(0), part.U32()));
        }
        case IR::Opcode::PackUint2x32:
        case IR::Opcode::UnpackUint2x32: {
            const Parts parts{PartsOf(inst.Arg(0))};
            return two(parts[0], parts[1]);
        }
        case IR::Opcode::SelectU1:
        case IR::Opcode::SelectU32:
        case IR::Opcode::SelectU64: {
            const Parts yes{PartsOf(inst.Arg(1))};
            const Parts no{PartsOf(inst.Arg(2))};
            return two(Make(Op::Select, arg(0), yes[0], no[0]),
                       Make(Op::Select, arg(0), yes[1], no[1]));
        }
        case IR::Opcode::GetCarryFromOp: {
            const IR::Value op{inst.Arg(0).Resolve()};
            if (op.IsImmediate() || op.InstRecursive()->GetOpcode() != IR::Opcode::IAdd32) {
                return std::nullopt;
            }
            const IR::Inst& add{*op.InstRecursive()};
            return one(Make(Op::Carry, Part(add.Arg(0)), Part(add.Arg(1))));
        }
        case IR::Opcode::IAdd32:
            return binary(Op::Add);
        case IR::Opcode::ISub32:
            return binary(Op::Sub);
        case IR::Opcode::IMul32:
            return binary(Op::Mul);
        case IR::Opcode::INeg32:
            return one(Make(Op::Sub, Constant(0), arg(0)));
        case IR::Opcode::ShiftLeftLogical32:
            return binary(Op::Shl);
        case IR::Opcode::ShiftRightLogical32:
            return binary(Op::Shr);
        case IR::Opcode::ShiftRightArithmetic32:
            return binary(Op::Sar);
        case IR::Opcode::ShiftRightLogical64: {
            const Parts x{PartsOf(inst.Arg(0))};
            const u32 shift{arg(1)};
            return two(Make(Op::Shr64Lo, x[0], x[1], shift), Make(Op::Shr64Hi, x[0], x[1], shift));
        }
        case IR::Opcode::BitwiseAnd32:
        case IR::Opcode::LogicalAnd:
            return binary(Op::And);
        case IR::Opcode::BitwiseOr32:
        case IR::Opcode::LogicalOr:
            return binary(Op::Or);
        case IR::Opcode::BitwiseXor32:
        case IR::Opcode::LogicalXor:
            return binary(Op::Xor);
        case IR::Opcode::BitwiseNot32:
            return one(Make(Op::Xor, arg(0), Constant(~0U)));
        case IR::Opcode::LogicalNot:
            return one(Negate(arg(0)));
        case IR::Opcode::BitFieldUExtract: {
            const std::optional<u32> offset{ConstantOf(arg(1))};
            const std::optional<u32> count{ConstantOf(arg(2))};
            if (!offset || !count || *offset >= 32 || *count > 32 - *offset) {
                return std::nullopt;
            }
            const u32 shifted{*offset == 0 ? arg(0) : Make(Op::Shr, arg(0), Constant(*offset))};
            const u32 mask{*count == 32 ? ~0U : (1U << *count) - 1};
            return one(Make(Op::And, shifted, Constant(mask)));
        }
        case IR::Opcode::SMin32:
        case IR::Opcode::UMin32: {
            const u32 x{arg(0)};
            const u32 y{arg(1)};
            const Op less{opcode == IR::Opcode::SMin32 ? Op::SLt : Op::ULt};
            return one(Make(Op::Select, Make(less, x, y), x, y));
        }
        case IR::Opcode::SMax32:
        case IR::Opcode::UMax32: {
            const u32 x{arg(0)};
            const u32 y{arg(1)};
            const Op less{opcode == IR::Opcode::SMax32 ? Op::SLt : Op::ULt};
            return one(Make(Op::Select, Make(less, x, y), y, x));
        }
        case IR::Opcode::SLessThan:
        case IR::Opcode::ULessThan:
        case IR::Opcode::IEqual:
        case IR::Opcode::SLessThanEqual:
        case IR::Opcode::ULessThanEqual:
        case IR::Opcode::SGreaterThan:
        case IR::Opcode::UGreaterThan:
        case IR::Opcode::INotEqual:
        case IR::Opcode::SGreaterThanEqual:
        case IR::Opcode::UGreaterThanEqual:
            return one(Compare(opcode, arg(0), arg(1)));
        default:
            return std::nullopt;
        }
    }

    /// Keeps what the stores use, in order, and the words that are left.
    void Finish(Reach& out) {
        std::vector<bool> used(nodes.size());
        for (const Reach::Store& store : stores) {
            used[store.address] = true;
            used[store.condition] = true;
            if (store.binding == Reach::NoBinding) {
                used[store.high] = true;
            }
        }
        for (size_t index = nodes.size(); index-- > 0;) {
            if (!used[index]) {
                continue;
            }
            const Node& node{nodes[index]};
            const int count{Reach::Operands(node.op)};
            if (count >= 2) {
                used[node.a] = true;
                used[node.b] = true;
            }
            if (count == 3) {
                used[node.c] = true;
            }
        }
        std::vector<u32> renamed(nodes.size());
        // Ascending, so that a dispatch reads each constant buffer once.
        std::map<Reach::Word, u32> word_names;
        for (size_t index = 0; index < nodes.size(); ++index) {
            if (used[index] && nodes[index].op == Op::Word) {
                word_names.emplace(words[nodes[index].a], 0);
            }
        }
        for (const Reach::Pointer& pointer : out.pointers) {
            word_names.emplace(words[pointer.low], 0);
            word_names.emplace(words[pointer.high], 0);
        }
        for (auto& [name, index] : word_names) {
            index = static_cast<u32>(out.words.size());
            out.words.push_back(name);
        }
        const auto word{[&](u32 index) { return word_names.at(words[index]); }};
        for (size_t index = 0; index < nodes.size(); ++index) {
            if (!used[index]) {
                continue;
            }
            Node node{nodes[index]};
            const int count{Reach::Operands(node.op)};
            if (node.op == Op::Word) {
                node.a = word(node.a);
            }
            if (count >= 2) {
                node.a = renamed[node.a];
                node.b = renamed[node.b];
            }
            if (count == 3) {
                node.c = renamed[node.c];
            }
            renamed[index] = static_cast<u32>(out.nodes.size());
            out.nodes.push_back(node);
        }
        for (Reach::Store store : stores) {
            store.address = renamed[store.address];
            store.condition = renamed[store.condition];
            store.high = store.binding == Reach::NoBinding ? renamed[store.high] : 0;
            out.stores.push_back(store);
        }
        for (Reach::Pointer& pointer : out.pointers) {
            pointer.low = word(pointer.low);
            pointer.high = word(pointer.high);
        }
        out.bindings = wanted;
        out.workgroup_size = program.workgroup_size;
        out.alignment = alignment;
    }

    struct OpenLoop {
        u32 leaves; ///< the invocations a Break took out
    };
    struct NodeHash {
        size_t operator()(const Node& node) const noexcept {
            u64 hash{static_cast<u64>(node.op)};
            for (const u32 word : {node.a, node.b, node.c}) {
                hash = (hash ^ word) * 0x9e3779b97f4a7c15ULL;
                hash ^= hash >> 32;
            }
            return static_cast<size_t>(hash);
        }
    };

    IR::Program& program;
    const IR::AbstractSyntaxList& list;
    u32 alignment; ///< of a storage buffer's start on the host
    std::vector<Node> nodes;
    std::unordered_map<Node, u32, NodeHash> known;
    std::vector<Reach::Word> words;
    std::map<std::pair<u32, u32>, u32> word_indices;
    std::vector<Reach::Store> stores;
    std::vector<u32> wanted;
    std::unordered_map<const IR::Inst*, Parts> values;
    std::unordered_map<const IR::Block*, size_t> place;
    std::vector<size_t> partner;                ///< If <-> EndIf, Loop <-> Repeat
    std::unordered_map<size_t, u32> conditions; ///< of each If
    std::vector<OpenLoop> loops;
    std::unordered_map<u32, std::unordered_map<u32, Split>> without;
    size_t returns{};
    size_t steps{};
};
} // Anonymous namespace

void BuildImageReachPass(IR::Program& program) {
    program.info.paper_images = Builder{program, 1}.Images();
}

void BuildWriteReachPass(IR::Program& program, u32 alignment) {
    if (program.stage == Stage::Compute) {
        program.info.write_reach = Builder{program, alignment}.Build();
    }
}

} // namespace Shader::Optimization
