// SPDX-FileCopyrightText: Copyright 2026 MacGlantine Project
// SPDX-License-Identifier: GPL-3.0-or-later

// Sufficient tests, never a shader hash allowlist. Eval handles vertex IDs;
// Position describes the input words a draw needs. No divergent exits or phi.
namespace Vulkan::PaperCover {
using Op = Shader::IR::Opcode;
using Attr = Shader::IR::Attribute;
using Value = Shader::IR::Value;
using Program = Shader::IR::Program;

#include "video_core/renderer_vulkan/nx2_paper_branch.inc"

static std::optional<u32> Eval(Value value, u32 id, int& left) {
    if (--left < 0) return {};
    if (value.IsImmediate()) {
        if (value.Type() == Shader::IR::Type::U32) return value.U32();
        if (value.Type() == Shader::IR::Type::F32) return std::bit_cast<u32>(value.F32());
        return {};
    }
    const auto* inst = value.TryInstRecursive();
    if (!inst) return {};
    const Op op = inst->GetOpcode();
    if (op == Op::GetAttributeU32) {
        const Attr a = inst->Arg(0).Attribute();
        if (a == Attr::VertexId) return id;
        if (a == Attr::InstanceId) return 0;
        return {};
    }
    switch (op) {
    case Op::BitCastU32F32: case Op::BitCastF32U32: case Op::ConvertF32U32: case Op::ConvertF32S32:
    case Op::BitwiseAnd32: case Op::BitwiseOr32: case Op::BitwiseXor32:
    case Op::ShiftLeftLogical32: case Op::ShiftRightLogical32: case Op::IAdd32: case Op::ISub32:
    case Op::IMul32: case Op::FPFma32: case Op::FPAdd32: case Op::FPMul32: break;
    default: return {};
    }
    const auto a = Eval(inst->Arg(0), id, left);
    if (!a || op == Op::BitCastU32F32 || op == Op::BitCastF32U32) return a;
    if (op == Op::ConvertF32U32) return std::bit_cast<u32>(static_cast<float>(*a));
    if (op == Op::ConvertF32S32) return std::bit_cast<u32>(static_cast<float>(static_cast<s32>(*a)));
    const auto b = Eval(inst->Arg(1), id, left);
    if (!b) return {};
    switch (op) {
    case Op::BitwiseAnd32: return *a & *b;
    case Op::BitwiseOr32: return *a | *b;
    case Op::BitwiseXor32: return *a ^ *b;
    case Op::ShiftLeftLogical32: if (*b < 32) return *a << *b; return {};
    case Op::ShiftRightLogical32: if (*b < 32) return *a >> *b; return {};
    case Op::IAdd32: return *a + *b;
    case Op::ISub32: return *a - *b;
    case Op::IMul32: return *a * *b;
    default: break;
    }
    // Small exact integers only: avoid precision, contraction and denormal assumptions.
    const auto exact = [](float x) { return x >= -32 && x <= 32 && x == static_cast<int>(x); };
    const float x = std::bit_cast<float>(*a), y = std::bit_cast<float>(*b);
    if (!exact(x) || !exact(y)) return {};
    if (op == Op::FPAdd32) return std::bit_cast<u32>(x + y);
    if (op == Op::FPMul32) return std::bit_cast<u32>(x * y);
    const auto c = Eval(inst->Arg(2), id, left);
    if (!c || !exact(std::bit_cast<float>(*c))) return {};
    return std::bit_cast<u32>(x * y + std::bit_cast<float>(*c));
}

static bool Straight(const Program& program) {
    using Node = Shader::IR::AbstractSyntaxNode;
    if (program.syntax_list.empty()) return program.post_order_blocks.size() == 1;
    for (const auto& node : program.syntax_list) {
        if (node.type == Node::Type::Block) continue;
        if (node.type != Node::Type::Return || &node != &program.syntax_list.back()) return false;
    }
    return !program.post_order_blocks.empty();
}

// A small, typed description of a position, not an instruction pointer into the IR pool.
// A direct attribute or constant word, optionally multiplied by a power of two.
// The SPIR-V vertex prologue initializes missing Z and W to zero and one.
static bool Position(Program& program) {
    using C = Shader::Info::PaperCoordinate;
    if (program.info.stores_indexed_attributes || program.info.used_clip_distances) return false;
    // A branch deciding only varyings cannot undo an unconditional position.
    // Require every position store in the entry block, and still inspect the
    // entire program for later stores, clip distances or viewport selection.
    const Shader::IR::Block* entry = nullptr;
    if (!Straight(program)) {
        using Node = Shader::IR::AbstractSyntaxNode;
        if (program.syntax_list.empty() || program.syntax_list.front().type != Node::Type::Block) return false;
        entry = program.syntax_list.front().data.block;
        for (const auto& node : program.syntax_list) {
            if (node.type != Node::Type::Block && node.type != Node::Type::If &&
                node.type != Node::Type::EndIf && node.type != Node::Type::Return) return false;
        }
    }
    auto& out = program.info.paper_position;
    out = {};
    out[3].add = 1;
    u32 mask = 0;
    for (const auto* block : program.post_order_blocks) for (const auto& inst : block->Instructions()) {
        if (inst.GetOpcode() != Op::SetAttribute) continue;
        const Attr attr = inst.Arg(0).Attribute();
        if (attr == Attr::Layer || attr == Attr::ViewportIndex || attr == Attr::ViewportMask ||
            (attr >= Attr::ClipDistance0 && attr <= Attr::ClipDistance7)) return false;
        const u32 axis = static_cast<u32>(attr) - static_cast<u32>(Attr::PositionX);
        if (axis >= 4) continue;
        if ((entry && block != entry) || ((mask >> axis) & 1)) return false;
        mask |= 1U << axis;
        auto& term = out[axis];
        term = {};
        auto v = inst.Arg(1);
        if (v.IsImmediate()) {
            term.add = v.F32();
            continue;
        }
        auto* src = v.TryInstRecursive();
        if (src && src->GetOpcode() == Op::FPMul32) {
            const u32 which = src->Arg(0).IsImmediate() ? 0 : 1;
            if (!src->Arg(which).IsImmediate()) return false;
            term.factor = src->Arg(which).F32();
            if (term.factor != 2 && term.factor != -2 && term.factor != -1) return false;
            src = src->Arg(1 - which).TryInstRecursive();
        }
        if (!src) return false;
        if (src->GetOpcode() == Op::GetAttribute) {
            const u32 component = static_cast<u32>(src->Arg(0).Attribute()) - static_cast<u32>(Attr::Generic0X);
            if (component >= 128) return false;
            term.source = C::Attribute;
            term.index = component / 4;
            term.offset = component % 4;
        } else if (src->GetOpcode() == Op::GetCbufF32 && src->Arg(0).IsImmediate() && src->Arg(1).IsImmediate()) {
            term.source = C::Uniform;
            term.index = src->Arg(0).U32();
            term.offset = src->Arg(1).U32();
        } else return false;
    }
    return (mask & 3) == 3;
}

static bool Signed(Program& program) {
    auto& info = program.info;
    std::array<u32, 2> xy{};
    if (!SignedPosition(program, xy, info.paper_depth_words)) return false;
    info.paper_position = {};
    for (u32 j = 0; j < 2; ++j) {
        info.paper_position[j] = {Shader::Info::PaperCoordinate::Attribute, xy[j] / 4, xy[j] % 4};
    }
    // Z is known to lie inside the clip volume once the draw verifies its
    // operands. Only XY and W enter the geometry proof; W defaults to 1.
    info.paper_position[3].add = 1;
    info.paper_signed_xy = true;
    return true;
}

// Four rows dot (attribute.xyz, 1). Check every product, coefficient and
// position store. The first cbuf word is inferred from its role, not a title.
static bool Matrix(Program& program) {
    if (!Straight(program) || program.info.stores_indexed_attributes || program.info.used_clip_distances) return false;
    using Matrix = Shader::Info::PaperMatrix;
    Matrix m{};
    u32 rows = 0;
    for (const auto* block : program.post_order_blocks) for (const auto& inst : block->Instructions()) {
        if (inst.GetOpcode() != Op::SetAttribute) continue;
        const Attr attr = inst.Arg(0).Attribute();
        if (attr == Attr::Layer || attr == Attr::ViewportIndex || attr == Attr::ViewportMask ||
            (attr >= Attr::ClipDistance0 && attr <= Attr::ClipDistance7)) return false;
        const u32 row = static_cast<u32>(attr) - static_cast<u32>(Attr::PositionX);
        if (row >= 4) continue;
        if (rows & (1U << row)) return false;
        u32 columns = 0;
        auto coefficient = [&](Value v, u32 column) {
            const auto* c = v.TryInstRecursive();
            if (!c || c->GetOpcode() != Op::GetCbufF32 || !c->Arg(0).IsImmediate() || !c->Arg(1).IsImmediate() ||
                (columns & (1U << column))) return false;
            const u32 at = c->Arg(1).U32(), relative = 16 * row + 4 * column;
            if (at < relative || at % 4) return false;
            if (!rows && !columns) {
                m.offset = at - relative;
                m.cbuf = c->Arg(0).U32();
            }
            columns |= 1U << column;
            return c->Arg(0).U32() == m.cbuf && at - relative == m.offset;
        };
        auto product = [&](Value a, Value b) {
            auto* input = a.TryInstRecursive();
            if (!input || input->GetOpcode() != Op::GetAttribute) {
                input = b.TryInstRecursive();
                b = a;
            }
            if (!input || input->GetOpcode() != Op::GetAttribute) return false;
            const u32 component = static_cast<u32>(input->Arg(0).Attribute()) - static_cast<u32>(Attr::Generic0X);
            if (component >= 128 || component % 4 == 3) return false;
            if (!rows && !(columns & 7U)) m.attribute = component / 4;
            return m.attribute == component / 4 && coefficient(b, component % 4);
        };
        int left = 8;
        const auto terms = [&](auto& self, Value v) -> bool {
            if (--left < 0) return false;
            const auto* node = v.TryInstRecursive();
            if (!node) return false;
            switch (node->GetOpcode()) {
            case Op::FPAdd32: return self(self, node->Arg(0)) && self(self, node->Arg(1));
            case Op::FPFma32: return product(node->Arg(0), node->Arg(1)) && self(self, node->Arg(2));
            case Op::FPMul32: return product(node->Arg(0), node->Arg(1));
            case Op::GetCbufF32: return coefficient(v, 3);
            default: return false;
            }
        };
        if (!terms(terms, inst.Arg(1)) || columns != 15) return false;
        rows |= 1U << row;
    }
    if (rows != 15 || m.offset > UINT32_MAX-60) return false;
    m.known = true;
    program.info.paper_matrix = m;
    return true;
}

static bool Triangle(const Program& program) {
    if (!Straight(program) || program.info.stores_indexed_attributes || program.info.used_clip_distances) return false;
    std::array<std::array<float, 4>, 3> point{};
    for (auto& vertex : point) vertex[3] = 1;
    u32 mask = 0;
    for (const auto* block : program.post_order_blocks) for (const auto& inst : block->Instructions()) {
        if (inst.GetOpcode() != Op::SetAttribute) continue;
        const Attr attr = inst.Arg(0).Attribute();
        if (attr == Attr::Layer || attr == Attr::ViewportIndex || attr == Attr::ViewportMask ||
            (attr >= Attr::ClipDistance0 && attr <= Attr::ClipDistance7)) return false;
        const u32 axis = static_cast<u32>(attr) - static_cast<u32>(Attr::PositionX);
        if (axis >= 4) continue;
        if ((mask >> axis) & 1) return false;
        mask |= 1U << axis;
        for (u32 i = 0; i < 3; ++i) {
            int left = 96;
            const auto v = Eval(inst.Arg(1), i, left);
            if (!v) return false;
            const float x = std::bit_cast<float>(*v);
            if (!(x >= -8 && x <= 8 && x == static_cast<int>(x))) return false;
            point[i][axis] = x;
        }
    }
    if ((mask & 3) != 3) return false;
    int winding = 0;
    for (u32 i = 0; i < 3; ++i) {
        const auto& a = point[i];
        const auto& b = point[(i + 1) % 3];
        if (a[3] != 1 || a[2] < 0 || a[2] > 1 || (a[0] == b[0] && a[1] == b[1])) return false;
        for (float x : {-1.f, 1.f}) for (float y : {-1.f, 1.f}) {
            const float side = (b[0]-a[0])*(y-a[1]) - (b[1]-a[1])*(x-a[0]);
            if (side == 0) continue;
            const int sign = side > 0 ? 1 : -1;
            if (winding && winding != sign) return false;
            winding = sign;
        }
    }
    return winding != 0;
}

} // namespace Vulkan::PaperCover
