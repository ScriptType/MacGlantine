// SPDX-FileCopyrightText: Copyright 2026 MacGlantine Project
// SPDX-License-Identifier: GPL-3.0-or-later

// Structured acyclic control flow as emitted to SPIR-V. At a join only stores
// common to both live arms count. Each return contributes its own mask.
static bool Fragment(const Program& program) {
    using Node = Shader::IR::AbstractSyntaxNode;
    if (program.info.uses_demote_to_helper_invocation || program.info.stores_sample_mask) return false;
    u32 need = 0;
    for (u32 slot = 0; slot < 8; ++slot) need |= u32{program.info.frag_color_components[slot]} << (4 * slot);
    if (!need) return false;
    std::array<u32, 32> before{};
    u32 depth = 0, stores = 0;
    bool live = true, returned = false;
    for (const auto& node : program.syntax_list) {
        switch (node.type) {
        case Node::Type::Block:
            if (!live) return false;
            for (const auto& inst : node.data.block->Instructions()) {
                if (inst.GetOpcode() == Op::DemoteToHelperInvocation) return false;
                if (inst.GetOpcode() != Op::SetFragColor) continue;
                const u32 slot = inst.Arg(0).U32(), channel = inst.Arg(1).U32();
                if (slot >= 8 || channel >= 4) return false;
                stores |= 1U << (4 * slot + channel);
            }
            break;
        case Node::Type::If:
            if (!live || depth == before.size()) return false;
            before[depth++] = stores;
            break;
        case Node::Type::EndIf:
            if (!depth) return false;
            --depth;
            stores = live ? stores & before[depth] : before[depth];
            live = true;
            break;
        case Node::Type::Return:
            if (!live || (stores & need) != need) return false;
            returned = true;
            live = false;
            break;
        default: return false;
        }
    }
    return returned && !live && !depth;
}

static const Shader::IR::Inst* Match(Value v, Op op) {
    const auto* i = v.TryInstRecursive();
    return i && i->GetOpcode() == op ? i : nullptr;
}

// ConvertS32(phi(-select(x>=0,0,1)+1, -select(x>=0,0,1))). The +1
// predecessor must be the x>0 arm. This is sign(x), not vertex number.
static bool SignedAxis(const Program& program, Value v, u32& component) {
    using Node = Shader::IR::AbstractSyntaxNode;
    const auto* convert = Match(v, Op::ConvertF32S32);
    const auto* phi = convert ? Match(convert->Arg(0), Op::Phi) : nullptr;
    if (!phi || phi->NumArgs() != 2) return false;
    const u32 i = Match(phi->Arg(0), Op::IAdd32) ? 0 : 1;
    const auto* add = Match(phi->Arg(i), Op::IAdd32);
    if (!add || !add->Arg(1).IsImmediate() || add->Arg(1).U32() != 1) return false;
    const auto* a = Match(add->Arg(0), Op::INeg32);
    const auto* b = Match(phi->Arg(1-i), Op::INeg32);
    const auto* sel = a ? Match(a->Arg(0), Op::SelectU32) : nullptr;
    if (!sel || !b || sel != b->Arg(0).TryInstRecursive() || !sel->Arg(1).IsImmediate() ||
        sel->Arg(1).U32() != 0 || !sel->Arg(2).IsImmediate() || sel->Arg(2).U32() != 1) return false;
    const auto* ge = Match(sel->Arg(0), Op::FPUnordGreaterThanEqual32);
    if (!ge || !ge->Arg(1).IsImmediate() || ge->Arg(1).F32() != 0) return false;
    const auto* input = Match(ge->Arg(0), Op::GetAttribute);
    if (!input) return false;
    component = static_cast<u32>(input->Arg(0).Attribute()) - static_cast<u32>(Attr::Generic0X);
    if (component >= 128) return false;
    const auto& nodes = program.syntax_list;
    for (size_t j = 1; j+3 < nodes.size(); ++j) {
        if (nodes[j].type != Node::Type::If || nodes[j-1].type != Node::Type::Block ||
            nodes[j+1].type != Node::Type::Block || nodes[j+2].type != Node::Type::EndIf ||
            nodes[j+3].type != Node::Type::Block) continue;
        const auto& branch = nodes[j].data.if_node;
        if (nodes[j-1].data.block != phi->PhiBlock(i) || branch.body != phi->PhiBlock(1-i) ||
            nodes[j+1].data.block != branch.body || nodes[j+3].data.block != branch.merge) continue;
        const auto* ref = Match(branch.cond, Op::ConditionRef);
        const auto* neg = ref ? Match(ref->Arg(0), Op::LogicalNot) : nullptr;
        const auto* gt = neg ? Match(neg->Arg(0), Op::FPOrdGreaterThan32) : nullptr;
        return gt && gt->Arg(0).TryInstRecursive() == input && gt->Arg(1).IsImmediate() && gt->Arg(1).F32() == 0;
    }
    return false;
}

// Saturation bounds Z only if its input is not NaN. Retain the exact source
// words of saturate(2*(a-b)*recip(c*d)-1), checked at the draw below.
using DepthWords = std::array<std::array<u32, 2>, 4>;
static bool SignedDepth(Value z, DepthWords& words) {
    const auto* sat = Match(z, Op::FPSaturate32);
    const auto* fma = sat ? Match(sat->Arg(0), Op::FPFma32) : nullptr;
    if (!fma || !fma->Arg(1).IsImmediate() || fma->Arg(1).F32() != 2 ||
        !fma->Arg(2).IsImmediate() || fma->Arg(2).F32() != -1) return false;
    const auto* mul = Match(fma->Arg(0), Op::FPMul32);
    const auto* add = mul ? Match(mul->Arg(0), Op::FPAdd32) : nullptr;
    const auto* cast = add ? Match(add->Arg(1), Op::BitCastF32U32) : nullptr;
    const auto* flip = cast ? Match(cast->Arg(0), Op::BitwiseXor32) : nullptr;
    const auto* recip = mul ? Match(mul->Arg(1), Op::FPRecip32) : nullptr;
    const auto* denom = recip ? Match(recip->Arg(0), Op::FPMul32) : nullptr;
    if (!flip || !flip->Arg(1).IsImmediate() || flip->Arg(1).U32() != 0x80000000 || !denom) return false;
    const std::array terms{add->Arg(0), flip->Arg(0), denom->Arg(0), denom->Arg(1)};
    for (u32 i = 0; i < 4; ++i) {
        const auto* load = Match(terms[i], i == 1 ? Op::GetCbufU32 : Op::GetCbufF32);
        if (!load || !load->Arg(0).IsImmediate() || !load->Arg(1).IsImmediate()) return false;
        words[i] = {load->Arg(0).U32(), load->Arg(1).U32()};
    }
    return true;
}

static bool SignedPosition(const Program& program, std::array<u32, 2>& components, DepthWords& depth) {
    using Node = Shader::IR::AbstractSyntaxNode;
    if (program.info.stores_indexed_attributes || program.info.used_clip_distances || program.syntax_list.empty()) return false;
    u32 nesting = 0, written = 0;
    for (const auto& node : program.syntax_list) {
        if (node.type == Node::Type::If) { ++nesting; continue; }
        if (node.type == Node::Type::EndIf && nesting) { --nesting; continue; }
        if (node.type == Node::Type::Return) return !nesting && written == 7 && &node == &program.syntax_list.back();
        if (node.type != Node::Type::Block) return false;
        for (const auto& inst : node.data.block->Instructions()) {
            if (inst.GetOpcode() != Op::SetAttribute) continue;
            const Attr attr = inst.Arg(0).Attribute();
            if (attr == Attr::Layer || attr == Attr::ViewportIndex || attr == Attr::ViewportMask ||
                (attr >= Attr::ClipDistance0 && attr <= Attr::ClipDistance7)) return false;
            const u32 axis = static_cast<u32>(attr) - static_cast<u32>(Attr::PositionX);
            if (axis >= 4) continue;
            if (nesting || axis == 3 || (written & (1U << axis))) return false;
            if (axis < 2 ? !SignedAxis(program, inst.Arg(1), components[axis]) : !SignedDepth(inst.Arg(1), depth)) return false;
            written |= 1U << axis;
        }
    }
    return false;
}
