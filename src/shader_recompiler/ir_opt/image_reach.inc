// SPDX-FileCopyrightText: Copyright 2026 MacGlantine Project
// SPDX-License-Identifier: GPL-3.0-or-later

// In Builder, after TexturePass resolved the image descriptors. A texel is
// one bit of the same coverage map as a buffer byte. Never a real address.
public:
    std::shared_ptr<const Reach> Images() {
        const auto& images = program.info.image_descriptors;
        if (images.empty() || images.size() > 64 || program.info.degraded ||
            program.info.uses_demote_to_helper_invocation || !IndexSyntax()) return {};
        for (u32 i = 0; i < images.size(); ++i) {
            const auto& image = images[i];
            if (image.count != 1) return {};
            if (image.is_written && !image.is_read && !image.is_byte_addressed &&
                (image.type == TextureType::Color2D || image.type == TextureType::Color3D))
                wanted.push_back(i);
        }
        if (wanted.empty()) return {};
        image_mode = true;
        for (size_t i = 0; i < list.size(); ++i) {
            if (list[i].type != Type::Loop) continue;
            for (size_t j = i+1; j < partner[i]; ++j) {
                if (list[j].type != Type::Block) continue;
                for (const auto& inst : list[j].data.block->Instructions()) {
                    if (inst.GetOpcode() != IR::Opcode::ImageWrite) continue;
                    if (slice_phi || !SliceLoop(i)) return {};
                    j = partner[i];
                    break;
                }
            }
        }
        State state{.condition = Constant(1)};
        if (!Walk(0, list.size(), state) || stores.empty() || bad_image) return {};
        if (!slice_phi && stores.size() > 1 && same_destination && EveryExitStores()) {
            stores.resize(1);
            stores.front().condition = first_bounds;
        }
        auto out = std::make_shared<Reach>();
        Finish(*out);
        out->image_loop = slice_phi != nullptr;
        return out;
    }

private:
    bool image_mode{}, bad_image{}, same_destination{true};
    std::unordered_set<size_t> store_blocks;
    u32 first_bounds{};

    // Consecutive blocks before a Return store to the same binding and coordinates.
    // Also recognize: if (p) store; if (p) return. Compare actual SSA identities,
    // not abstract nodes: two independent unknown predicates are NOT equal.
    bool EveryExitStores() const {
        if (list.empty() || list.back().type != Type::Return) return false;
        const auto predicate = [&](size_t i) -> const IR::Inst* {
            const auto* ref = list[i].data.if_node.cond.TryInstRecursive();
            return ref && ref->GetOpcode() == IR::Opcode::ConditionRef ? ref->Arg(0).TryInstRecursive() : ref;
        };
        for (size_t i = 0; i < list.size(); ++i) {
            if (list[i].type == Type::Unreachable) return false;
            if (list[i].type != Type::Return) continue;
            size_t j = i;
            while (j && list[j-1].type == Type::Block && !store_blocks.contains(j-1)) --j;
            if (j && store_blocks.contains(j-1)) continue;
            if (!j || list[j-1].type != Type::If) return false;
            const auto* cond = predicate(--j);
            while (j && list[j-1].type == Type::Block) --j;
            if (!j || list[j-1].type != Type::EndIf || !cond) return false;
            const size_t start = partner[j-1];
            if (predicate(start) != cond) return false;
            bool stored = false;
            for (size_t k = start+1; k < j-1; ++k) {
                if (list[k].type != Type::Block) return false;
                stored |= store_blocks.contains(k);
            }
            if (!stored) return false;
        }
        return true;
    }
    const IR::Inst* slice_phi{};
    u32 slice_limit{}, slice_id{};
    size_t slice_header{}, slice_break{};

    // One top-level loop. z starts at local.z, advances by local_size.z,
    // exits only at next_z >= bound, and otherwise repeats unconditionally.
    // Its synthetic group.z enumerates iterations; real group.z must be zero.
    bool SliceLoop(size_t loop) {
        using O = IR::Opcode;
        const size_t repeat = partner[loop];
        if (!loop || list[loop-1].type != Type::Block) return false;
        const auto condition = [](IR::Value v) {
            const auto* ref = v.TryInstRecursive();
            return ref && ref->GetOpcode() == O::ConditionRef ? ref->Arg(0).Resolve() : v.Resolve();
        };
        const auto again = condition(list[repeat].data.repeat.cond);
        if (!again.IsImmediate() || again.Type() != IR::Type::U1 || !again.U1()) return false;
        for (size_t i = loop+1; i < repeat; ++i) {
            const auto kind = list[i].type;
            if (kind == Type::If && !slice_break) { i = partner[i]; continue; }
            if (kind == Type::Block) continue;
            if (kind != Type::Break || slice_break) return false;
            slice_break = i;
        }
        if (!slice_break) return false;
        for (size_t i = loop+1; i < repeat; ++i) {
            if (list[i].type == Type::Return || list[i].type == Type::Unreachable ||
                list[i].type == Type::Loop || (list[i].type == Type::Break && i != slice_break)) return false;
        }
        const auto* test = condition(list[slice_break].data.break_node.cond).TryInstRecursive();
        if (!test || test->GetOpcode() != O::UGreaterThanEqual) return false;
        const auto* next = test->Arg(0).TryInstRecursive();
        const auto* limit = test->Arg(1).TryInstRecursive();
        if (!next || next->GetOpcode() != O::IAdd32 || !limit || limit->GetOpcode() != O::GetCbufU32) return false;
        const auto step = next->Arg(1).Resolve();
        if (!step.IsImmediate() || step.U32() != program.workgroup_size[2]) return false;
        slice_phi = next->Arg(0).TryInstRecursive();
        if (!slice_phi || slice_phi->GetOpcode() != O::Phi || slice_phi->NumArgs() != 2) return false;
        slice_header = loop-1;
        bool back = false;
        for (size_t i = 0; i < 2; ++i) {
            const auto it = place.find(slice_phi->PhiBlock(i));
            if (it == place.end()) return false;
            if (it->second < slice_header) continue;
            if (back || it->second >= repeat || slice_phi->Arg(i).TryInstRecursive() != next) return false;
            back = true;
        }
        slice_limit = Cbuf(*limit, 0, 4);
        return back;
    }

    void ImageStore(const IR::Inst& inst, size_t index, u32 condition) {
        const auto flags = inst.Flags<IR::TextureInstInfo>();
        const u32 binding = flags.descriptor_index;
        if (!std::ranges::binary_search(wanted, binding)) return;
        const bool volume = program.info.image_descriptors[binding].type == TextureType::Color3D;
        if (flags.type != program.info.image_descriptors[binding].type || flags.image_byte_address ||
            (slice_phi && (!volume || index <= slice_header || index >= slice_break || !slice_id))) {
            bad_image = true;
            return;
        }
        const auto xyz = PartsOf(inst.Arg(1));
        u32 offset = Constant(0), bounds = Constant(1);
        for (int axis = volume ? 2 : 1; axis >= 0; --axis) {
            const u32 size = Add({Op::Word, WordIndex(Reach::NoBinding, static_cast<u32>(axis))});
            bounds = Both(bounds, Make(Op::ULt, xyz[axis], size));
            offset = Make(Op::Add, xyz[axis], Make(Op::Mul, size, offset));
        }
        if (slice_phi) condition = Both(condition, Make(Op::ULt, slice_id, slice_limit));
        if (stores.empty()) first_bounds = bounds;
        else same_destination &= stores.front().binding == binding && stores.front().address == offset && first_bounds == bounds;
        store_blocks.insert(index);
        stores.push_back({binding, offset, 0, Both(condition, bounds), 1, true});
    }
