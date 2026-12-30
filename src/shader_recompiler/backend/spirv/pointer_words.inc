// SPDX-FileCopyrightText: Copyright 2026 MacGlantine Project
// SPDX-License-Identifier: GPL-3.0-or-later

// Included by emit_spirv.cpp, after emission. Only the native nearest-base route,
// no paired buffers. Read the actual subscripts, including GetCbufU32x2's >> 3.
namespace {
class PointerAnalysis {
    using Op = spv::Op;
    struct Inst {
        std::span<const u32> data;
        u32 block{};
        Op Code() const { return data.empty() ? Op::OpNop : Op(data[0] & 65535); }
        u32 operator[](unsigned n) const { return n < data.size() ? data[n] : 0; }
    };
    struct Edge { u32 cond{}, yes{}, no{}, header{}, incoming{}; };
    const EmitContext& ctx;
    std::vector<Inst> defs;
    std::vector<Edge> edges;
    // Up to ten independent comparisons before any loop. A phi can otherwise
    // appear to contain an arbitrary value that no path ever takes. Extra choices
    // are both true and false, never assumed to agree between iterations.
    using Cases = std::bitset<1024>;
    struct Truth { Cases yes{~Cases{}}, no{~Cases{}}; };
    std::unordered_map<u32, Truth> truth;
    std::vector<u32> calls;
    u32 rank{}, limit{}, guard{}, steps{};
    PointerWords proof;

    Truth Test(u32 id) const {
        const auto it = truth.find(id);
        return it == truth.end() ? Truth{} : it->second;
    }
    // A structured selection with its false edge going straight to the merge.
    u32 Choice(const Inst& x, u32& yes, u32& no) const {
        if (x.Code() != Op::OpPhi || x.data.size() != 7) return 0;
        const u32 h = edges[x.block].header;
        if (!h || edges[h].no != x.block || edges[h].yes == x.block) return 0;
        if (x[4] == h) yes = x[5], no = x[3];
        else if (x[6] == h) yes = x[3], no = x[5];
        else return 0;
        return edges[h].cond;
    }
    void Boolean(const Inst& x, unsigned& inputs) {
        const u32 id = x[2];
        switch (x.Code()) {
        case Op::OpConstantTrue: truth[id].no.reset(); break;
        case Op::OpConstantFalse: truth[id].yes.reset(); break;
        case Op::OpUGreaterThanEqual:
            if (inputs < 10) {
                auto& t = truth[id];
                for (u32 j = 0; j < t.yes.size(); ++j) t.yes[j] = (j >> inputs) & 1;
                t.no = ~t.yes;
                ++inputs;
            }
            break;
        case Op::OpLogicalNot: truth[id] = {Test(x[3]).no, Test(x[3]).yes}; break;
        case Op::OpLogicalOr: truth[id] = {Test(x[3]).yes | Test(x[4]).yes, Test(x[3]).no & Test(x[4]).no}; break;
        case Op::OpLogicalAnd: truth[id] = {Test(x[3]).yes & Test(x[4]).yes, Test(x[3]).no | Test(x[4]).no}; break;
        case Op::OpPhi: {
            u32 a, b;
            if (const u32 c = Choice(x, a, b)) {
                const Truth t = Test(c), u = Test(a), v = Test(b);
                truth[id] = {(t.yes & u.yes) | (t.no & v.yes), (t.yes & u.no) | (t.no & v.no)};
            }
            break;
        }
        default: break;
        }
    }
    bool Index(std::span<const u32> code, u32 main) {
        if (code.size() < 5 || code[3] > 65536) return false;
        defs.resize(code[3]);
        edges.resize(code[3]);
        u32 block = 0, merge = 0, loop = 0;
        bool body = false, before_loop = true;
        unsigned inputs = 0;
        for (size_t pos = 5; pos < code.size();) {
            const u32 n = code[pos] >> 16;
            if (!n || n > code.size() - pos) return false;
            const Inst x{code.subspan(pos, n), block};
            pos += n;
            const Op op = x.Code();
            if (op == Op::OpFunction) body = x[2] == main;
            if (op == Op::OpFunctionEnd) body = false;
            if (!body && op != Op::OpConstant && op != Op::OpConstantTrue && op != Op::OpConstantFalse) continue;
            switch (op) {
            case Op::OpLabel: block = x[1]; if (block == loop) loop = 0; continue;
            case Op::OpLoopMerge: if (!loop) loop = x[1]; before_loop = false; continue;
            case Op::OpSelectionMerge: merge = x[1]; continue;
            case Op::OpSwitch: return false;
            case Op::OpBranch: ++edges[x[1]].incoming; continue;
            case Op::OpBranchConditional:
                edges[block].cond = x[1];
                edges[block].yes = x[2];
                edges[block].no = x[3];
                ++edges[x[2]].incoming;
                ++edges[x[3]].incoming;
                if (merge && !loop) edges[merge].header = block;
                merge = 0;
                continue;
            case Op::OpFunctionCall:
                if (x[3] == ctx.write_global_func_u32.value ||
                    std::ranges::any_of(ctx.global_atomic_funcs, [&](auto id) { return x[3] == id.value; })) {
                    if (loop || calls.size() >= 64) return false;
                    calls.push_back(x[2]);
                }
                break;
            case Op::OpConstant: case Op::OpConstantFalse: case Op::OpConstantTrue:
            case Op::OpPhi: case Op::OpLogicalOr: case Op::OpLogicalAnd: case Op::OpLogicalNot:
            case Op::OpIAdd: case Op::OpIAddCarry: case Op::OpIMul: case Op::OpSelect:
            case Op::OpShiftLeftLogical: case Op::OpShiftRightLogical: case Op::OpBitFieldUExtract:
            case Op::OpBitcast: case Op::OpCompositeConstruct: case Op::OpCompositeExtract:
            case Op::OpAccessChain: case Op::OpLoad: case Op::OpULessThan:
            case Op::OpUGreaterThanEqual: case Op::OpINotEqual: break;
            default: continue;
            }
            defs[x[2]] = x;
            if (before_loop && x[1] == ctx.U1.value) Boolean(x, inputs);
        }
        return true;
    }
    bool Constant(u32 x, u32& value) const {
        const auto& d = defs[x];
        if (d.Code() != Op::OpConstant || d[1] != ctx.U32[1].value) return false;
        value = d[3];
        return true;
    }
    // An address guarded by !(r >= n): the same test often guards every
    // instruction that computed it. Follow the taken arms, not any other phi.
    u32 Resolve(u32 x) const {
        for (int i = 0; i < 64 && guard; ++i) {
            u32 a, b;
            const u32 c = Choice(defs[x], a, b);
            if (!c) break;
            if (c == guard) x = b;
            else if (defs[c].Code() == Op::OpLogicalNot && defs[c][3] == guard) x = a;
            else break;
        }
        return x;
    }
    // Only *constant* affine changes of a finite choice of indices. Follow a
    // loop of copies back to every initial value, never unroll it a fixed count.
    bool Indices(u32 root, std::vector<u32>& values, unsigned depth = 0) {
        if (depth > 20) return false;
        std::vector<std::pair<u32, Cases>> todo{{root, ~Cases{}}};
        std::unordered_map<u32, Cases> seen;
        while (!todo.empty()) {
            if (++steps > 20000) return false;
            auto [id, paths] = todo.back();
            todo.pop_back();
            id = Resolve(id);
            paths &= ~seen[id];
            if (paths.none()) continue;
            seen[id] |= paths;
            const Inst& x = defs[id];
            u32 a, b, k;
            if (const u32 c = Choice(x, a, b)) {
                const auto t = Test(c);
                todo.emplace_back(a, paths & t.yes);
                todo.emplace_back(b, paths & t.no);
            } else if (x.Code() == Op::OpPhi) {
                for (size_t i = 3; i < x.data.size(); i += 2) todo.emplace_back(x[i], paths);
            } else if (Constant(id, k)) {
                if (values.size() >= 128) return false;
                values.push_back(k);
            } else {
                if (x.Code() != Op::OpIAdd && x.Code() != Op::OpShiftLeftLogical && x.Code() != Op::OpShiftRightLogical) return false;
                if (!Constant(Resolve(x[4]), k) || (x.Code() != Op::OpIAdd && k >= 32)) return false;
                const size_t start = values.size();
                if (!Indices(x[3], values, depth + 1)) return false;
                for (size_t i = start; i < values.size(); ++i) {
                    u32& v = values[i];
                    v = x.Code() == Op::OpIAdd ? v + k : x.Code() == Op::OpShiftLeftLogical ? v << k : v >> k;
                }
            }
        }
        return !seen.empty();
    }
    // Unsigned range plus at most one uniform half. A low half has Limit
    // bytes of headroom (checked at bind). A high half must remain unchanged.
    // `carry`: the load whose headroom says that no carry comes; the address must
    // be that pointer's.
    struct Value {
        u32 load{}, max{};
        bool high{};
        u32 carry{};
        bool Zero() const { return !load && !max; }
    };
    std::optional<Value> Eval(u32 id, unsigned depth = 0) {
        if (depth > 64 || ++steps > 20000) return {};
        id = Resolve(id);
        if (rank && id == rank) return Value{0, limit - 1};
        const Inst& x = defs[id];
        u32 k;
        if (Constant(id, k)) return Value{0, k};
        if (x.Code() == Op::OpCompositeExtract && x[4] <= 1) {
            const u32 source = Resolve(x[3]);
            const Inst& pair = defs[source];
            if (pair.Code() == Op::OpLoad && pair[1] == ctx.U32[2].value) return Value{source, 0, x[4] == 1};
            if (pair.Code() != Op::OpIAddCarry) return {};
            const auto v = Add(pair, depth);
            if (!v || v->high) return {};
            return x[4] ? Value{.carry = v->load} : *v;
        }
        if (x.Code() == Op::OpIAdd && x[1] == ctx.U32[1].value) return Add(x, depth);
        if (x.Code() == Op::OpSelect) {
            u32 carry = 0;
            const auto& test = defs[Resolve(x[3])];
            if (test.Code() == Op::OpULessThan) {
                const auto& sum = defs[Resolve(test[3])];
                if (sum.Code() != Op::OpIAdd || Resolve(sum[3]) != Resolve(test[4])) return {};
                const auto v = Add(sum, depth + 1);
                if (!v || v->high) return {};
                carry = v->load;
            } else if (test.Code() == Op::OpINotEqual) {
                auto a = Eval(test[3], depth + 1), b = Eval(test[4], depth + 1);
                if (!a || !b || !a->Zero() || !b->Zero() || !Join(a->carry, b->carry)) return {};
                carry = a->carry;
            } else return {};
            auto v = Eval(x[5], depth + 1);
            if (!v || !Join(v->carry, carry)) return {};
            return v;
        }
        if (x.Code() != Op::OpBitFieldUExtract && x.Code() != Op::OpIMul &&
            x.Code() != Op::OpShiftLeftLogical && x.Code() != Op::OpShiftRightLogical) return {};
        if (!Constant(Resolve(x[4]), k)) return {};
        const auto a = Eval(x[3], depth + 1);
        if (!a || a->load || a->carry) return {};
        if (x.Code() == Op::OpBitFieldUExtract) {
            u32 width;
            if (!Constant(Resolve(x[5]), width) || !width || width > 32 || k > 32 - width) return {};
            return Value{0, (std::min)(a->max >> k, ~0U >> (32 - width))};
        }
        if (x.Code() != Op::OpIMul && k >= 32) return {};
        if (x.Code() == Op::OpShiftRightLogical) return Value{0, a->max >> k};
        const u64 max = u64{a->max} * (x.Code() == Op::OpIMul ? k : 1U << k);
        if (max > ~0U) return {};
        return Value{0, static_cast<u32>(max)};
    }
    static bool Join(u32& to, u32 from) {
        if (to && from && to != from) return false;
        to |= from;
        return true;
    }
    std::optional<Value> Add(const Inst& x, unsigned depth) {
        auto a = Eval(x[3], depth + 1), b = Eval(x[4], depth + 1);
        if (!a || !b || (a->load && b->load) || !Join(a->carry, b->carry)) return {};
        b->carry = a->carry;
        if (b->load) std::swap(a, b);
        const u32 cap = a->high ? 0U : a->load ? PointerWords::Limit : ~0U;
        if (a->max > cap || b->max > cap - a->max) return {};
        a->max += b->max;
        return a;
    }
    bool Record(u32 load, bool bounded) {
        const Inst& access = defs[defs[load][3]];
        u32 zero;
        if (access.Code() != Op::OpAccessChain || access.data.size() != 6 || !Constant(access[4], zero) || zero) return false;
        u32 bank = 0;
        while (bank < ctx.cbufs.size() && ctx.cbufs[bank].U32x2.value != access[3]) ++bank;
        if (bank >= 8 || (proof.words && bank != proof.bank)) return false;
        proof.bank = bank;
        std::vector<u32> values;
        if (!Indices(access[5], values) || values.empty()) return false;
        for (u32 word : values) {
            if (word >= 64) return false;
            proof.words |= u64{1} << word;
            if (bounded) proof.bounded |= u64{1} << word;
        }
        return true;
    }
    bool Store(const Inst& call) {
        rank = guard = 0;
        if (edges[call.block].incoming == 1) {
            for (const Edge& e : edges) {
                if (!e.cond || (e.yes != call.block && e.no != call.block)) continue;
                const u32 c = e.no == call.block ? e.cond : defs[e.cond].Code() == Op::OpLogicalNot ? defs[e.cond][3] : 0;
                const auto& cmp = defs[c];
                if (cmp.Code() == Op::OpUGreaterThanEqual && Constant(cmp[4], limit) && limit && defs[cmp[3]][1] == ctx.U32[1].value)
                    guard = c, rank = cmp[3];
                break;
            }
        }
        u32 address = call[4];
        const Inst& root = defs[address];
        const bool stride = root.Code() == Op::OpIAdd && root[1] == ctx.U64.value;
        if (stride) {
            const auto& delta = defs[root[4]];
            if (delta.Code() != Op::OpConstant || (delta[3] & 15) < 8) return false;
            address = root[3];
        }
        const Inst& cast = defs[address];
        if (cast.Code() != Op::OpBitcast || cast[1] != ctx.U64.value) return false;
        const Inst& pair = defs[cast[3]];
        if (pair.Code() != Op::OpCompositeConstruct || pair[1] != ctx.U32[2].value) return false;
        if (stride) {
            const auto& lo = defs[pair[3]];
            if (lo.Code() != Op::OpCompositeExtract || lo[4]) return false;
            const auto& add = defs[lo[3]];
            if (add.Code() != Op::OpIAddCarry) return false;
            const auto& mul = defs[add[3]];
            u32 k;
            if (mul.Code() != Op::OpIMul || !Constant(mul[4], k) || (k & 15)) return false;
            const auto base = Eval(add[4]);
            return base && base->load && !base->high && !base->max && !base->carry && Record(base->load, false);
        }
        const auto lo = Eval(pair[3]), hi = Eval(pair[4]);
        if (!lo || !hi || !lo->load || hi->load != lo->load || lo->high || lo->carry || !hi->high || hi->max || (hi->carry && hi->carry != lo->load) || lo->max > PointerWords::Limit - 4) return false;
        proof.extent = (std::max)(proof.extent, lo->max + 4);
        return Record(lo->load, true);
    }
public:
    explicit PointerAnalysis(const EmitContext& context) : ctx{context} {}
    PointerWords Build(const IR::Program& program, std::span<const u32> code, u32 main) {
        const auto& info = program.info;
        const auto& descs = info.storage_buffers_descriptors;
        if (!info.native_global_bounds || !info.uses_global_memory || !ctx.profile.support_descriptor_aliasing ||
            !ctx.profile.support_int64 || descs.size() > 64) return {};
        // Every possible winning base, including a live table load, must be
        // 16-aligned. Larger alignments add padding to the nearest distance.
        const u64 alignment = ctx.profile.min_ssbo_alignment;
        if (alignment < 16 || alignment > 256 || !std::has_single_bit(alignment)) return {};
        proof.alignment = static_cast<u32>(alignment);
        for (u32 i = 0; i < descs.size(); ++i) {
            const auto& d = descs[i];
            if (d.paired_range || d.count != 1) return {};
            proof.routed |= u64{1} << i;
            if (d.indirect_offset == ~0U && std::ranges::any_of(descs, [&](const auto& x) {
                return x.indirect_offset == 0 && x.cbuf_index == d.cbuf_index && x.cbuf_offset == d.cbuf_offset;
            })) proof.holders |= u64{1} << i;
        }
        if (!proof.holders) return {};
        u32 expected = 0;
        using O = IR::Opcode;
        for (const auto* block : program.blocks) for (const auto& inst : block->Instructions()) {
            const auto op = inst.GetOpcode();
            if ((op >= O::WriteStorageU8 && op <= O::WriteStorage128) || (op >= O::StorageAtomicIAdd32 && op <= O::StorageAtomicMaxF32x2)) {
                const auto b = inst.Arg(0).Resolve();
                if (!b.IsImmediate() || b.U32() >= descs.size()) return {};
                proof.routed &= ~(u64{1} << b.U32());
            } else if ((op >= O::WriteGlobalU8 && op <= O::WriteGlobal128) || (op >= O::GlobalAtomicIAdd32 && op <= O::GlobalAtomicMaxF32x2)) {
                if (op != O::WriteGlobal32 && !(op >= O::GlobalAtomicIAdd32 && op <= O::GlobalAtomicExchange32)) return {};
                ++expected;
            }
        }
        if (!expected || !Index(code, main) || calls.size() != expected) return {};
        for (u32 id : calls) if (!Store(defs[id])) return {};
        if (info.storage_bases_first == ~0U) {
            // Every bounded base must itself enter the nearest-base competition.
            for (u64 n = proof.bounded; n; n &= n - 1) {
                if (std::ranges::none_of(descs, [&](const auto& d) {
                    return d.indirect_offset == ~0U && d.cbuf_index == proof.bank && d.cbuf_offset == u32(std::countr_zero(n) * 8);
                })) return {};
            }
        }
        return proof;
    }
};
} // Anonymous namespace
