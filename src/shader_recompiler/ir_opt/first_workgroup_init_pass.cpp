// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// Compute shaders written for NVIDIA often initialise a counter from global invocation 0 (a guard
// only workgroup (0,0,0) passes), barrier, and then let every workgroup append to it with device
// atomics. That relies on CTA 0 starting first; Apple GPUs need not run it first, and the reset
// can land after other workgroups' atomics. Running workgroup 0 alone, then the rest, is a
// schedule NVIDIA could pick too, so it never changes results (the rasterizer splits dispatches
// of shaders this pass flags; vk_compute_pipeline.cpp). The pass finds such writes: device
// writes whose path condition is false in every other workgroup, followed by atomics of other
// workgroups on the same resource. The path condition is proven WG0-only by evaluating it
// concretely over every local invocation, sampled constant buffer values and workgroup ids.
// Splitting would hang a shader whose workgroup 0 waits for others, so any loop that reads
// memory is flagged (first_wg_spin_risk).

#include <algorithm>
#include <array>
#include <cstdlib>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include <fmt/format.h>

#include "shader_recompiler/frontend/ir/basic_block.h"
#include "shader_recompiler/frontend/ir/modifiers.h"
#include "shader_recompiler/frontend/ir/program.h"
#include "shader_recompiler/frontend/ir/value.h"
#include "shader_recompiler/ir_opt/passes.h"
#include "shader_recompiler/shader_info.h"

namespace Shader::Optimization {
namespace {

enum class Op : u8 {
    Imm, Wg, Lid, Param,
    Add, Sub, Mul, Neg, Abs, Shl, Shr, Sar, And, Or, Xor, Not, BfeU, BfeS, Bfi,
    SMin, SMax, UMin, UMax, SClamp, UClamp,
    Eq, Ne, Slt, Sle, Sgt, Sge, Ult, Ule, Ugt, Uge,
    LAnd, LOr, LXor, LNot, Select,
};

struct Node {
    Op op;
    std::array<u32, 4> args{}; ///< Node indices; for leaves the value, component or parameter
};

/// The backward slice of a guard as straight-line integer code over workgroup id, local
/// invocation id and constant buffer words (symbolic parameters).
class Tape {
public:
    static constexpr size_t MAX_NODES = 512;
    static constexpr u32 MAX_DEPTH = 96;

    /// Node of `value`, or nullopt when its slice holds anything but the modelled operations.
    std::optional<u32> Build(const IR::Value& value, u32 depth = 0) {
        const IR::Value resolved{value.Resolve()};
        if (resolved.IsImmediate()) {
            switch (resolved.Type()) {
            case IR::Type::U1:
                return Add(Op::Imm, {resolved.U1() ? 1U : 0U});
            case IR::Type::U32:
                return Add(Op::Imm, {resolved.U32()});
            default:
                return Opaque("immediate type");
            }
        }
        IR::Inst* const inst{resolved.InstRecursive()};
        if (const auto it{memo.find(inst)}; it != memo.end()) {
            return it->second;
        }
        if (depth > MAX_DEPTH || nodes.size() >= MAX_NODES) {
            return Opaque("slice too large");
        }
        const std::optional<u32> node{BuildInst(*inst, depth + 1)};
        if (node) {
            memo.emplace(inst, *node);
        }
        return node;
    }

    u32 Add(Op op, std::array<u32, 4> args = {}) {
        nodes.push_back({op, args});
        return static_cast<u32>(nodes.size() - 1);
    }

    bool Eval(u32 root, const std::array<u32, 3>& wg, const std::array<u32, 3>& lid,
              const std::vector<u32>& param_values) {
        values.resize(nodes.size());
        for (size_t i = 0; i < nodes.size(); ++i) {
            const Op op{nodes[i].op};
            const std::array<u32, 4>& a{nodes[i].args};
            const auto v = [&](size_t n) { return values[a[n]]; };
            const auto s = [&](size_t n) { return static_cast<s32>(values[a[n]]); };
            u32 r{};
            switch (op) {
            case Op::Imm: r = a[0]; break;
            case Op::Wg: r = wg[a[0]]; break;
            case Op::Lid: r = lid[a[0]]; break;
            case Op::Param: r = param_values[a[0]]; break;
            case Op::Add: r = v(0) + v(1); break;
            case Op::Sub: r = v(0) - v(1); break;
            case Op::Mul: r = v(0) * v(1); break;
            case Op::Neg: r = 0U - v(0); break;
            case Op::Abs: r = s(0) < 0 ? 0U - v(0) : v(0); break;
            // SPIR-V leaves shifts by 32 or more undefined; NIR (spirv_to_nir) masks the count.
            case Op::Shl: r = v(0) << (v(1) & 31); break;
            case Op::Shr: r = v(0) >> (v(1) & 31); break;
            case Op::Sar: r = static_cast<u32>(s(0) >> (v(1) & 31)); break;
            case Op::And: r = v(0) & v(1); break;
            case Op::Or: r = v(0) | v(1); break;
            case Op::Xor: r = v(0) ^ v(1); break;
            case Op::Not: r = ~v(0); break;
            case Op::BfeU:
            case Op::BfeS: {
                const u32 offset{v(1)};
                const u32 count{offset >= 32 ? 0U : (std::min)(v(2), 32U - offset)};
                if (count == 0) {
                    r = 0;
                    break;
                }
                r = (v(0) >> offset) & (count == 32 ? ~0U : (1U << count) - 1);
                if (op == Op::BfeS && count < 32 && ((r >> (count - 1)) & 1) != 0) {
                    r |= ~0U << count;
                }
                break;
            }
            case Op::Bfi: {
                const u32 offset{v(2)};
                const u32 count{offset >= 32 ? 0U : (std::min)(v(3), 32U - offset)};
                if (count == 0) {
                    r = v(0);
                    break;
                }
                const u32 mask{count == 32 ? ~0U : ((1U << count) - 1) << offset};
                r = (v(0) & ~mask) | ((v(1) << offset) & mask);
                break;
            }
            case Op::SMin: r = static_cast<u32>((std::min)(s(0), s(1))); break;
            case Op::SMax: r = static_cast<u32>((std::max)(s(0), s(1))); break;
            case Op::UMin: r = (std::min)(v(0), v(1)); break;
            case Op::UMax: r = (std::max)(v(0), v(1)); break;
            case Op::SClamp: r = static_cast<u32>((std::min)((std::max)(s(0), s(1)), s(2))); break;
            case Op::UClamp: r = (std::min)((std::max)(v(0), v(1)), v(2)); break;
            case Op::Eq: r = v(0) == v(1); break;
            case Op::Ne: r = v(0) != v(1); break;
            case Op::Slt: r = s(0) < s(1); break;
            case Op::Sle: r = s(0) <= s(1); break;
            case Op::Sgt: r = s(0) > s(1); break;
            case Op::Sge: r = s(0) >= s(1); break;
            case Op::Ult: r = v(0) < v(1); break;
            case Op::Ule: r = v(0) <= v(1); break;
            case Op::Ugt: r = v(0) > v(1); break;
            case Op::Uge: r = v(0) >= v(1); break;
            case Op::LAnd: r = v(0) & v(1); break;
            case Op::LOr: r = v(0) | v(1); break;
            case Op::LXor: r = v(0) ^ v(1); break;
            case Op::LNot: r = v(0) ^ 1U; break;
            case Op::Select: r = v(0) != 0 ? v(1) : v(2); break;
            }
            values[i] = r;
        }
        return values[root] != 0;
    }

    std::array<bool, 3> uses_wg{};
    std::array<bool, 3> uses_lid{};
    std::vector<u32> params; ///< (cbuf index << 16) | byte offset of each parameter
    std::string_view opaque; ///< What made the last failed Build opaque

private:
    std::nullopt_t Opaque(std::string_view what) {
        opaque = what;
        return std::nullopt;
    }

    u32 Param(u32 index, u32 offset) {
        const u32 key{(index << 16) | (offset & 0xffff)};
        const auto it{std::ranges::find(params, key)};
        const u32 slot{static_cast<u32>(it - params.begin())};
        if (it == params.end()) {
            params.push_back(key);
        }
        return Add(Op::Param, {slot});
    }

    std::optional<u32> BuildInst(IR::Inst& inst, u32 depth) {
        const auto args = [&](Op op, size_t count) -> std::optional<u32> {
            std::array<u32, 4> nodes_args{};
            for (size_t i = 0; i < count; ++i) {
                const std::optional<u32> arg{Build(inst.Arg(i), depth)};
                if (!arg) {
                    return std::nullopt;
                }
                nodes_args[i] = *arg;
            }
            return Add(op, nodes_args);
        };
        switch (inst.GetOpcode()) {
        case IR::Opcode::ConditionRef:
            return Build(inst.Arg(0), depth);
        case IR::Opcode::CompositeExtractU32x3: {
            const IR::Value vector{inst.Arg(0).Resolve()};
            const IR::Value index{inst.Arg(1).Resolve()};
            if (vector.IsImmediate() || !index.IsImmediate() || index.U32() > 2) {
                return Opaque("CompositeExtractU32x3");
            }
            const u32 component{index.U32()};
            switch (vector.InstRecursive()->GetOpcode()) {
            case IR::Opcode::WorkgroupId:
                uses_wg[component] = true;
                return Add(Op::Wg, {component});
            case IR::Opcode::LocalInvocationId:
                uses_lid[component] = true;
                return Add(Op::Lid, {component});
            default:
                return Opaque("CompositeExtractU32x3");
            }
        }
        case IR::Opcode::CompositeExtractU32x2: {
            const IR::Value vector{inst.Arg(0).Resolve()};
            const IR::Value index{inst.Arg(1).Resolve()};
            if (vector.IsImmediate() || !index.IsImmediate() ||
                vector.InstRecursive()->GetOpcode() != IR::Opcode::GetCbufU32x2) {
                return Opaque("CompositeExtractU32x2");
            }
            const IR::Inst& cbuf{*vector.InstRecursive()};
            const IR::Value cbuf_index{cbuf.Arg(0).Resolve()};
            const IR::Value cbuf_offset{cbuf.Arg(1).Resolve()};
            if (!cbuf_index.IsImmediate() || !cbuf_offset.IsImmediate()) {
                return Opaque("indirect cbuf");
            }
            return Param(cbuf_index.U32(), cbuf_offset.U32() + index.U32() * 4);
        }
        case IR::Opcode::GetCbufU32: {
            const IR::Value cbuf_index{inst.Arg(0).Resolve()};
            const IR::Value cbuf_offset{inst.Arg(1).Resolve()};
            if (!cbuf_index.IsImmediate() || !cbuf_offset.IsImmediate()) {
                return Opaque("indirect cbuf");
            }
            return Param(cbuf_index.U32(), cbuf_offset.U32());
        }
        case IR::Opcode::IAdd32: return args(Op::Add, 2);
        case IR::Opcode::ISub32: return args(Op::Sub, 2);
        case IR::Opcode::IMul32: return args(Op::Mul, 2);
        case IR::Opcode::INeg32: return args(Op::Neg, 1);
        case IR::Opcode::IAbs32: return args(Op::Abs, 1);
        case IR::Opcode::ShiftLeftLogical32: return args(Op::Shl, 2);
        case IR::Opcode::ShiftRightLogical32: return args(Op::Shr, 2);
        case IR::Opcode::ShiftRightArithmetic32: return args(Op::Sar, 2);
        case IR::Opcode::BitwiseAnd32: return args(Op::And, 2);
        case IR::Opcode::BitwiseOr32: return args(Op::Or, 2);
        case IR::Opcode::BitwiseXor32: return args(Op::Xor, 2);
        case IR::Opcode::BitwiseNot32: return args(Op::Not, 1);
        case IR::Opcode::BitFieldUExtract: return args(Op::BfeU, 3);
        case IR::Opcode::BitFieldSExtract: return args(Op::BfeS, 3);
        case IR::Opcode::BitFieldInsert: return args(Op::Bfi, 4);
        case IR::Opcode::SMin32: return args(Op::SMin, 2);
        case IR::Opcode::SMax32: return args(Op::SMax, 2);
        case IR::Opcode::UMin32: return args(Op::UMin, 2);
        case IR::Opcode::UMax32: return args(Op::UMax, 2);
        case IR::Opcode::SClamp32: return args(Op::SClamp, 3);
        case IR::Opcode::UClamp32: return args(Op::UClamp, 3);
        case IR::Opcode::IEqual: return args(Op::Eq, 2);
        case IR::Opcode::INotEqual: return args(Op::Ne, 2);
        case IR::Opcode::SLessThan: return args(Op::Slt, 2);
        case IR::Opcode::SLessThanEqual: return args(Op::Sle, 2);
        case IR::Opcode::SGreaterThan: return args(Op::Sgt, 2);
        case IR::Opcode::SGreaterThanEqual: return args(Op::Sge, 2);
        case IR::Opcode::ULessThan: return args(Op::Ult, 2);
        case IR::Opcode::ULessThanEqual: return args(Op::Ule, 2);
        case IR::Opcode::UGreaterThan: return args(Op::Ugt, 2);
        case IR::Opcode::UGreaterThanEqual: return args(Op::Uge, 2);
        case IR::Opcode::LogicalAnd: return args(Op::LAnd, 2);
        case IR::Opcode::LogicalOr: return args(Op::LOr, 2);
        case IR::Opcode::LogicalXor: return args(Op::LXor, 2);
        case IR::Opcode::LogicalNot: return args(Op::LNot, 1);
        case IR::Opcode::SelectU1:
        case IR::Opcode::SelectU32: return args(Op::Select, 3);
        default:
            return Opaque(IR::NameOf(inst.GetOpcode()));
        }
    }

    std::vector<Node> nodes;
    std::vector<u32> values;
    std::unordered_map<const IR::Inst*, u32> memo;
};

/// A path condition conjunct: `inst` (a U1 value) must equal `positive` to reach the block.
using Literal = std::pair<IR::Inst*, bool>;

struct Path {
    std::vector<Literal> literals; ///< Sorted, so equal paths compare equal
    bool dead{};                   ///< A conjunct is the immediate false
};

/// Adds `cond == positive` to `path`, looking through ConditionRef, Identity and LogicalNot.
void AddLiteral(Path& path, IR::Value cond, bool positive) {
    for (;;) {
        cond = cond.Resolve();
        if (cond.IsImmediate()) {
            if (cond.Type() != IR::Type::U1 || cond.U1() != positive) {
                path.dead = true;
            }
            return;
        }
        IR::Inst* const inst{cond.InstRecursive()};
        if (inst->GetOpcode() == IR::Opcode::ConditionRef) {
            cond = inst->Arg(0);
        } else if (inst->GetOpcode() == IR::Opcode::LogicalNot) {
            cond = inst->Arg(0);
            positive = !positive;
        } else {
            path.literals.emplace_back(inst, positive);
            return;
        }
    }
}

struct Verdict {
    bool wg0_only{};
    /// Bit m (1-7): the guard is false outside workgroup 0 in grids spanning only the axes in
    /// mask m (bit k of m is axis k). Downward closed.
    u8 masks{};
    std::string reason; ///< Why the path is not WG0-only
};

constexpr std::array<u32, 18> WORKGROUP_SAMPLES{
    1, 2, 3, 7, 8, 31, 32, 63, 64, 65, 255, 256, 1023, 1024, 4095, 65535, 65536, 1U << 20,
};

/// Tape evaluations per shader; Prove gives up past it.
constexpr u64 EVAL_BUDGET = 2'000'000;

class Prover {
public:
    explicit Prover(const std::array<u32, 3>& workgroup_size_) : workgroup_size{workgroup_size_} {
        const u32 x{workgroup_size[0]};
        const u32 xy{x * workgroup_size[1]};
        for (const u32 value : {1U, 2U, 4U, 8U, 16U, 32U, 64U, 96U, 128U, 256U, 1024U, x, xy,
                                xy * workgroup_size[2]}) {
            if (std::ranges::find(param_samples, value) == param_samples.end()) {
                param_samples.push_back(value);
            }
        }
        // Zero can make a guard degenerate (never true), so it only joins the samples that must
        // keep the guard false outside workgroup 0.
        outside_param_samples = param_samples;
        outside_param_samples.push_back(0);
    }

    const Verdict& Get(const Path& path) {
        if (path.dead) {
            static const Verdict dead{.reason = "dead code"};
            return dead;
        }
        if (const auto it{cache.find(path.literals)}; it != cache.end()) {
            return it->second;
        }
        return cache.emplace(path.literals, Prove(path)).first->second;
    }

    [[nodiscard]] bool Exhausted() const {
        return evals_left == 0;
    }

private:
    Verdict Prove(const Path& path) {
        if (path.literals.empty()) {
            return {.reason = "unguarded"};
        }
        Tape tape;
        std::optional<u32> root;
        std::string_view opaque;
        for (const auto& [inst, positive] : path.literals) {
            std::optional<u32> node{tape.Build(IR::Value{inst})};
            if (!node) {
                // Unknown conjuncts can only make the guard narrower: leave them out.
                opaque = tape.opaque;
                continue;
            }
            if (!positive) {
                node = tape.Add(Op::LNot, {*node});
            }
            root = root ? tape.Add(Op::LAnd, {*root, *node}) : *node;
        }
        if (!root) {
            return {.reason = fmt::format("opaque guard ({})", opaque)};
        }
        if (std::ranges::none_of(tape.uses_wg, [](bool used) { return used; })) {
            return {.reason = "guard ignores the workgroup id"};
        }
        bool exhausted{};
        // Whether the guard is true for some local invocation and parameter tuple in `wg`.
        const auto any_true = [&](const std::array<u32, 3>& wg,
                                  const std::vector<std::vector<u32>>& tuples) {
            const std::array<u32, 3> lid_end{
                tape.uses_lid[0] ? workgroup_size[0] : 1U,
                tape.uses_lid[1] ? workgroup_size[1] : 1U,
                tape.uses_lid[2] ? workgroup_size[2] : 1U,
            };
            std::array<u32, 3> lid{};
            for (const auto& params : tuples) {
                for (lid[2] = 0; lid[2] < lid_end[2]; ++lid[2]) {
                    for (lid[1] = 0; lid[1] < lid_end[1]; ++lid[1]) {
                        for (lid[0] = 0; lid[0] < lid_end[0]; ++lid[0]) {
                            if (evals_left == 0) {
                                exhausted = true;
                                return false;
                            }
                            --evals_left;
                            if (tape.Eval(*root, wg, lid, params)) {
                                return true;
                            }
                        }
                    }
                }
            }
            return false;
        };
        const bool reachable{any_true({0, 0, 0}, ParamTuples(param_samples, tape.params.size()))};
        if (exhausted) {
            return {.reason = "budget"};
        }
        if (!reachable) {
            return {.reason = "guard false in workgroup 0"};
        }
        // bad[s]: true in some sampled workgroup whose nonzero components are exactly the axes in
        // s, all equal to the sample (axes and diagonals). Subsets come first, and a bad subset
        // already rules out every mask containing s.
        const std::vector<std::vector<u32>> tuples{
            ParamTuples(outside_param_samples, tape.params.size())};
        std::array<bool, 8> bad{};
        for (u32 s = 1; s < 8; ++s) {
            bool skip{};
            for (u32 axis = 0; axis < 3; ++axis) {
                // An unused axis leaves the guard as true as in workgroup 0.
                skip |= ((s >> axis) & 1) != 0 && !tape.uses_wg[axis];
            }
            for (u32 t = (s - 1) & s; t != 0; t = (t - 1) & s) {
                skip |= bad[t];
            }
            bad[s] = skip || std::ranges::any_of(WORKGROUP_SAMPLES, [&](u32 id) {
                         std::array<u32, 3> wg{};
                         for (u32 axis = 0; axis < 3; ++axis) {
                             wg[axis] = ((s >> axis) & 1) != 0 ? id : 0U;
                         }
                         return any_true(wg, tuples);
                     });
            if (exhausted) {
                return {.reason = "budget"};
            }
        }
        u8 masks{};
        for (u32 m = 1; m < 8; ++m) {
            bool proven{!bad[m]};
            for (u32 t = (m - 1) & m; t != 0; t = (t - 1) & m) {
                proven &= !bad[t];
            }
            if (proven) {
                masks |= static_cast<u8>(1U << m);
            }
        }
        if (masks == 0) {
            return {.reason = "guard true outside workgroup 0"};
        }
        return {.wg0_only = true, .masks = masks};
    }

    static std::vector<std::vector<u32>> ParamTuples(const std::vector<u32>& samples,
                                                     size_t count) {
        const size_t n{samples.size()};
        std::vector<std::vector<u32>> tuples;
        if (count == 0) {
            tuples.emplace_back();
        } else if (count == 1) {
            for (const u32 value : samples) {
                tuples.push_back({value});
            }
        } else if (count == 2) {
            for (const u32 a : samples) {
                for (const u32 b : samples) {
                    tuples.push_back({a, b});
                }
            }
        } else {
            // Deterministic spread: parameter i of tuple (j, r) is sample (j + i * r) mod n.
            for (size_t j = 0; j < n; ++j) {
                for (size_t r = 0; r < n; ++r) {
                    auto& tuple{tuples.emplace_back(count)};
                    for (size_t i = 0; i < count; ++i) {
                        tuple[i] = samples[(j + i * r) % n];
                    }
                }
            }
        }
        return tuples;
    }

    std::array<u32, 3> workgroup_size;
    std::vector<u32> param_samples;
    std::vector<u32> outside_param_samples;
    std::map<std::vector<Literal>, Verdict> cache;
    u64 evals_left{EVAL_BUDGET};
};

enum class Resource : u8 { Storage, Global, Image };
enum class AccessKind : u8 { Write, Atomic, Load };

struct Access {
    IR::Inst* inst;
    u32 order;   ///< Position in program order
    size_t path; ///< Index into the path list
    Resource resource;
    AccessKind kind;
    u32 binding; ///< Storage buffer index or image key; ANY_BINDING when not immediate
};

constexpr u32 ANY_BINDING = ~0U;

u32 StorageBinding(const IR::Inst& inst) {
    const IR::Value binding{inst.Arg(0)};
    return binding.IsImmediate() ? binding.U32() : ANY_BINDING;
}

u32 ImageKey(const IR::Inst& inst) {
    const auto flags{inst.Flags<IR::TextureInstInfo>()};
    return (flags.type == TextureType::Buffer ? 0x10000U : 0U) | flags.descriptor_index;
}

void Classify(IR::Inst& inst, u32 order, size_t path, std::vector<Access>& accesses) {
    const std::string_view name{IR::NameOf(inst.GetOpcode())};
    const auto add = [&](Resource resource, AccessKind kind, u32 binding) {
        accesses.push_back({&inst, order, path, resource, kind, binding});
    };
    // An exchange initialises like a store when only workgroup 0 makes it.
    const bool exchange{name.find("AtomicExchange") != std::string_view::npos};
    if (name.starts_with("WriteStorage")) {
        add(Resource::Storage, AccessKind::Write, StorageBinding(inst));
    } else if (name.starts_with("StorageAtomic")) {
        if (exchange) {
            add(Resource::Storage, AccessKind::Write, StorageBinding(inst));
        }
        add(Resource::Storage, AccessKind::Atomic, StorageBinding(inst));
    } else if (name.starts_with("LoadStorage")) {
        add(Resource::Storage, AccessKind::Load, StorageBinding(inst));
    } else if (name.starts_with("WriteGlobal")) {
        add(Resource::Global, AccessKind::Write, 0);
    } else if (name.starts_with("GlobalAtomic")) {
        if (exchange) {
            add(Resource::Global, AccessKind::Write, 0);
        }
        add(Resource::Global, AccessKind::Atomic, 0);
    } else if (inst.GetOpcode() == IR::Opcode::ImageWrite) {
        add(Resource::Image, AccessKind::Write, ImageKey(inst));
    } else if (name.starts_with("ImageAtomic")) {
        if (exchange) {
            add(Resource::Image, AccessKind::Write, ImageKey(inst));
        }
        add(Resource::Image, AccessKind::Atomic, ImageKey(inst));
    }
}

/// Any memory read or atomic: inside a loop, its result may be what the loop waits on.
bool ReadsMemory(IR::Opcode opcode) {
    const std::string_view name{IR::NameOf(opcode)};
    return name.starts_with("LoadStorage") || name.starts_with("LoadGlobal") ||
           name.starts_with("LoadShared") || name.starts_with("LoadLocal") ||
           name.starts_with("StorageAtomic") || name.starts_with("GlobalAtomic") ||
           name.starts_with("SharedAtomic") ||
           (name.starts_with("Image") && opcode != IR::Opcode::ImageWrite);
}

/// Names of the masks in `masks` (bit m = mask m) that no other listed mask contains.
std::string MasksName(u8 masks) {
    std::string name;
    for (u32 m = 7; m != 0; --m) {
        if (((masks >> m) & 1) == 0) {
            continue;
        }
        bool maximal{true};
        for (u32 super = m + 1; super < 8; ++super) {
            maximal &= (super & m) != m || ((masks >> super) & 1) == 0;
        }
        if (!maximal) {
            continue;
        }
        if (!name.empty()) {
            name += ',';
        }
        for (u32 axis = 0; axis < 3; ++axis) {
            if ((m >> axis) & 1) {
                name += static_cast<char>('x' + axis);
            }
        }
    }
    return name;
}

} // Anonymous namespace

void FirstWorkgroupInitPass(IR::Program& program) {
    Info& info{program.info};
    struct Scope {
        IR::Value cond;               ///< If condition (If scopes)
        std::vector<Literal> literals; ///< Conjuncts added inside this scope
        bool is_if{};
        bool is_loop{};
        bool dead{}; ///< A Return, Unreachable or unconditional Break ended it
    };
    std::vector<Scope> scopes(1);
    std::vector<Path> paths;
    std::vector<Access> accesses;
    u32 loop_depth{};
    std::string_view spin_op; ///< First memory read or atomic inside a loop
    u32 order{};
    const auto add_literal = [&](IR::Value cond, bool positive) {
        Path path;
        AddLiteral(path, cond, positive);
        if (path.dead) {
            scopes.back().dead = true;
        } else {
            scopes.back().literals.insert(scopes.back().literals.end(), path.literals.begin(),
                                          path.literals.end());
        }
    };
    const auto scan_loop_block = [&](const IR::Block& block) {
        for (const IR::Inst& inst : block.Instructions()) {
            if (spin_op.empty() && ReadsMemory(inst.GetOpcode())) {
                spin_op = IR::NameOf(inst.GetOpcode());
            }
        }
    };
    for (const IR::AbstractSyntaxNode& node : program.syntax_list) {
        switch (node.type) {
        case IR::AbstractSyntaxNode::Type::Block: {
            IR::Block* const block{node.data.block};
            if (loop_depth != 0) {
                scan_loop_block(*block);
            }
            if (std::ranges::any_of(scopes, &Scope::dead)) {
                break;
            }
            Path path;
            for (const Scope& scope : scopes) {
                path.literals.insert(path.literals.end(), scope.literals.begin(),
                                     scope.literals.end());
            }
            std::ranges::sort(path.literals);
            const auto [first, last] = std::ranges::unique(path.literals);
            path.literals.erase(first, last);
            paths.push_back(std::move(path));
            for (IR::Inst& inst : block->Instructions()) {
                Classify(inst, order++, paths.size() - 1, accesses);
            }
            break;
        }
        case IR::AbstractSyntaxNode::Type::If:
            scopes.push_back({.cond = node.data.if_node.cond, .is_if = true});
            add_literal(node.data.if_node.cond, true);
            break;
        case IR::AbstractSyntaxNode::Type::EndIf:
            if (scopes.size() > 1 && scopes.back().is_if) {
                const Scope scope{std::move(scopes.back())};
                scopes.pop_back();
                // A body that never falls through: the merge runs only when the If was not taken.
                if (scope.dead) {
                    add_literal(scope.cond, false);
                }
            }
            break;
        case IR::AbstractSyntaxNode::Type::Loop:
            ++loop_depth;
            scopes.push_back({.is_loop = true});
            break;
        case IR::AbstractSyntaxNode::Type::Repeat:
            // The header block precedes the Loop node.
            scan_loop_block(*node.data.repeat.loop_header);
            if (loop_depth != 0) {
                --loop_depth;
            }
            while (scopes.size() > 1) {
                const bool was_loop{scopes.back().is_loop};
                scopes.pop_back();
                if (was_loop) {
                    break;
                }
            }
            break;
        case IR::AbstractSyntaxNode::Type::Break:
            // The rest of this scope runs only when the break was not taken.
            add_literal(node.data.break_node.cond, false);
            break;
        case IR::AbstractSyntaxNode::Type::Return:
        case IR::AbstractSyntaxNode::Type::Unreachable:
            scopes.back().dead = true;
            break;
        }
    }
    // Any loop reading memory might wait for other workgroups; pure arithmetic loops cannot.
    const bool spin_risk{!spin_op.empty()};

    Prover prover{program.workgroup_size};
    const auto same_resource = [&](const Access& site, const Access& other) {
        if (site.resource != other.resource) {
            return false;
        }
        if (site.resource != Resource::Storage) {
            return site.resource == Resource::Global || site.binding == other.binding;
        }
        if (site.binding == other.binding || other.binding == ANY_BINDING) {
            return true;
        }
        const auto& descs{info.storage_buffers_descriptors};
        return site.binding < descs.size() && other.binding < descs.size() &&
               descs[site.binding].cbuf_index == descs[other.binding].cbuf_index &&
               descs[site.binding].cbuf_offset == descs[other.binding].cbuf_offset;
    };
    u32 num_sites{};
    u32 num_wg0_sites{};
    u32 num_matched{};
    u8 masks{};
    bool mixed_masks{};
    std::string first_reject;
    std::unordered_set<const IR::Inst*> consumers;
    u32 tier2_loads{};
    for (const Access& site : accesses) {
        if (site.kind != AccessKind::Write || site.binding == ANY_BINDING) {
            continue;
        }
        ++num_sites;
        const Verdict& verdict{prover.Get(paths[site.path])};
        if (!verdict.wg0_only) {
            if (first_reject.empty()) {
                first_reject = fmt::format("{}: {}", IR::NameOf(site.inst->GetOpcode()),
                                           verdict.reason);
            }
            continue;
        }
        ++num_wg0_sites;
        bool matched{};
        for (const Access& other : accesses) {
            if (other.order <= site.order || other.kind == AccessKind::Write ||
                !same_resource(site, other) || prover.Get(paths[other.path]).wg0_only) {
                continue;
            }
            if (other.kind == AccessKind::Atomic) {
                matched = true;
                consumers.insert(other.inst);
            } else if (other.kind == AccessKind::Load) {
                ++tier2_loads;
            }
        }
        if (matched) {
            mixed_masks |= num_matched != 0 && masks != verdict.masks;
            ++num_matched;
            masks |= verdict.masks;
        }
    }
    info.first_wg_init = num_matched != 0;
    info.first_wg_axis_masks = masks;
    info.first_wg_spin_risk = spin_risk;
    const std::string spin{spin_risk ? fmt::format(" spin_risk({} in a loop)", spin_op) : ""};
    const std::string_view budget{prover.Exhausted() ? " budget_exhausted" : ""};
    if (info.first_wg_init) {
        info.first_wg_verdict =
            fmt::format("match axes={}{} sites={}/{} consumers={} tier2_loads={}{}{}",
                        MasksName(masks), mixed_masks ? " (sites differ)" : "", num_matched,
                        num_sites, consumers.size(), tier2_loads, spin, budget);
    } else if (num_sites == 0) {
        info.first_wg_verdict = fmt::format("reject: no device writes{}", spin);
    } else if (num_wg0_sites == 0) {
        info.first_wg_verdict = fmt::format("reject: no WG0-only write ({} sites; first {}){}{}",
                                            num_sites, first_reject, spin, budget);
    } else {
        info.first_wg_verdict =
            fmt::format("reject: {} WG0-only writes without later atomics of other workgroups "
                        "(tier2_loads={}){}{}",
                        num_wg0_sites, tier2_loads, spin, budget);
    }
}

} // namespace Shader::Optimization
