// SPDX-License-Identifier: GPL-3.0-or-later
#include <array>
#include <bit>
#include <catch2/catch_test_macros.hpp>
#include "shader_recompiler/environment.h"
#include "shader_recompiler/frontend/ir/ir_emitter.h"
#include "shader_recompiler/frontend/ir/program.h"
#include "shader_recompiler/ir_opt/passes.h"

namespace {
namespace IR = Shader::IR;
constexpr std::array<u32, 3> Attributes{0x87654321, 0xfedcba98, 0x12345678};
u32 RawWord(u32 bank, u32 offset) {
    return 0xa5a50000u | ((bank & 255) << 8) | ((offset / 4) & 255);
}
struct Environment : Shader::Environment {
    bool enabled{true};
    u64 ReadInstruction(u32) override {
        return 0;
    }
    u32 ReadCbufValue(u32, u32) override {
        return 0;
    }
    Shader::TextureType ReadTextureType(u32) override {
        return Shader::TextureType::Color2D;
    }
    Shader::TexturePixelFormat ReadTexturePixelFormat(u32) override {
        return Shader::TexturePixelFormat::A8B8G8R8_UNORM;
    }
    bool IsTexturePixelFormatInteger(u32) override {
        return false;
    }
    u32 ReadViewportTransformState() override {
        return 1;
    }
    u32 TextureBoundBuffer() const override {
        return 0;
    }
    u32 LocalMemorySize() const override {
        return 0;
    }
    u32 SharedMemorySize() const override {
        return 0;
    }
    std::array<u32, 3> WorkgroupSize() const override {
        return {1, 1, 1};
    }
    bool HasHLEMacroState() const override {
        return enabled;
    }
    std::optional<Shader::ReplaceConstant> GetReplaceConstBuffer(u32 bank, u32 offset) override {
        if (!enabled || bank || offset < 0x640 || offset > 0x648 || offset % 4)
            return {};
        return std::array{Shader::ReplaceConstant::BaseVertex,
                          Shader::ReplaceConstant::BaseInstance,
                          Shader::ReplaceConstant::DrawID}[(offset - 0x640) / 4];
    }
    void Dump(u64, u64) override {}
};
u32 Evaluate(IR::Value value, u32 bank, u32 offset) {
    value = value.Resolve();
    if (value.IsImmediate()) {
        if (value.Type() == IR::Type::U1)
            return value.U1();
        if (value.Type() == IR::Type::F32)
            return std::bit_cast<u32>(value.F32());
        return value.U32();
    }
    const auto& inst = *value.InstRecursive();
    auto arg = [&](size_t i) { return Evaluate(inst.Arg(i), bank, offset); };
    switch (inst.GetOpcode()) {
    case IR::Opcode::GetAttributeU32:
        switch (inst.Arg(0).Attribute()) {
        case IR::Attribute::VertexId:
            return offset;
        case IR::Attribute::InstanceId:
            return bank;
        case IR::Attribute::BaseVertex:
            return Attributes[0];
        case IR::Attribute::BaseInstance:
            return Attributes[1];
        case IR::Attribute::DrawID:
            return Attributes[2];
        default:
            FAIL("Unexpected attribute");
            return 0;
        }
    case IR::Opcode::GetCbufU32:
        return RawWord(arg(0), arg(1));
    case IR::Opcode::BitwiseAnd32:
        return arg(0) & arg(1);
    case IR::Opcode::IAdd32:
        return arg(0) + arg(1);
    case IR::Opcode::IEqual:
        return arg(0) == arg(1);
    case IR::Opcode::LogicalAnd:
        return arg(0) && arg(1);
    case IR::Opcode::SelectU32:
        return arg(0) ? arg(1) : arg(2);
    case IR::Opcode::ShiftLeftLogical32:
        return arg(0) << (arg(1) & 31);
    case IR::Opcode::BitCastF32U32:
    case IR::Opcode::BitCastU32F32:
        return arg(0);
    case IR::Opcode::BitFieldUExtract:
        return (arg(0) >> arg(1)) & ((1u << arg(2)) - 1);
    case IR::Opcode::BitFieldSExtract: {
        const auto bits = arg(2);
        return u32(s32(arg(0) << (32 - arg(1) - bits)) >> (32 - bits));
    }
    default:
        FAIL("Unexpected IR opcode " << u32(inst.GetOpcode()));
        return 0;
    }
}
TEST_CASE("HLE dynamic constant loads preserve draw attributes and unrelated words",
          "[video_core][native_hle_cbuf]") {
    Environment env;
    Shader::ObjectPool<IR::Inst> pool;
    IR::Block block{pool};
    IR::IREmitter ir{block};
    const auto bank = ir.GetAttributeU32(IR::Attribute::InstanceId);
    const auto offset = ir.GetAttributeU32(IR::Attribute::VertexId);
    const auto integer = ir.GetCbuf(bank, offset);
    const auto floating = ir.GetFloatCbuf(bank, offset);
    Shader::IR::Program program;
    program.blocks = {&block};
    program.post_order_blocks = {&block};
    Shader::Optimization::ConstantPropagationPass(env, program);
    const auto count = block.Instructions().size();
    Shader::Optimization::ConstantPropagationPass(env, program);
    CHECK(block.Instructions().size() == count);
    for (u32 binding : {0u, 1u, 17u})
        for (u32 address = 0x63c; address < 0x650; ++address) {
            const auto word = address & ~3u;
            const auto expected = binding == 0 && word >= 0x640 && word <= 0x648
                                      ? Attributes[(word - 0x640) / 4]
                                      : RawWord(binding, address);
            CHECK(Evaluate(integer, binding, address) == expected);
            CHECK(Evaluate(floating, binding, address) == expected);
        }
}
TEST_CASE("HLE subword and vector constant loads retain width and sign",
          "[video_core][native_hle_cbuf]") {
    Environment env;
    for (u32 bits : {8u, 16u, 64u})
        for (bool sign : {false, true}) {
            Shader::ObjectPool<IR::Inst> pool;
            IR::Block block{pool};
            IR::IREmitter ir{block};
            const auto offset = ir.GetAttributeU32(IR::Attribute::VertexId);
            const auto result = ir.GetCbuf(ir.Imm32(0), offset, bits, sign);
            IR::Program program;
            program.blocks = {&block};
            program.post_order_blocks = {&block};
            Shader::Optimization::ConstantPropagationPass(env, program);
            for (u32 address = 0x638; address < 0x650; ++address) {
                if (bits == 64) {
                    const auto* pair = result.Resolve().InstRecursive();
                    REQUIRE(pair->GetOpcode() == IR::Opcode::CompositeConstructU32x2);
                    for (u32 lane = 0; lane < 2; ++lane) {
                        const auto at = (address & ~7u) + lane * 4;
                        const auto expected = at >= 0x640 && at <= 0x648
                                                  ? Attributes[(at - 0x640) / 4]
                                                  : RawWord(0, at);
                        CHECK(Evaluate(pair->Arg(lane), 0, address) == expected);
                    }
                } else {
                    const auto at = address & ~3u;
                    const auto raw =
                        at >= 0x640 && at <= 0x648 ? Attributes[(at - 0x640) / 4] : RawWord(0, at);
                    const auto shift = (address & (bits == 8 ? 3 : 2)) * 8;
                    const auto masked = (raw >> shift) & ((1u << bits) - 1);
                    const auto expected =
                        sign ? u32(s32(masked << (32 - bits)) >> (32 - bits)) : masked;
                    CHECK(Evaluate(result, 0, address) == expected);
                }
            }
        }
}
TEST_CASE("Ordinary constant loads keep their original shader path",
          "[video_core][native_hle_cbuf]") {
    Environment env;
    env.enabled = false;
    Shader::ObjectPool<IR::Inst> pool;
    IR::Block block{pool};
    IR::IREmitter ir{block};
    const auto result = ir.GetCbuf(ir.Imm32(0), ir.GetAttributeU32(IR::Attribute::VertexId));
    IR::Program program;
    program.blocks = {&block};
    program.post_order_blocks = {&block};
    Shader::Optimization::ConstantPropagationPass(env, program);
    CHECK(result.Resolve().InstRecursive()->GetOpcode() == IR::Opcode::GetCbufU32);
    CHECK(Evaluate(result, 0, 0x640) == RawWord(0, 0x640));
}
TEST_CASE("Native draw preflight tracks precise driver parameter overlaps",
          "[video_core][native_hle_cbuf]") {
    Environment env;
    env.enabled = false;
    for (u32 binding : {0u, 1u})
        for (u32 address : {0x638u, 0x63cu, 0x640u, 0x644u, 0x648u, 0x64cu, 0x1000u}) {
            Shader::ObjectPool<IR::Inst> pool;
            IR::Block block{pool};
            IR::IREmitter ir{block};
            ir.GetCbuf(ir.Imm32(binding), ir.Imm32(address));
            IR::Program program;
            program.blocks = {&block};
            program.post_order_blocks = {&block};
            Shader::Optimization::CollectShaderInfoPass(env, program);
            const u32 expected = binding == 0 && address >= 0x640 && address <= 0x648
                                     ? 1u << ((address - 0x640) / 4)
                                     : 0;
            CHECK(program.info.native_draw_parameter_reads == expected);
        }
    for (u32 binding : {0u, 1u}) {
        Shader::ObjectPool<IR::Inst> pool;
        IR::Block block{pool};
        IR::IREmitter ir{block};
        ir.GetCbuf(ir.Imm32(binding), ir.GetAttributeU32(IR::Attribute::VertexId));
        IR::Program program;
        program.blocks = {&block};
        program.post_order_blocks = {&block};
        Shader::Optimization::CollectShaderInfoPass(env, program);
        CHECK(program.info.native_draw_parameter_reads == (binding == 0 ? 7 : 0));
    }
}

TEST_CASE("Fixed unrelated narrow loads introduce no draw builtins in one pass",
          "[video_core][native_hle_cbuf]") {
    Environment env;
    for (u32 bits : {8u, 16u, 64u})
        for (u32 address : {0x100u, 0x13cu, 0x638u, 0x650u, 0x800u}) {
            Shader::ObjectPool<IR::Inst> pool;
            IR::Block block{pool};
            IR::IREmitter ir{block};
            ir.GetCbuf(ir.Imm32(0), ir.Imm32(address), bits, false);
            IR::Program program;
            program.blocks = {&block};
            program.post_order_blocks = {&block};
            Shader::Optimization::ConstantPropagationPass(env, program);
            for (const auto& instruction : block.Instructions()) {
                CHECK(instruction.GetOpcode() != IR::Opcode::GetAttributeU32);
                CHECK(instruction.GetOpcode() != IR::Opcode::GetAttribute);
            }
        }
}

} // namespace
