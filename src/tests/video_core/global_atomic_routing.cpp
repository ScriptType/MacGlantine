// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "shader_recompiler/backend/spirv/emit_spirv.h"
#include "shader_recompiler/environment.h"
#include "shader_recompiler/frontend/ir/basic_block.h"
#include "shader_recompiler/frontend/ir/ir_emitter.h"
#include "shader_recompiler/frontend/ir/program.h"
#include "shader_recompiler/host_translate_info.h"
#include "shader_recompiler/ir_opt/passes.h"
#include "shader_recompiler/profile.h"

namespace {
using namespace Shader;

class StubEnvironment final : public Environment {
public:
    StubEnvironment() {
        stage = Stage::Compute;
    }
    u64 ReadInstruction(u32) override { return 0; }
    u32 ReadCbufValue(u32, u32) override { return 0; }
    TextureType ReadTextureType(u32) override { return {}; }
    TexturePixelFormat ReadTexturePixelFormat(u32) override { return {}; }
    bool IsTexturePixelFormatInteger(u32) override { return false; }
    u32 ReadViewportTransformState() override { return 0; }
    u32 TextureBoundBuffer() const override { return 0; }
    u32 LocalMemorySize() const override { return 0; }
    u32 SharedMemorySize() const override { return 0; }
    std::array<u32, 3> WorkgroupSize() const override { return {1, 1, 1}; }
    bool HasHLEMacroState() const override { return false; }
    std::optional<ReplaceConstant> GetReplaceConstBuffer(u32, u32) override {
        return std::nullopt;
    }
    void Dump(u64, u64) override {}
};

// SPIR-V instructions with opcode `opcode`, as their operand words.
std::vector<std::vector<u32>> Instructions(const std::vector<u32>& code, u32 opcode) {
    std::vector<std::vector<u32>> result;
    for (size_t i = 5; i < code.size();) {
        const u32 count = code[i] >> 16;
        REQUIRE(count > 0);
        REQUIRE(i + count <= code.size());
        if ((code[i] & 0xffff) == opcode) {
            result.emplace_back(code.begin() + i + 1, code.begin() + i + count);
        }
        i += count;
    }
    return result;
}

// GLANTINE_TEST_SPIRV_OUT=<dir>: also write the modules there, for spirv-val and the driver's
// offline compiler.
void Keep(const std::vector<u32>& code, IR::Opcode opcode, bool array_loop) {
    if (const char* const dir = std::getenv("GLANTINE_TEST_SPIRV_OUT")) {
        std::ofstream file{std::string{dir} + "/global_atomic_" +
                               std::to_string(static_cast<u32>(opcode)) +
                               (array_loop ? "_loop" : "") + ".comp.spv",
                           std::ios::binary};
        file.write(reinterpret_cast<const char*>(code.data()),
                   static_cast<std::streamsize>(code.size() * sizeof(u32)));
    }
}

// A compute program whose atomic address comes from global memory, so the storage buffer pass
// tracks the load but not the atomic. array_loop: this tree's routing through one storage buffer
// array (Profile::route_loop) with the native float add (Profile::native_f32_add), as on
// KosmicKrisp.
std::vector<u32> EmitUntrackedAtomic(IR::Opcode opcode, bool array_loop = false) {
    ObjectPool<IR::Inst> pool;
    IR::Block block{pool};
    IR::IREmitter ir{block};
    const auto low = ir.GetCbuf(ir.Imm32(0), ir.Imm32(0x110));
    const auto high = ir.GetCbuf(ir.Imm32(0), ir.Imm32(0x114));
    const auto loaded = ir.LoadGlobal64(ir.PackUint2x32(ir.CompositeConstruct(low, high)));
    const IR::U64 address{ir.PackUint2x32(
        ir.CompositeConstruct(ir.CompositeExtract(loaded, 0), ir.CompositeExtract(loaded, 1)))};
    const IR::Value value{opcode == IR::Opcode::GlobalAtomicAddF32 ? IR::Value{ir.Imm32(1.0f)}
                                                                   : IR::Value{ir.Imm32(1)}};
    const IR::Value previous{&*block.PrependNewInst(block.end(), opcode, {address, value})};
    const IR::U32 result{opcode == IR::Opcode::GlobalAtomicAddF32
                             ? IR::U32{ir.BitCast<IR::U32>(IR::F32{previous})}
                             : IR::U32{previous}};
    ir.WriteGlobal32(address, result);

    IR::Program program;
    program.stage = Stage::Compute;
    program.workgroup_size = {1, 1, 1};
    program.blocks = {&block};
    program.post_order_blocks = {&block};
    program.syntax_list = {{{.block = &block}, IR::AbstractSyntaxNode::Type::Block},
                           {{}, IR::AbstractSyntaxNode::Type::Return}};
    HostTranslateInfo host{};
    host.min_ssbo_alignment = 16;
    StubEnvironment env;
    Optimization::GlobalMemoryToStorageBufferPass(env, program, host);
    REQUIRE(std::ranges::any_of(block.Instructions(), [&](const IR::Inst& inst) {
        return inst.GetOpcode() == opcode;
    }));
    Optimization::CollectShaderInfoPass(env, program);
    program.info.native_global_bounds = true;
    program.info.constant_buffer_descriptors = {{0, 1}};

    Profile profile{};
    profile.supported_spirv = 0x00010300;
    profile.support_int64 = true;
    profile.support_descriptor_aliasing = true;
    profile.unified_descriptor_binding = true;
    profile.min_ssbo_alignment = 16;
    profile.route_loop = array_loop;
    profile.native_f32_add = array_loop;
    std::vector<u32> code{Backend::SPIRV::EmitSPIRV(profile, program)};
    Keep(code, opcode, array_loop);
    return code;
}
} // namespace

TEST_CASE("Untracked 32-bit global atomics route to their storage buffer",
          "[shader_recompiler][global_memory]") {
    constexpr u32 OpFunctionCall = 57;
    constexpr u32 OpAtomicCompareExchange = 230;
    // OpAtomicExchange 229, IAdd 234, SMin 236, UMin 237, SMax 238, UMax 239, And 240, Or 241,
    // Xor 242. INC, DEC and F32 add go through the storage buffer CAS loops.
    const std::array<std::pair<IR::Opcode, u32>, 12> cases{{
        {IR::Opcode::GlobalAtomicIAdd32, 234},
        {IR::Opcode::GlobalAtomicSMin32, 236},
        {IR::Opcode::GlobalAtomicUMin32, 237},
        {IR::Opcode::GlobalAtomicSMax32, 238},
        {IR::Opcode::GlobalAtomicUMax32, 239},
        {IR::Opcode::GlobalAtomicAnd32, 240},
        {IR::Opcode::GlobalAtomicOr32, 241},
        {IR::Opcode::GlobalAtomicXor32, 242},
        {IR::Opcode::GlobalAtomicExchange32, 229},
        {IR::Opcode::GlobalAtomicInc32, OpAtomicCompareExchange},
        {IR::Opcode::GlobalAtomicDec32, OpAtomicCompareExchange},
        {IR::Opcode::GlobalAtomicAddF32, OpAtomicCompareExchange},
    }};
    for (const auto& [opcode, atomic] : cases) {
        CAPTURE(static_cast<u32>(opcode));
        std::vector<u32> code;
        REQUIRE_NOTHROW(code = EmitUntrackedAtomic(opcode));
        CHECK_FALSE(Instructions(code, atomic).empty());
        CHECK_FALSE(Instructions(code, OpFunctionCall).empty());
    }
}

TEST_CASE("Untracked 32-bit global atomics route through the storage buffer array",
          "[shader_recompiler][global_memory]") {
    constexpr u32 OpDecorate = 71;
    constexpr u32 OpFunctionCall = 57;
    constexpr u32 OpAtomicCompareExchange = 230;
    constexpr u32 OpAtomicFAddEXT = 6035;
    constexpr u32 NonUniform = 5300;
    const std::array<std::pair<IR::Opcode, u32>, 12> cases{{
        {IR::Opcode::GlobalAtomicIAdd32, 234},
        {IR::Opcode::GlobalAtomicSMin32, 236},
        {IR::Opcode::GlobalAtomicUMin32, 237},
        {IR::Opcode::GlobalAtomicSMax32, 238},
        {IR::Opcode::GlobalAtomicUMax32, 239},
        {IR::Opcode::GlobalAtomicAnd32, 240},
        {IR::Opcode::GlobalAtomicOr32, 241},
        {IR::Opcode::GlobalAtomicXor32, 242},
        {IR::Opcode::GlobalAtomicExchange32, 229},
        {IR::Opcode::GlobalAtomicInc32, OpAtomicCompareExchange},
        {IR::Opcode::GlobalAtomicDec32, OpAtomicCompareExchange},
        // Native where the buffer has a float view: no compare-exchange loop.
        {IR::Opcode::GlobalAtomicAddF32, OpAtomicFAddEXT},
    }};
    for (const auto& [opcode, atomic] : cases) {
        CAPTURE(static_cast<u32>(opcode));
        std::vector<u32> code;
        REQUIRE_NOTHROW(code = EmitUntrackedAtomic(opcode, true));
        CHECK_FALSE(Instructions(code, atomic).empty());
        CHECK_FALSE(Instructions(code, OpFunctionCall).empty());
        // The routed buffer is an element of the storage buffer array, picked per invocation.
        CHECK(std::ranges::any_of(Instructions(code, OpDecorate), [](const auto& operands) {
            return operands.size() == 2 && operands[1] == NonUniform;
        }));
        if (opcode == IR::Opcode::GlobalAtomicAddF32) {
            CHECK(Instructions(code, OpAtomicCompareExchange).empty());
        }
    }
}
