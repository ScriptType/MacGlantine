// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <array>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "shader_recompiler/frontend/ampere/lower_to_maxwell.h"
#include "shader_recompiler/frontend/ir/program.h"
#include "shader_recompiler/frontend/maxwell/translate/translate.h"
#include "shader_recompiler/host_translate_info.h"
#include "shader_recompiler/ir_opt/passes.h"

namespace {
using Shader::Ampere::Instruction;
using Shader::Ampere::LowerToMaxwell;

constexpr std::array<Instruction, 3> sample{{
    {{0x3f057899, 0x14, 0x08011604, 0x000fd200}},
    {{0x02007f60, 0x30000403, 0x0c9e0f02, 0x101f4200}},
    {{0x0000794d, 0, 0x03800000, 0}},
}};

u64 Copy(u32 target, u32 source, u32 predicate = 7) {
    return 0x5c98000000000000ULL | (u64{predicate} << 16) | target | (u64{15} << 39) |
           (u64{source} << 20);
}

class TextureEnvironment final : public Shader::Environment {
public:
    explicit TextureEnvironment(std::span<const u64> instructions_) : instructions{instructions_} {}

    u64 ReadInstruction(u32 address) override {
        for (u32 i = 0; i < instructions.size(); ++i) {
            if (address == 0x50 + i * 8 + ((i + 1) / 3) * 8) return instructions[i];
        }
        FAIL("Read outside lowered instructions");
        return 0;
    }
    u32 ReadCbufValue(u32 index, u32 offset) override {
        REQUIRE(index == 2);
        REQUIRE((offset == 0x168 || offset == 0x170 || offset == 0x568));
        return offset == 0x568 ? 0x12300000U : offset == 0x170 ? 0xbcdefU : 0xabcdeU;
    }
    Shader::TextureType ReadTextureType(u32 handle) override {
        REQUIRE((handle == 0x123abcde || handle == 0x123bcdef));
        return Shader::TextureType::Color2D;
    }
    Shader::TexturePixelFormat ReadTexturePixelFormat(u32 handle) override {
        REQUIRE((handle == 0x123abcde || handle == 0x123bcdef));
        return Shader::TexturePixelFormat::A8B8G8R8_UNORM;
    }
    bool IsTexturePixelFormatInteger(u32 handle) override {
        REQUIRE((handle == 0x123abcde || handle == 0x123bcdef));
        return false;
    }
    u32 ReadViewportTransformState() override { return 1; }
    u32 TextureBoundBuffer() const override {
        FAIL("Bindless TEX must not use the bound texture buffer");
        return 0;
    }
    u32 LocalMemorySize() const override { return 0; }
    u32 SharedMemorySize() const override { return 0; }
    std::array<u32, 3> WorkgroupSize() const override { return {1, 1, 1}; }
    bool HasHLEMacroState() const override { return false; }
    std::optional<Shader::ReplaceConstant> GetReplaceConstBuffer(u32, u32) override {
        return std::nullopt;
    }
    void Dump(u64, u64) override {}

private:
    std::span<const u64> instructions;
};

TEST_CASE("Ampere uniform bindless TEX traces both merged cbuf handle sources",
          "[video_core][ampere][bindless_tex]") {
    const u32 lod = GENERATE(0U, 1U);
    const u32 mask = GENERATE(1U, 3U, 15U);
    const u32 nodep = GENERATE(0U, 1U);
    std::array<Instruction, 33> code{{
        {{0x00047ab9, 0x00805a00, 0x00000800, 0x000fe400}},
        {{0x00057ab9, 0x00815a00, 0x00000800, 0x000fe400}},
        {{0x04047292, 0x00000005, 0x0f8efc3f, 0x000fc800}},
        sample[0],
        {{0x00107308, 0x00000010, 0x00001000, 0x001e6400}},
        {{0x10137220, 0x00000013, 0x0041c000, 0x042fe200}},
        {{0x10127220, 0x00000015, 0x0041c000, 0x000fc600}},
        {{0x13157a20, 0x01402100, 0x00410000, 0x000fc800}},
        {{0x12157a23, 0x01402000, 0x00010015, 0x000fc800}},
        {{0x15147621, 0x01402200, 0x00010000, 0x000fe200}},
        {{0x13157a20, 0x01401d00, 0x00410000, 0x040fe200}},
        {{0x13137a20, 0x01401900, 0x00410000, 0x000fc600}},
        {{0x12157a23, 0x01401c00, 0x00010015, 0x040fe200}},
        {{0x00147308, 0x00000014, 0x00001000, 0x000e2200}},
        {{0x12137a23, 0x01401800, 0x00010013, 0x000fe400}},
        {{0x15157621, 0x01401e00, 0x00010000, 0x000fe400}},
        {{0x13137621, 0x01401a00, 0x00010000, 0x000fe400}},
        {{0x15127220, 0x00000014, 0x00410000, 0x081fe400}},
        {{0x13137220, 0x00000014, 0x00410000, 0x000fc400}},
        {{0x01017220, 0x00000012, 0x00410000, 0x084fe200}},
        {{0x05057220, 0x00000012, 0x00410000, 0x008fc600}},
        {{0x00007223, 0x00000013, 0x00010001, 0x080fe200}},
        {{0x04047223, 0x00000013, 0x00010005, 0x000fc600}},
        {{0x03007221, 0x00000000, 0x00010000, 0x000fe200}},
        {{0x07077221, 0x00000004, 0x00010000, 0x000fc600}},
        {{0x09097220, 0x00000000, 0x00410000, 0x090fe200}},
        {{0x0d0d7220, 0x00000000, 0x00410000, 0x000fc600}},
        {{0x08097223, 0x00000007, 0x00010009, 0x080fe200}},
        {{0x0c057223, 0x00000007, 0x0001000d, 0x000fc600}},
        {{0x0a047221, 0x00000009, 0x00010000, 0x000fe200}},
        {{0x0e057221, 0x00000005, 0x00010000, 0x000fcc00}},
        {{0x04047f60, 0x30000405, 0x0c1e0f06, 0x100f4200}},
        sample[2],
    }};
    code[31].words[2] = 0x081e0000U | (nodep << 26) | (lod << 23) | (mask << 8) |
                        (mask == 15 ? 6U : 255U);
    const auto lowered = LowerToMaxwell(code);
    REQUIRE(static_cast<bool>(lowered));
    // The TEX.B of the sample keeps .NODEP (bit 49).
    const auto first = lowered.instructions.begin() + lowered.source_instruction_offsets[31];
    const auto tex = std::find_if(first, lowered.instructions.begin() + lowered.source_instruction_offsets[32],
                                  [](u64 instruction) { return (instruction >> 52) == 0xdeb; });
    REQUIRE(tex != lowered.instructions.end());
    REQUIRE(((*tex >> 49) & 1) == nodep);
    REQUIRE(lowered.source_size == sizeof(code));
    REQUIRE(lowered.required_texture_buffer == ~0U);
    TextureEnvironment env{lowered.instructions};
    Shader::ObjectPool<Shader::IR::Inst> pool;
    Shader::IR::Block block{pool};
    Shader::IR::Program program;
    program.blocks = {&block};
    program.post_order_blocks = {&block};
    const u32 last = static_cast<u32>(lowered.instructions.size() - 1);
    Shader::Maxwell::Translate(env, &block, 0x50, 0x50 + last * 8 + ((last + 1) / 3) * 8);
    Shader::Optimization::SsaRewritePass(program);
    Shader::Optimization::ConstantPropagationPass(env, program);
    Shader::HostTranslateInfo host_info;
    host_info.ApplyDescriptorLimitPolicy();
    Shader::Optimization::TexturePass(env, program, host_info);
    const auto expected = lod ? Shader::IR::Opcode::ImageSampleExplicitLod
                              : Shader::IR::Opcode::ImageSampleImplicitLod;
    REQUIRE(std::count_if(block.begin(), block.end(), [expected](const Shader::IR::Inst& inst) {
                return inst.GetOpcode() == expected;
            }) == 1);
    REQUIRE(program.info.texture_descriptors.size() == 1);
    const auto& descriptor = program.info.texture_descriptors.front();
    REQUIRE(descriptor.type == Shader::TextureType::Color2D);
    REQUIRE_FALSE(descriptor.is_depth);
    REQUIRE(descriptor.has_secondary);
    REQUIRE(descriptor.cbuf_index == 2);
    REQUIRE(descriptor.cbuf_offset == 0x168);
    REQUIRE(descriptor.secondary_cbuf_index == 2);
    REQUIRE(descriptor.secondary_cbuf_offset == 0x568);
    REQUIRE(descriptor.shift_left == 0);
    REQUIRE(descriptor.secondary_shift_left == 0);
    REQUIRE(descriptor.count == 1);
}

class MixedFetchEnvironment final : public Shader::Environment {
public:
    MixedFetchEnvironment(std::span<const u64> instructions_, Shader::TextureType type_)
        : instructions{instructions_}, type{type_} {}

    u64 ReadInstruction(u32 address) override {
        for (u32 i = 0; i < instructions.size(); ++i) {
            if (address == 0x50 + i * 8 + ((i + 1) / 3) * 8) return instructions[i];
        }
        FAIL("Read outside mixed-fetch instructions");
        return 0;
    }
    u32 ReadCbufValue(u32 index, u32 offset) override {
        REQUIRE((index == 2 || index == 4));
        REQUIRE(offset == 0x600);
        return index == 2 ? 0x20 : 0x40;
    }
    Shader::TextureType ReadTextureType(u32 handle) override {
        REQUIRE((handle == 0x20 || handle == 0x40));
        return handle == 0x20 ? Shader::TextureType::Color2D : type;
    }
    Shader::TexturePixelFormat ReadTexturePixelFormat(u32 handle) override {
        REQUIRE((handle == 0x20 || handle == 0x40));
        return Shader::TexturePixelFormat::A8B8G8R8_UNORM;
    }
    bool IsTexturePixelFormatInteger(u32 handle) override {
        REQUIRE((handle == 0x20 || handle == 0x40));
        return false;
    }
    u32 TextureBoundBuffer() const override { return 2; }
    u32 ReadViewportTransformState() override { return 1; }
    u32 LocalMemorySize() const override { return 0; }
    u32 SharedMemorySize() const override { return 0; }
    std::array<u32, 3> WorkgroupSize() const override { return {1, 1, 1}; }
    bool HasHLEMacroState() const override { return false; }
    std::optional<Shader::ReplaceConstant> GetReplaceConstBuffer(u32, u32) override {
        return std::nullopt;
    }
    void Dump(u64, u64) override {}

private:
    std::span<const u64> instructions;
    Shader::TextureType type;
};

TEST_CASE("Ampere mixed-cbuf F32 texel fetches retain each descriptor and split output",
          "[video_core][ampere][bindless_tex]") {
    const u32 dimension = GENERATE(0U, 1U, 2U, 5U);
    const u32 mask = GENERATE(1U, 3U, 9U, 7U, 15U);
    const u32 nodep = GENERATE(0U, 1U);
    const u32 count = static_cast<u32>(std::popcount(mask));
    const u32 second = count > 2 ? 20U : 255U;
    std::array<Instruction, 3> code{{
        {{0x26267b66, 0x3081802d, 0x049e01ff, 0x004f4a00}},
        {{0x08087b66, 0x1101800a | (dimension << 29),
          0x009e0000 | (nodep << 26) | (mask << 8) | second, 0x004f4a00}},
        sample[2],
    }};
    const auto lowered = LowerToMaxwell(code);
    REQUIRE(static_cast<bool>(lowered));
    REQUIRE(lowered.required_texture_buffer == 2);
    const u32 begin = lowered.source_instruction_offsets[1];
    REQUIRE(lowered.instructions[begin] == Copy(250, 8));
    const u32 coordinates = dimension == 0 ? 1U : dimension == 1 ? 2U : 3U;
    if (dimension == 1) REQUIRE(lowered.instructions[begin + 1] == Copy(251, 10));
    if (coordinates == 3) {
        REQUIRE(lowered.instructions[begin + 1] == Copy(251, 9));
        REQUIRE(lowered.instructions[begin + 2] == Copy(252, 10));
    }
    REQUIRE(lowered.instructions[begin + coordinates] ==
            (0x4c98000000070000ULL | 253ULL | (15ULL << 39) |
             (0x180ULL << 20) | (4ULL << 34)));
    const u64 fetch = lowered.instructions[begin + coordinates + 1];
    REQUIRE((fetch >> 56) == 0xdd);
    REQUIRE(((fetch >> 49) & 1) == nodep);
    REQUIRE(((fetch >> 31) & 15) == mask);
    for (u32 i = 0; i < count; ++i) {
        REQUIRE(lowered.instructions[begin + coordinates + 2 + i] ==
                Copy(i >= 2 ? second + i - 2 : 8 + i, 250 + i));
    }
    const auto type = dimension == 0 ? Shader::TextureType::Color1D :
                      dimension == 1 ? Shader::TextureType::Color2D :
                      dimension == 2 ? Shader::TextureType::Color3D :
                                       Shader::TextureType::ColorArray2D;
    MixedFetchEnvironment env{lowered.instructions, type};
    Shader::ObjectPool<Shader::IR::Inst> pool;
    Shader::IR::Block block{pool};
    Shader::IR::Program program;
    program.blocks = {&block};
    program.post_order_blocks = {&block};
    const u32 last = static_cast<u32>(lowered.instructions.size() - 1);
    Shader::Maxwell::Translate(env, &block, 0x50, 0x50 + last * 8 + ((last + 1) / 3) * 8);
    Shader::Optimization::SsaRewritePass(program);
    Shader::Optimization::ConstantPropagationPass(env, program);
    Shader::HostTranslateInfo host_info;
    host_info.ApplyDescriptorLimitPolicy();
    Shader::Optimization::TexturePass(env, program, host_info);
    REQUIRE(program.info.texture_descriptors.size() == 2);
    REQUIRE(program.info.texture_descriptors[0].cbuf_index == 2);
    REQUIRE(program.info.texture_descriptors[0].cbuf_offset == 0x600);
    REQUIRE(program.info.texture_descriptors[1].cbuf_index == 4);
    REQUIRE(program.info.texture_descriptors[1].cbuf_offset == 0x600);
    REQUIRE(program.info.texture_descriptors[1].type == type);
}

TEST_CASE("Ampere uniform bindless TEX preserves predicates and accepts verified even handles",
          "[video_core][ampere][bindless_tex]") {
    for (u32 handle = 0; handle < 16; handle += 2) {
        for (const u32 predicate : {0U, 7U, 10U}) {
            auto code = sample;
            code[0].words[0] = 0x3f007899U | ((handle + 1) << 16);
            code[0].words[2] = 0x08011600U | handle;
            code[1].words[0] = (code[1].words[0] & ~0xf000U) | (predicate << 12);
            code[1].words[1] = 0x30000003U | (handle << 8);
            const auto lowered = LowerToMaxwell(code);
            REQUIRE(static_cast<bool>(lowered));
            REQUIRE(((lowered.instructions[3] >> 20) & 255) == 216 + handle);
            for (u32 i = 1; i < 8; ++i) {
                REQUIRE(((lowered.instructions[i] >> 16) & 15) == predicate);
            }
        }
    }
}

TEST_CASE("Ampere uniform bindless TEX does not change bound texture metadata",
          "[video_core][ampere][bindless_tex]") {
    const std::array<Instruction, 4> code{{
        {{0x02007b60, 0x30800003, 0x0c9e0f02, 0x101f4200}},
        sample[0], sample[1], sample[2],
    }};
    const auto lowered = LowerToMaxwell(code);
    REQUIRE(static_cast<bool>(lowered));
    REQUIRE(lowered.required_texture_buffer == 2);
}

} // namespace
