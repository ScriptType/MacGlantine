// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2021 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <cstdlib>
#include <algorithm>
#include <array>
#include <bit>
#include <climits>

#include <boost/container/static_vector.hpp>

#include <fmt/ranges.h>

#include "common/assert.h"
#include "common/common_types.h"
#include "common/div_ceil.h"
#include "shader_recompiler/backend/nvn_storage_descriptor.h"
#include "shader_recompiler/backend/spirv/emit_spirv.h"
#include "shader_recompiler/backend/spirv/emit_spirv_instructions.h"
#include "shader_recompiler/coh_witness.h"
#include "shader_recompiler/backend/spirv/spirv_emit_context.h"

namespace Shader::Backend::SPIRV {
namespace {
enum class Operation {
    Increment,
    Decrement,
    FPAdd,
    FPMin,
    FPMax,
};

Id ImageType(EmitContext& ctx, const TextureDescriptor& desc) {
    const spv::ImageFormat format{spv::ImageFormat::Unknown};
    const Id type{desc.is_integer ? ctx.U32[1] : ctx.F32[1]};
    const bool depth{desc.is_depth};
    const bool ms{desc.is_multisample};
    switch (desc.type) {
    case TextureType::Color1D:
        return ctx.TypeImage(type, spv::Dim::Dim1D, depth, false, false, 1, format);
    case TextureType::ColorArray1D:
        return ctx.TypeImage(type, spv::Dim::Dim1D, depth, true, false, 1, format);
    case TextureType::Color2D:
    case TextureType::Color2DRect:
        return ctx.TypeImage(type, spv::Dim::Dim2D, depth, false, ms, 1, format);
    case TextureType::ColorArray2D:
        return ctx.TypeImage(type, spv::Dim::Dim2D, depth, true, ms, 1, format);
    case TextureType::Color3D:
        return ctx.TypeImage(type, spv::Dim::Dim3D, depth, false, false, 1, format);
    case TextureType::ColorCube:
        return ctx.TypeImage(type, spv::Dim::Cube, depth, false, false, 1, format);
    case TextureType::ColorArrayCube:
        return ctx.TypeImage(type, spv::Dim::Cube, depth, true, false, 1, format);
    case TextureType::Buffer:
        break;
    }
    throw InvalidArgument("Invalid texture type {}", desc.type);
}

spv::ImageFormat GetImageFormat(ImageFormat format) {
    switch (format) {
    case ImageFormat::Typeless:
        return spv::ImageFormat::Unknown;
    case ImageFormat::R8_UINT:
        return spv::ImageFormat::R8ui;
    case ImageFormat::R8_SINT:
        return spv::ImageFormat::R8i;
    case ImageFormat::R16_UINT:
        return spv::ImageFormat::R16ui;
    case ImageFormat::R16_SINT:
        return spv::ImageFormat::R16i;
    case ImageFormat::R32_UINT:
        return spv::ImageFormat::R32ui;
    case ImageFormat::R32G32_UINT:
        return spv::ImageFormat::Rg32ui;
    case ImageFormat::R32G32B32A32_UINT:
        return spv::ImageFormat::Rgba32ui;
    }
    throw InvalidArgument("Invalid image format {}", format);
}

// Only the formats returned by GetImageFormat can be declared on this backend.
bool NeedsExtendedFormats(spv::ImageFormat format) {
    switch (format) {
    case spv::ImageFormat::R8i:
    case spv::ImageFormat::R8ui:
    case spv::ImageFormat::R16i:
    case spv::ImageFormat::R16ui:
    case spv::ImageFormat::Rg32ui:
        return true;
    default:
        return false;
    }
}

bool Is1D(TextureType type) {
    return type == TextureType::Color1D || type == TextureType::ColorArray1D;
}

Id ImageType(EmitContext& ctx, const ImageDescriptor& desc, Id sampled_type) {
    const spv::ImageFormat format{GetImageFormat(desc.format)};
    switch (desc.type) {
    case TextureType::Color1D:
        return ctx.TypeImage(sampled_type, spv::Dim::Dim1D, false, false, false, 2, format);
    case TextureType::ColorArray1D:
        return ctx.TypeImage(sampled_type, spv::Dim::Dim1D, false, true, false, 2, format);
    case TextureType::Color2D:
        return ctx.TypeImage(sampled_type, spv::Dim::Dim2D, false, false, false, 2, format);
    case TextureType::ColorArray2D:
        return ctx.TypeImage(sampled_type, spv::Dim::Dim2D, false, true, false, 2, format);
    case TextureType::Color3D:
        return ctx.TypeImage(sampled_type, spv::Dim::Dim3D, false, false, false, 2, format);
    case TextureType::Buffer:
        throw NotImplementedException("Image buffer");
    default:
        break;
    }
    throw InvalidArgument("Invalid texture type {}", desc.type);
}

enum class StorageSampled { Float, Unsigned, Signed };

// A typed view uses the declared format; typeless views keep the bound view's numeric class.
StorageSampled StorageSampledOf(ImageFormat format, bool view_is_integer) {
    switch (format) {
    case ImageFormat::Typeless:
        return view_is_integer ? StorageSampled::Unsigned : StorageSampled::Float;
    case ImageFormat::R8_SINT:
    case ImageFormat::R16_SINT:
        return StorageSampled::Signed;
    default:
        return StorageSampled::Unsigned;
    }
}

Id StorageSampledType(const EmitContext& ctx, StorageSampled sampled) {
    switch (sampled) {
    case StorageSampled::Signed:
        return ctx.S32[1];
    case StorageSampled::Unsigned:
        return ctx.U32[1];
    case StorageSampled::Float:
        break;
    }
    return ctx.F32[1];
}

Id DefineVariable(EmitContext& ctx, Id type, std::optional<spv::BuiltIn> builtin,
                  spv::StorageClass storage_class, std::optional<Id> initializer = std::nullopt) {
    const Id pointer_type{ctx.TypePointer(storage_class, type)};
    const Id id{ctx.AddGlobalVariable(pointer_type, storage_class, initializer)};
    if (builtin) {
        ctx.Decorate(id, spv::Decoration::BuiltIn, *builtin);
    }
    ctx.interfaces.push_back(id);
    return id;
}

u32 NumVertices(InputTopology input_topology) {
    switch (input_topology) {
    case InputTopology::Points:
        return 1;
    case InputTopology::Lines:
        return 2;
    case InputTopology::LinesAdjacency:
        return 4;
    case InputTopology::Triangles:
        return 3;
    case InputTopology::TrianglesAdjacency:
        return 6;
    }
    throw InvalidArgument("Invalid input topology {}", input_topology);
}

Id DefineInput(EmitContext& ctx, Id type, bool per_invocation,
               std::optional<spv::BuiltIn> builtin = std::nullopt) {
    switch (ctx.stage) {
    case Stage::TessellationControl:
    case Stage::TessellationEval:
        if (per_invocation) {
            type = ctx.TypeArray(type, ctx.Const(32u));
        }
        break;
    case Stage::Geometry:
        if (per_invocation) {
            const u32 num_vertices{NumVertices(ctx.runtime_info.input_topology)};
            type = ctx.TypeArray(type, ctx.Const(num_vertices));
        }
        break;
    default:
        break;
    }
    return DefineVariable(ctx, type, builtin, spv::StorageClass::Input);
}

Id DefineOutput(EmitContext& ctx, Id type, std::optional<u32> invocations,
                std::optional<spv::BuiltIn> builtin = std::nullopt,
                std::optional<Id> initializer = std::nullopt) {
    if (invocations && ctx.stage == Stage::TessellationControl) {
        type = ctx.TypeArray(type, ctx.Const(*invocations));
    }
    return DefineVariable(ctx, type, builtin, spv::StorageClass::Output, initializer);
}

void DefineGenericOutput(EmitContext& ctx, size_t index, std::optional<u32> invocations) {
    static constexpr std::string_view swizzle{"xyzw"};
    const size_t base_attr_index{static_cast<size_t>(IR::Attribute::Generic0X) + index * 4};
    u32 element{0};
    while (element < 4) {
        const u32 remainder{4 - element};
        const TransformFeedbackVarying* xfb_varying{};
        const size_t xfb_varying_index{base_attr_index + element};
        if (xfb_varying_index < ctx.runtime_info.xfb_count) {
            xfb_varying = &ctx.runtime_info.xfb_varyings[xfb_varying_index];
            xfb_varying = xfb_varying->components > 0 ? xfb_varying : nullptr;
        }
        const u32 num_components{xfb_varying ? xfb_varying->components : remainder};

        const Id id{DefineOutput(ctx, ctx.F32[num_components], invocations)};
        ctx.Decorate(id, spv::Decoration::Location, static_cast<u32>(index));
        if (element > 0) {
            ctx.Decorate(id, spv::Decoration::Component, element);
        }
        if (xfb_varying) {
            ctx.Decorate(id, spv::Decoration::XfbBuffer, xfb_varying->buffer);
            ctx.Decorate(id, spv::Decoration::XfbStride, xfb_varying->stride);
            ctx.Decorate(id, spv::Decoration::Offset, xfb_varying->offset);
            if (ctx.stage == Stage::Geometry && xfb_varying->stream != 0) {
                ctx.Decorate(id, spv::Decoration::Stream, xfb_varying->stream);
            }
        }
        if (num_components < 4 || element > 0) {
            const std::string_view subswizzle{swizzle.substr(element, num_components)};
            ctx.Name(id, fmt::format("out_attr{}_{}", index, subswizzle));
        } else {
            ctx.Name(id, fmt::format("out_attr{}", index));
        }
        const GenericElementInfo info{
            .id = id,
            .first_element = element,
            .num_components = num_components,
        };
        std::fill_n(ctx.output_generics[index].begin() + element, num_components, info);
        element += num_components;
    }
}

Id GetAttributeType(EmitContext& ctx, AttributeType type) {
    switch (type) {
    case AttributeType::Float:
        return ctx.F32[4];
    case AttributeType::SignedInt:
        return ctx.TypeVector(ctx.TypeInt(32, true), 4);
    case AttributeType::UnsignedInt:
        return ctx.U32[4];
    case AttributeType::SignedScaled:
        return ctx.profile.support_scaled_attributes ? ctx.F32[4]
                                                     : ctx.TypeVector(ctx.TypeInt(32, true), 4);
    case AttributeType::UnsignedScaled:
        return ctx.profile.support_scaled_attributes ? ctx.F32[4] : ctx.U32[4];
    case AttributeType::Disabled:
        break;
    }
    throw InvalidArgument("Invalid attribute type {}", type);
}

InputGenericInfo GetAttributeInfo(EmitContext& ctx, AttributeType type, Id id) {
    switch (type) {
    case AttributeType::Float:
        return InputGenericInfo{id, ctx.input_f32, ctx.F32[1], InputGenericLoadOp::None};
    case AttributeType::UnsignedInt:
        return InputGenericInfo{id, ctx.input_u32, ctx.U32[1], InputGenericLoadOp::Bitcast};
    case AttributeType::SignedInt:
        return InputGenericInfo{id, ctx.input_s32, ctx.TypeInt(32, true),
                                InputGenericLoadOp::Bitcast};
    case AttributeType::SignedScaled:
        return ctx.profile.support_scaled_attributes
                   ? InputGenericInfo{id, ctx.input_f32, ctx.F32[1], InputGenericLoadOp::None}
                   : InputGenericInfo{id, ctx.input_s32, ctx.TypeInt(32, true),
                                      InputGenericLoadOp::SToF};
    case AttributeType::UnsignedScaled:
        return ctx.profile.support_scaled_attributes
                   ? InputGenericInfo{id, ctx.input_f32, ctx.F32[1], InputGenericLoadOp::None}
                   : InputGenericInfo{id, ctx.input_u32, ctx.U32[1], InputGenericLoadOp::UToF};
    case AttributeType::Disabled:
        return InputGenericInfo{};
    }
    throw InvalidArgument("Invalid attribute type {}", type);
}

std::string_view StageName(Stage stage) {
    switch (stage) {
    case Stage::VertexA:
        return "vs_a";
    case Stage::VertexB:
        return "vs";
    case Stage::TessellationControl:
        return "tcs";
    case Stage::TessellationEval:
        return "tes";
    case Stage::Geometry:
        return "gs";
    case Stage::Fragment:
        return "fs";
    case Stage::Compute:
        return "cs";
    case Stage::Task:
        return "ts";
    case Stage::Mesh:
        return "ms";
    }
    throw InvalidArgument("Invalid stage {}", stage);
}

template <typename... Args>
void Name(EmitContext& ctx, Id object, std::string_view format_str, Args&&... args) {
    ctx.Name(object, fmt::format(fmt::runtime(format_str), StageName(ctx.stage),
                                 std::forward<Args>(args)...)
                         .c_str());
}

void DefineConstBuffers(EmitContext& ctx, const Info& info, Id UniformDefinitions::*member_type,
                        u32 binding, Id type, char type_char, u32 element_size) {
    const Id array_type{ctx.TypeArray(type, ctx.Const(65536U / element_size))};
    ctx.Decorate(array_type, spv::Decoration::ArrayStride, element_size);

    const Id struct_type{ctx.TypeStruct(array_type)};
    Name(ctx, struct_type, "{}_cbuf_block_{}{}", ctx.stage, type_char, element_size * CHAR_BIT);
    ctx.Decorate(struct_type, spv::Decoration::Block);
    ctx.MemberName(struct_type, 0, "data");
    ctx.MemberDecorate(struct_type, 0, spv::Decoration::Offset, 0U);

    const Id struct_pointer_type{ctx.TypePointer(spv::StorageClass::Uniform, struct_type)};
    const Id uniform_type{ctx.TypePointer(spv::StorageClass::Uniform, type)};
    ctx.uniform_types.*member_type = uniform_type;

    for (const ConstantBufferDescriptor& desc : info.constant_buffer_descriptors) {
        const Id id{ctx.AddGlobalVariable(struct_pointer_type, spv::StorageClass::Uniform)};
        ctx.Decorate(id, spv::Decoration::Binding, binding);
        ctx.Decorate(id, spv::Decoration::DescriptorSet, 0U);
        ctx.Name(id, fmt::format("c{}", desc.index));
        for (size_t i = 0; i < desc.count; ++i) {
            ctx.cbufs[desc.index + i].*member_type = id;
        }
        if (ctx.profile.supported_spirv >= 0x00010400) {
            ctx.interfaces.push_back(id);
        }
        binding += desc.count;
    }
}

void DefineSsbos(EmitContext& ctx, StorageTypeDefinition& type_def,
                 Id StorageDefinitions::*member_type, const Info& info, u32 binding, Id type,
                 u32 stride) {
    const Id array_type{ctx.TypeRuntimeArray(type)};
    const Id struct_type{ctx.TypeStruct(array_type)};
    if (struct_type.value != ctx.shared_spill_type.value) {
        ctx.Decorate(array_type, spv::Decoration::ArrayStride, stride);
        ctx.Decorate(struct_type, spv::Decoration::Block);
        ctx.MemberDecorate(struct_type, 0, spv::Decoration::Offset, 0U);
    }
    if (info.requires_coherent_global_memory) {
        ctx.MemberDecorate(struct_type, 0, spv::Decoration::Coherent);
    }

    const Id struct_pointer{ctx.TypePointer(spv::StorageClass::StorageBuffer, struct_type)};
    type_def.array = struct_pointer;
    type_def.element = ctx.TypePointer(spv::StorageClass::StorageBuffer, type);

    if (ctx.storage_arrays) {
        // One binding with a descriptor per storage buffer (every count is 1), in the same order;
        // the bindings after it keep their numbers (DescriptorLayoutBuilder::Add).
        const u32 count{static_cast<u32>(info.storage_buffers_descriptors.size())};
        const Id array_type{ctx.TypeArray(struct_type, ctx.Const(count))};
        const Id id{ctx.AddGlobalVariable(ctx.TypePointer(spv::StorageClass::StorageBuffer,
                                                          array_type),
                                          spv::StorageClass::StorageBuffer)};
        ctx.Decorate(id, spv::Decoration::Binding, binding);
        ctx.Decorate(id, spv::Decoration::DescriptorSet, 0U);
        ctx.Name(id, "ssbos");
        if (ctx.profile.supported_spirv >= 0x00010400) {
            ctx.interfaces.push_back(id);
        }
        ctx.ssbo_arrays.*member_type = id;
        ctx.ssbo_element_pointers.*member_type = struct_pointer;
        return;
    }
    u32 index{};
    for (const StorageBufferDescriptor& desc : info.storage_buffers_descriptors) {
        const Id id{ctx.AddGlobalVariable(struct_pointer, spv::StorageClass::StorageBuffer)};
        ctx.Decorate(id, spv::Decoration::Binding, binding);
        ctx.Decorate(id, spv::Decoration::DescriptorSet, 0U);
        ctx.Name(id, fmt::format("ssbo{}", index));
        if (ctx.profile.supported_spirv >= 0x00010400) {
            ctx.interfaces.push_back(id);
        }
        for (size_t i = 0; i < desc.count; ++i) {
            ctx.ssbos[index + i].*member_type = id;
        }
        index += desc.count;
        binding += desc.count;
    }
}

Id CasFunction(EmitContext& ctx, Operation operation, Id value_type) {
    const Id func_type{ctx.TypeFunction(value_type, value_type, value_type)};
    const Id func{ctx.OpFunction(value_type, spv::FunctionControlMask::MaskNone, func_type)};
    const Id op_a{ctx.OpFunctionParameter(value_type)};
    const Id op_b{ctx.OpFunctionParameter(value_type)};
    ctx.AddLabel();
    Id result{};
    switch (operation) {
    case Operation::Increment: {
        const Id pred{ctx.OpUGreaterThanEqual(ctx.U1, op_a, op_b)};
        const Id incr{ctx.OpIAdd(value_type, op_a, ctx.Constant(value_type, 1))};
        result = ctx.OpSelect(value_type, pred, ctx.u32_zero_value, incr);
        break;
    }
    case Operation::Decrement: {
        const Id lhs{ctx.OpIEqual(ctx.U1, op_a, ctx.Constant(value_type, 0u))};
        const Id rhs{ctx.OpUGreaterThan(ctx.U1, op_a, op_b)};
        const Id pred{ctx.OpLogicalOr(ctx.U1, lhs, rhs)};
        const Id decr{ctx.OpISub(value_type, op_a, ctx.Constant(value_type, 1))};
        result = ctx.OpSelect(value_type, pred, op_b, decr);
        break;
    }
    case Operation::FPAdd:
        result = ctx.OpFAdd(value_type, op_a, op_b);
        break;
    case Operation::FPMin:
        result = ctx.OpFMin(value_type, op_a, op_b);
        break;
    case Operation::FPMax:
        result = ctx.OpFMax(value_type, op_a, op_b);
        break;
    default:
        break;
    }
    ctx.OpReturnValue(result);
    ctx.OpFunctionEnd();
    return func;
}

Id CasLoop(EmitContext& ctx, Operation operation, Id array_pointer, Id element_pointer,
           Id value_type, Id memory_type, spv::Scope scope) {
    const bool is_shared{scope == spv::Scope::Workgroup};
    const bool is_struct{!is_shared || ctx.uses_explicit_workgroup_layout};
    const Id cas_func{CasFunction(ctx, operation, value_type)};
    const Id zero{ctx.u32_zero_value};
    const Id scope_id{ctx.Const(static_cast<u32>(scope))};

    const Id loop_header{ctx.OpLabel()};
    const Id continue_block{ctx.OpLabel()};
    const Id merge_block{ctx.OpLabel()};
    const Id func_type{is_shared
                           ? ctx.TypeFunction(value_type, ctx.U32[1], value_type)
                           : ctx.TypeFunction(value_type, ctx.U32[1], value_type, array_pointer)};

    const Id func{ctx.OpFunction(value_type, spv::FunctionControlMask::MaskNone, func_type)};
    const Id index{ctx.OpFunctionParameter(ctx.U32[1])};
    const Id op_b{ctx.OpFunctionParameter(value_type)};
    const Id base{is_shared ? ctx.shared_memory_u32 : ctx.OpFunctionParameter(array_pointer)};
    ctx.AddLabel();
    ctx.OpBranch(loop_header);
    ctx.AddLabel(loop_header);

    ctx.OpLoopMerge(merge_block, continue_block, spv::LoopControlMask::MaskNone);
    ctx.OpBranch(continue_block);

    ctx.AddLabel(continue_block);
    if (is_shared && ctx.shared_spill) {
        const Id value{ctx.SharedLoadWord(index)};
        const Id new_value{ctx.OpFunctionCall(value_type, cas_func, value, op_b)};
        const Id atomic_res{ctx.SharedCompareExchangeWord(index, new_value, value)};
        const Id success{ctx.OpIEqual(ctx.U1, atomic_res, value)};
        ctx.OpBranchConditional(success, merge_block, loop_header);

        ctx.AddLabel(merge_block);
        ctx.OpReturnValue(atomic_res);
        ctx.OpFunctionEnd();
        return func;
    }
    const Id word_pointer{is_struct ? ctx.OpAccessChain(element_pointer, base, zero, index)
                                    : ctx.OpAccessChain(element_pointer, base, index)};
    if (value_type.value == ctx.F32[2].value) {
        const Id u32_value{ctx.OpLoad(ctx.U32[1], word_pointer)};
        const Id value{ctx.OpUnpackHalf2x16(ctx.F32[2], u32_value)};
        const Id new_value{ctx.OpFunctionCall(value_type, cas_func, value, op_b)};
        const Id u32_new_value{ctx.OpPackHalf2x16(ctx.U32[1], new_value)};
        const Id atomic_res{ctx.OpAtomicCompareExchange(ctx.U32[1], word_pointer, scope_id, zero,
                                                        zero, u32_new_value, u32_value)};
        const Id success{ctx.OpIEqual(ctx.U1, atomic_res, u32_value)};
        ctx.OpBranchConditional(success, merge_block, loop_header);

        ctx.AddLabel(merge_block);
        ctx.OpReturnValue(ctx.OpUnpackHalf2x16(ctx.F32[2], atomic_res));
    } else {
        // The seed and compare-exchange access the same contended word.
        const Id value{ctx.OpAtomicLoad(memory_type, word_pointer, scope_id, zero)};
        const bool matching_type{value_type.value == memory_type.value};
        const Id bitcast_value{matching_type ? value : ctx.OpBitcast(value_type, value)};
        const Id cal_res{ctx.OpFunctionCall(value_type, cas_func, bitcast_value, op_b)};
        const Id new_value{matching_type ? cal_res : ctx.OpBitcast(memory_type, cal_res)};
        const Id atomic_res{ctx.OpAtomicCompareExchange(ctx.U32[1], word_pointer, scope_id, zero,
                                                        zero, new_value, value)};
        const Id success{ctx.OpIEqual(ctx.U1, atomic_res, value)};
        ctx.OpBranchConditional(success, merge_block, loop_header);

        ctx.AddLabel(merge_block);
        ctx.OpReturnValue(ctx.OpBitcast(value_type, atomic_res));
    }
    ctx.OpFunctionEnd();
    return func;
}

// Profile::atomic_subgroup: (index, value, ssbo) -> void around the storage float CAS loop
// cas_loop. When every active lane targets the same word, one elected lane folds the active
// lanes' values into the word in lane order with the loop's own operation (CasFunction, rounded
// to the stored type at every step) and compare-and-swaps the result, retrying the whole fold on
// failure: the word moves exactly as if those lanes had run the loop back to back, one ordering
// of the original atomics. Otherwise every lane runs the loop as before. The values travel as
// integers by OpGroupNonUniformShuffle of each lane id below max_subgroup_size; the ballot of
// the active lanes skips the others. Sirit lacks OpGroupNonUniformElect: OpLogicalNot(bool,
// scope) has its word layout, and RewriteOpcodes swaps the opcode.
Id SubgroupCasFunction(EmitContext& ctx, Operation operation, Id cas_loop, Id array_pointer,
                       Id element_pointer, Id value_type) {
    const Id op_func{CasFunction(ctx, operation, value_type)};
    const Id func_type{ctx.TypeFunction(ctx.void_id, ctx.U32[1], value_type, array_pointer)};
    const Id func{ctx.OpFunction(ctx.void_id, spv::FunctionControlMask::MaskNone, func_type)};
    const Id index{ctx.OpFunctionParameter(ctx.U32[1])};
    const Id value{ctx.OpFunctionParameter(value_type)};
    const Id base{ctx.OpFunctionParameter(array_pointer)};
    ctx.AddLabel();
    const Id scope{ctx.Const(static_cast<u32>(spv::Scope::Subgroup))};
    const Id same_label{ctx.OpLabel()};
    const Id elected_label{ctx.OpLabel()};
    const Id loop_header{ctx.OpLabel()};
    const Id loop_body{ctx.OpLabel()};
    const Id loop_merge{ctx.OpLabel()};
    const Id same_merge{ctx.OpLabel()};
    const Id each_label{ctx.OpLabel()};
    const Id merge_label{ctx.OpLabel()};
    const Id same_word{ctx.OpGroupNonUniformAllEqual(ctx.U1, scope, index)};
    ctx.OpSelectionMerge(merge_label, spv::SelectionControlMask::MaskNone);
    ctx.OpBranchConditional(same_word, same_label, each_label);

    ctx.AddLabel(same_label);
    // As CasLoop: f32x2 is stored as half2 (unpack, operate in f32, pack), the others bitcast.
    const bool is_f32x2{value_type.value == ctx.F32[2].value};
    const Id lane_type{is_f32x2 ? ctx.U32[2] : ctx.U32[1]};
    const Id value_bits{ctx.OpBitcast(lane_type, value)};
    const Id ballot{ctx.OpGroupNonUniformBallot(ctx.U32[4], scope, ctx.true_value)};
    const u32 lanes{ctx.profile.max_subgroup_size};
    std::vector<Id> lane_values(lanes);
    std::vector<Id> lane_active(lanes);
    for (u32 lane = 0; lane < lanes; ++lane) {
        const Id bits{ctx.OpGroupNonUniformShuffle(lane_type, scope, value_bits, ctx.Const(lane))};
        lane_values[lane] = ctx.OpBitcast(value_type, bits);
        const Id mask{ctx.OpCompositeExtract(ctx.U32[1], ballot, lane / 32)};
        const Id bit{ctx.OpBitwiseAnd(ctx.U32[1], mask, ctx.Const(1U << (lane % 32)))};
        lane_active[lane] = ctx.OpINotEqual(ctx.U1, bit, ctx.u32_zero_value);
    }
    const Id elected{ctx.OpLogicalNot(ctx.U1, scope)};
    ctx.opcode_rewrites.emplace_back(elected.value, spv::Op::OpGroupNonUniformElect);
    ctx.OpSelectionMerge(same_merge, spv::SelectionControlMask::MaskNone);
    ctx.OpBranchConditional(elected, elected_label, same_merge);

    ctx.AddLabel(elected_label);
    const Id zero{ctx.u32_zero_value};
    const Id device_scope{ctx.Const(static_cast<u32>(spv::Scope::Device))};
    const Id word_pointer{ctx.OpAccessChain(element_pointer, base, zero, index)};
    ctx.OpBranch(loop_header);
    ctx.AddLabel(loop_header);
    ctx.OpLoopMerge(loop_merge, loop_body, spv::LoopControlMask::MaskNone);
    ctx.OpBranch(loop_body);

    ctx.AddLabel(loop_body);
    const Id old_word{ctx.OpLoad(ctx.U32[1], word_pointer)};
    Id word{old_word};
    for (u32 lane = 0; lane < lanes; ++lane) {
        const Id current{is_f32x2 ? ctx.OpUnpackHalf2x16(ctx.F32[2], word)
                                  : ctx.OpBitcast(value_type, word)};
        const Id result{ctx.OpFunctionCall(value_type, op_func, current, lane_values[lane])};
        const Id next{is_f32x2 ? ctx.OpPackHalf2x16(ctx.U32[1], result)
                               : ctx.OpBitcast(ctx.U32[1], result)};
        word = ctx.OpSelect(ctx.U32[1], lane_active[lane], next, word);
    }
    const Id atomic_res{ctx.OpAtomicCompareExchange(ctx.U32[1], word_pointer, device_scope, zero,
                                                    zero, word, old_word)};
    const Id success{ctx.OpIEqual(ctx.U1, atomic_res, old_word)};
    ctx.OpBranchConditional(success, loop_merge, loop_header);
    ctx.AddLabel(loop_merge);
    ctx.OpBranch(same_merge);
    ctx.AddLabel(same_merge);
    ctx.OpBranch(merge_label);

    ctx.AddLabel(each_label);
    ctx.OpFunctionCall(value_type, cas_loop, index, value, base);
    ctx.OpBranch(merge_label);

    ctx.AddLabel(merge_label);
    ctx.OpReturn();
    ctx.OpFunctionEnd();
    return func;
}

// Profile::atomic_subgroup site test: whether a storage atomic's offset is the same in every
// invocation of the workgroup by construction. Accepted: immediates, constant buffer reads,
// storage buffer host bases (push constants, or their constant buffer fallback), the workgroup
// id, and integer add/sub/mul/shift/and/or, width conversions and composite extracts whose
// operands are all accepted. Anything else (phis, the local invocation id, memory loads, ...)
// rejects the site.
bool UniformByConstruction(const IR::Value& offset) {
    std::vector<const IR::Inst*> visited;
    std::vector<IR::Value> pending{offset};
    while (!pending.empty()) {
        const IR::Value value{pending.back()};
        pending.pop_back();
        if (value.IsImmediate()) {
            continue;
        }
        const IR::Inst* const inst{value.InstRecursive()};
        if (std::ranges::find(visited, inst) != visited.end()) {
            continue;
        }
        visited.push_back(inst);
        switch (inst->GetOpcode()) {
        case IR::Opcode::WorkgroupId:
            break;
        case IR::Opcode::GetCbufU8:
        case IR::Opcode::GetCbufS8:
        case IR::Opcode::GetCbufU16:
        case IR::Opcode::GetCbufS16:
        case IR::Opcode::GetCbufU32:
        case IR::Opcode::GetCbufF32:
        case IR::Opcode::GetCbufU32x2:
        case IR::Opcode::StorageBufferBase:
        case IR::Opcode::CompositeExtractU32x2:
        case IR::Opcode::CompositeExtractU32x3:
        case IR::Opcode::CompositeExtractU32x4:
        case IR::Opcode::IAdd32:
        case IR::Opcode::IAdd64:
        case IR::Opcode::ISub32:
        case IR::Opcode::ISub64:
        case IR::Opcode::IMul32:
        case IR::Opcode::ShiftLeftLogical32:
        case IR::Opcode::ShiftLeftLogical64:
        case IR::Opcode::ShiftRightLogical32:
        case IR::Opcode::ShiftRightLogical64:
        case IR::Opcode::ShiftRightArithmetic32:
        case IR::Opcode::ShiftRightArithmetic64:
        case IR::Opcode::BitwiseAnd32:
        case IR::Opcode::BitwiseOr32:
        case IR::Opcode::ConvertU64U32:
        case IR::Opcode::ConvertU32U64:
        case IR::Opcode::ConvertU16U32:
        case IR::Opcode::ConvertU32U16:
        case IR::Opcode::ConvertU8U32:
        case IR::Opcode::ConvertU32U8:
        case IR::Opcode::ConvertS32S8:
        case IR::Opcode::ConvertS32S16:
            for (size_t arg = 0; arg < inst->NumArgs(); ++arg) {
                pending.push_back(inst->Arg(arg));
            }
            break;
        default:
            return false;
        }
    }
    return true;
}

// Shared memory spill (Info::shared_spill_stride): a function of a shared word index (and up to
// two more arguments) that runs access on a pointer to the word, in workgroup memory below the
// split and in this workgroup's slot of the spill buffer above it. Drivers inline it; constant
// indices fold the branch.
template <typename Access>
Id DefineSharedSpillFunction(EmitContext& ctx, const Info& info, Id result_type,
                             std::initializer_list<Id> arg_types, Access&& access) {
    boost::container::static_vector<Id, 3> param_types{ctx.U32[1]};
    param_types.insert(param_types.end(), arg_types.begin(), arg_types.end());
    const Id func_type{ctx.TypeFunction(result_type, std::span<const Id>(param_types))};
    const Id func{ctx.OpFunction(result_type, spv::FunctionControlMask::MaskNone, func_type)};
    const Id index{ctx.OpFunctionParameter(ctx.U32[1])};
    std::array<Id, 2> args{};
    for (size_t i = 1; i < param_types.size(); ++i) {
        args[i - 1] = ctx.OpFunctionParameter(param_types[i]);
    }
    ctx.AddLabel();
    const u32 split_words{info.shared_spill_split / 4};
    const auto buffer_pointer{[&] {
        const Id base{ctx.OpLoad(ctx.U32[1], ctx.shared_spill_base)};
        return ctx.OpAccessChain(ctx.shared_spill_u32, ctx.shared_spill_buffer, ctx.u32_zero_value,
                                 ctx.OpIAdd(ctx.U32[1], base, index));
    }};
    const bool is_void{result_type.value == ctx.void_id.value};
    const auto finish{[&](Id result) {
        if (is_void) {
            ctx.OpReturn();
        } else {
            ctx.OpReturnValue(result);
        }
        ctx.OpFunctionEnd();
        return func;
    }};
    if (split_words == 0) {
        return finish(access(buffer_pointer(), args));
    }
    const Id workgroup_label{ctx.OpLabel()};
    const Id buffer_label{ctx.OpLabel()};
    const Id merge_label{ctx.OpLabel()};
    const Id in_workgroup{ctx.OpULessThan(ctx.U1, index, ctx.Const(split_words))};
    ctx.OpSelectionMerge(merge_label, spv::SelectionControlMask::MaskNone);
    ctx.OpBranchConditional(in_workgroup, workgroup_label, buffer_label);
    ctx.AddLabel(workgroup_label);
    const Id workgroup_result{
        access(ctx.OpAccessChain(ctx.shared_u32, ctx.shared_memory_u32, index), args)};
    ctx.OpBranch(merge_label);
    ctx.AddLabel(buffer_label);
    const Id buffer_result{access(buffer_pointer(), args)};
    ctx.OpBranch(merge_label);
    ctx.AddLabel(merge_label);
    return finish(is_void ? Id{}
                          : ctx.OpPhi(result_type, workgroup_result, workgroup_label,
                                      buffer_result, buffer_label));
}

void DefineSharedSpill(EmitContext& ctx, const Info& info) {
    ctx.AddExtension("SPV_KHR_storage_buffer_storage_class");
    if (!Sirit::ValidId(ctx.workgroup_id)) {
        ctx.workgroup_id = DefineInput(ctx, ctx.U32[3], false, spv::BuiltIn::WorkgroupId);
    }
    ctx.num_workgroups = DefineInput(ctx, ctx.U32[3], false, spv::BuiltIn::NumWorkgroups);

    // The same type as a u32 storage buffer's; DefineSsbos leaves its decorations to this.
    const Id array_type{ctx.TypeRuntimeArray(ctx.U32[1])};
    ctx.Decorate(array_type, spv::Decoration::ArrayStride, 4U);
    ctx.shared_spill_type = ctx.TypeStruct(array_type);
    ctx.Decorate(ctx.shared_spill_type, spv::Decoration::Block);
    ctx.MemberDecorate(ctx.shared_spill_type, 0, spv::Decoration::Offset, 0U);
    const Id buffer_type{ctx.TypePointer(spv::StorageClass::StorageBuffer, ctx.shared_spill_type)};
    ctx.shared_spill_u32 = ctx.TypePointer(spv::StorageClass::StorageBuffer, ctx.U32[1]);
    ctx.shared_spill_buffer =
        ctx.AddGlobalVariable(buffer_type, spv::StorageClass::StorageBuffer);
    ctx.Decorate(ctx.shared_spill_buffer, spv::Decoration::DescriptorSet, 0U);
    ctx.Name(ctx.shared_spill_buffer, "shared_spill");
    ctx.shared_spill_base = ctx.AddGlobalVariable(ctx.private_u32, spv::StorageClass::Private);
    ctx.Name(ctx.shared_spill_base, "shared_spill_base");
    if (ctx.profile.supported_spirv >= 0x00010400) {
        ctx.interfaces.push_back(ctx.shared_spill_buffer);
        ctx.interfaces.push_back(ctx.shared_spill_base);
    }

    const Id word{ctx.U32[1]};
    const Id device_scope{ctx.Const(static_cast<u32>(spv::Scope::Device))};
    const Id zero{ctx.u32_zero_value};
    ctx.shared_spill_load = DefineSharedSpillFunction(
        ctx, info, word, {}, [&](Id pointer, const auto&) { return ctx.OpLoad(word, pointer); });
    ctx.shared_spill_store = DefineSharedSpillFunction(
        ctx, info, ctx.void_id, {word}, [&](Id pointer, const auto& args) {
            ctx.OpStore(pointer, args[0]);
            return Id{};
        });
    ctx.shared_spill_compare_exchange = DefineSharedSpillFunction(
        ctx, info, word, {word, word}, [&](Id pointer, const auto& args) {
            return ctx.OpAtomicCompareExchange(word, pointer, device_scope, zero, zero, args[0],
                                               args[1]);
        });
    using Atomic = Id (Sirit::Module::*)(Id, Id, Id, Id, Id);
    static constexpr std::array<Atomic, static_cast<size_t>(EmitContext::SpillAtomic::Count)>
        atomics{&Sirit::Module::OpAtomicIAdd, &Sirit::Module::OpAtomicSMin,
                &Sirit::Module::OpAtomicUMin, &Sirit::Module::OpAtomicSMax,
                &Sirit::Module::OpAtomicUMax, &Sirit::Module::OpAtomicAnd,
                &Sirit::Module::OpAtomicOr,   &Sirit::Module::OpAtomicXor,
                &Sirit::Module::OpAtomicExchange};
    for (size_t i = 0; i < atomics.size(); ++i) {
        ctx.shared_spill_atomics[i] = DefineSharedSpillFunction(
            ctx, info, word, {word}, [&](Id pointer, const auto& args) {
                return (ctx.*atomics[i])(word, pointer, device_scope, zero, args[0]);
            });
    }
}

template <typename Desc>
std::string NameOf(Stage stage, const Desc& desc, std::string_view prefix) {
    if (desc.count > 1) {
        return fmt::format("{}_{}{}_{:02x}x{}", StageName(stage), prefix, desc.cbuf_index,
                           desc.cbuf_offset, desc.count);
    } else {
        return fmt::format("{}_{}{}_{:02x}", StageName(stage), prefix, desc.cbuf_index,
                           desc.cbuf_offset);
    }
}

Id DescType(EmitContext& ctx, Id sampled_type, Id pointer_type, u32 count) {
    if (count > 1) {
        const Id array_type{ctx.TypeArray(sampled_type, ctx.Const(count))};
        return ctx.TypePointer(spv::StorageClass::UniformConstant, array_type);
    } else {
        return pointer_type;
    }
}
/// Profile::route_loop: storage buffer candidates of the runtime route, in descriptor order. A
/// run is `iterations` repetitions of `period` candidates whose pointers sit in the same constant
/// buffer at offsets growing by a stride (a pointer table) and, for pointers read through a
/// holder, whose holders' indices grow by a step; the route loops over a run instead of emitting
/// each of its candidates. Every other candidate is a run of one iteration.
struct RouteElement {
    u32 cbuf_index;
    u32 cbuf_offset;     ///< Of the first iteration
    u32 stride;          ///< cbuf_offset step per iteration
    u32 indirect_offset; ///< ~0: the pointer is the constant buffer word itself
    u32 holder;          ///< Of the first iteration (indirect)
    u32 holder_step;     ///< Holder index step per iteration (modulo 2^32)
};

struct RouteRun {
    u32 first;
    u32 period;
    u32 iterations;
    std::array<RouteElement, 2> elements;
};

std::vector<RouteRun> PlanRoute(const Profile& profile, const Info& info) {
    const auto& descs{info.storage_buffers_descriptors};
    // EmitContext::DefineConstantBuffers defines the u32x2 view of these constant buffers.
    const bool u32x2_view{
        profile.support_descriptor_aliasing &&
        True((info.used_constant_buffer_types | info.used_indirect_cbuf_types) & IR::Type::U32x2)};
    const auto has_u32x2_view{[&](u32 cbuf_index) {
        return u32x2_view && std::ranges::any_of(info.constant_buffer_descriptors,
                                                 [cbuf_index](const auto& desc) {
                                                     return cbuf_index >= desc.index &&
                                                            cbuf_index < desc.index + desc.count;
                                                 });
    }};
    const u32 count{static_cast<u32>(descs.size())};
    const auto holder_of{[&](u32 index) -> u32 {
        const auto& ssbo{descs[index]};
        if (ssbo.indirect_offset == ~0U) {
            return ~0U;
        }
        // As EmitContext::DefineGlobalMemoryFunctions' base_address finds it.
        const auto holder{std::ranges::find_if(descs, [&ssbo](const auto& desc) {
            return desc.cbuf_index == ssbo.cbuf_index && desc.cbuf_offset == ssbo.cbuf_offset &&
                   desc.indirect_offset == ~0U;
        })};
        return holder == descs.end() ? ~0U : static_cast<u32>(holder - descs.begin());
    }};
    // A pointer this loop can read: a 64-bit constant buffer word at an 8-byte aligned offset,
    // through the u32x2 view (descriptor aliasing); a pointer read through a holder needs one.
    const auto loopable{[&](u32 index) {
        const auto& desc{descs[index]};
        return !desc.paired_range && desc.cbuf_offset % 8 == 0 && has_u32x2_view(desc.cbuf_index) &&
               (desc.indirect_offset == ~0U || holder_of(index) != ~0U);
    }};
    const auto same_kind{[&](u32 a, u32 b) {
        return descs[a].cbuf_index == descs[b].cbuf_index &&
               descs[a].indirect_offset == descs[b].indirect_offset;
    }};
    std::vector<RouteRun> runs;
    u32 index{};
    while (index < count) {
        RouteRun best{.first = index, .period = 1, .iterations = 1, .elements{}};
        for (u32 period = 1; period <= 2; ++period) {
            if (index + 2 * period > count) {
                break;
            }
            RouteRun run{.first = index, .period = period, .iterations = 1, .elements{}};
            bool valid{true};
            for (u32 e = 0; e < period && valid; ++e) {
                const u32 a{index + e};
                const u32 b{index + period + e};
                valid = loopable(a) && loopable(b) && same_kind(a, b) &&
                        descs[b].cbuf_offset > descs[a].cbuf_offset &&
                        (descs[b].cbuf_offset - descs[a].cbuf_offset) % 8 == 0;
                if (valid) {
                    run.elements[e] = RouteElement{
                        .cbuf_index = descs[a].cbuf_index,
                        .cbuf_offset = descs[a].cbuf_offset,
                        .stride = descs[b].cbuf_offset - descs[a].cbuf_offset,
                        .indirect_offset = descs[a].indirect_offset,
                        .holder = holder_of(a),
                        .holder_step = holder_of(b) - holder_of(a),
                    };
                }
            }
            if (!valid) {
                continue;
            }
            // Extend while every candidate of the next iteration is what the run predicts.
            for (u32 j = 1;; ++j) {
                if (index + (j + 1) * period > count) {
                    break;
                }
                bool match{true};
                for (u32 e = 0; e < period && match; ++e) {
                    const RouteElement& element{run.elements[e]};
                    const u32 candidate{index + j * period + e};
                    match = loopable(candidate) &&
                            descs[candidate].cbuf_index == element.cbuf_index &&
                            descs[candidate].indirect_offset == element.indirect_offset &&
                            descs[candidate].cbuf_offset == element.cbuf_offset + j * element.stride &&
                            holder_of(candidate) == element.holder + j * element.holder_step;
                }
                if (!match) {
                    break;
                }
                run.iterations = j + 1;
            }
            // A loop pays for itself from three iterations on; shorter runs stay unrolled.
            if (run.iterations >= 3 &&
                run.iterations * run.period > best.iterations * best.period) {
                best = run;
            }
        }
        runs.push_back(best);
        index += best.iterations * best.period;
    }
    return runs;
}

} // Anonymous namespace

void VectorTypes::Define(Sirit::Module& sirit_ctx, Id base_type, std::string_view name) {
    defs[0] = sirit_ctx.Name(base_type, name);

    std::array<char, 6> def_name;
    for (int i = 1; i < 4; ++i) {
        const std::string_view def_name_view(
            def_name.data(),
            fmt::format_to_n(def_name.data(), def_name.size(), "{}x{}", name, i + 1).size);
        defs[static_cast<size_t>(i)] =
            sirit_ctx.Name(sirit_ctx.TypeVector(base_type, i + 1), def_name_view);
    }
}

EmitContext::EmitContext(const Profile& profile_, const RuntimeInfo& runtime_info_,
                         IR::Program& program, Bindings& bindings)
    : Sirit::Module(profile_.supported_spirv), profile{profile_}, runtime_info{runtime_info_},
      requires_coherent_global_memory{program.info.requires_coherent_global_memory},
      requires_coherent_image_memory{program.info.requires_coherent_image_memory},
      stage{program.stage}, texture_rescaling_index{bindings.texture_scaling_index},
      image_rescaling_index{bindings.image_scaling_index} {
    const bool is_unified{profile.unified_descriptor_binding};
    // Profile::route_loop: runtime-routed global accesses index one storage buffer array.
    storage_arrays = profile.route_loop && is_unified && program.info.native_global_bounds &&
                     program.info.uses_global_memory && profile.support_int64 &&
                     !program.info.storage_buffers_descriptors.empty() &&
                     std::ranges::all_of(program.info.storage_buffers_descriptors,
                                         [](const auto& desc) { return desc.count == 1; });
    program.info.storage_buffers_arrayed = storage_arrays;
    program.info.storage_route_trip_word =
        storage_arrays && std::ranges::any_of(PlanRoute(profile, program.info),
                                              [](const RouteRun& run) { return run.iterations > 1; });
    if (storage_arrays) {
        // The winner's index differs between invocations: NonUniform (DefineGlobalMemoryFunctions).
        AddCapability(spv::Capability::StorageBufferArrayDynamicIndexing);
        AddCapability(spv::Capability::ShaderNonUniform);
        AddCapability(spv::Capability::StorageBufferArrayNonUniformIndexing);
        if (profile.supported_spirv < 0x00010500) {
            AddExtension("SPV_EXT_descriptor_indexing");
        }
    }
    if (program.info.uses_storage_host_bases && is_unified) {
        // Push constant words for the bases, if the pipeline has enough left; else the shader's
        // own pointers (the host then waits for pending pointer words).
        const u32 count{program.info.StorageBaseWords()};
        if (bindings.storage_base + count <= profile.storage_base_slots) {
            storage_bases_first = bindings.storage_base;
            bindings.storage_base += count;
        }
    }
    program.info.storage_bases_first = storage_bases_first;
    u32& uniform_binding{is_unified ? bindings.unified : bindings.uniform_buffer};
    u32& storage_binding{is_unified ? bindings.unified : bindings.storage_buffer};
    u32& texture_binding{is_unified ? bindings.unified : bindings.texture};
    u32& image_binding{is_unified ? bindings.unified : bindings.image};
    AddCapability(spv::Capability::Shader);
    DefineCommonTypes(program.info);
    DefineCommonConstants();
    DefineInterfaces(program);
    DefineMesh(program);
    DefineLocalMemory(program);
    DefineSharedMemory(program);
    DefineSharedMemoryFunctions(program);
    DefineConstantBuffers(program.info, uniform_binding);
    DefineConstantBufferIndirectFunctions(program.info);
    DefineStorageBuffers(program.info, storage_binding);
    DefineSubgroupCasFunctions(program);
    DefineTextureBuffers(program.info, texture_binding);
    DefineImageBuffers(program.info, image_binding);
    DefineTextures(program.info, texture_binding, bindings.texture_scaling_index);
    DefineImages(program.info, image_binding, bindings.image_scaling_index);
    if (shared_spill) {
        // After every guest descriptor, as DescriptorLayoutBuilder::Add lays it out.
        Decorate(shared_spill_buffer, spv::Decoration::Binding, storage_binding++);
    }
    DefineMeshTrace(program.info, storage_binding);
    DefineWriteBoundCheck(program.info, storage_binding);
    DefineCohWitnessRow(program.info);
    DefineAttributeMemAccess(program.info);
    DefineWriteStorageCasLoopFunction(program.info);
    // The push constant block first: the global memory functions read storage buffer bases.
    DefineRescalingInput(program.info);
    DefineGlobalMemoryFunctions(program);
    DefineRenderArea(program.info);
    // BAR.SYNC orders every memory access of the CTA's threads, global ones included, so the
    // workgroup barrier also orders storage buffer (and image) accesses. Without it, a store
    // before the barrier need not be visible to another invocation's atomic after it. Only
    // programs that write storage (images) need it: reads alone see the same values with or
    // without the ordering.
    const Info& info{program.info};
    const auto is_written = [](const auto& desc) { return desc.is_written; };
    if (std::ranges::any_of(info.storage_buffers_descriptors, is_written) ||
        info.stores_global_memory) {
        barrier_extra_semantics |= static_cast<u32>(spv::MemorySemanticsMask::UniformMemory);
    }
    if (std::ranges::any_of(info.image_descriptors, is_written) ||
        std::ranges::any_of(info.image_buffer_descriptors, is_written)) {
        barrier_extra_semantics |= static_cast<u32>(spv::MemorySemanticsMask::ImageMemory);
    }
}

EmitContext::~EmitContext() = default;

Id EmitContext::Def(const IR::Value& value) {
    if (!value.IsImmediate()) {
        return value.InstRecursive()->Definition<Id>();
    }
    switch (value.Type()) {
    case IR::Type::Void:
        // Void instructions are used for optional arguments (e.g. texture offsets)
        // They are not meant to be used in the SPIR-V module
        return Id{};
    case IR::Type::U1:
        return value.U1() ? true_value : false_value;
    case IR::Type::U32:
        return Const(value.U32());
    case IR::Type::U64:
        return Constant(U64, value.U64());
    case IR::Type::F32:
        return Const(value.F32());
    case IR::Type::F64:
        return Constant(F64[1], value.F64());
    default:
        throw NotImplementedException("Immediate type {}", value.Type());
    }
}

Id EmitContext::BitOffset8(const IR::Value& offset) {
    if (offset.IsImmediate()) {
        return Const((offset.U32() % 4) * 8);
    }
    return OpBitwiseAnd(U32[1], OpShiftLeftLogical(U32[1], Def(offset), Const(3u)), Const(24u));
}

Id EmitContext::BitOffset16(const IR::Value& offset) {
    if (offset.IsImmediate()) {
        return Const(((offset.U32() / 2) % 2) * 16);
    }
    return OpBitwiseAnd(U32[1], OpShiftLeftLogical(U32[1], Def(offset), Const(3u)), Const(16u));
}

void EmitContext::InitSharedSpillBase() {
    // Slot of this workgroup: its flat index modulo the slot count in the buffer's header.
    const Id id{OpLoad(U32[3], workgroup_id)};
    const Id count{OpLoad(U32[3], num_workgroups)};
    const auto element{[&](Id vector, u32 i) { return OpCompositeExtract(U32[1], vector, i); }};
    const Id yz{OpIAdd(U32[1], element(id, 1), OpIMul(U32[1], element(count, 1), element(id, 2)))};
    const Id flat{OpIAdd(U32[1], element(id, 0), OpIMul(U32[1], element(count, 0), yz))};
    const Id slots{OpLoad(U32[1], OpAccessChain(shared_spill_u32, shared_spill_buffer,
                                                u32_zero_value, u32_zero_value))};
    const Id slot{OpUMod(U32[1], flat, slots)};
    // Word of shared word index i is base + i, i >= split (wraps around below).
    const u32 offset{SHARED_SPILL_HEADER_BYTES / 4 - shared_spill_split / 4};
    const Id base{OpIAdd(U32[1], OpIMul(U32[1], slot, Const(shared_spill_stride / 4)),
                         Const(offset))};
    OpStore(shared_spill_base, base);
}

Id EmitContext::SharedLoadWord(Id index) {
    if (shared_spill) {
        return OpFunctionCall(U32[1], shared_spill_load, index);
    }
    return OpLoad(U32[1], OpAccessChain(shared_u32, shared_memory_u32, index));
}

void EmitContext::SharedStoreWord(Id index, Id value) {
    if (shared_spill) {
        OpFunctionCall(void_id, shared_spill_store, index, value);
        return;
    }
    OpStore(OpAccessChain(shared_u32, shared_memory_u32, index), value);
}

Id EmitContext::SharedCompareExchangeWord(Id index, Id value, Id comparator) {
    if (shared_spill) {
        return OpFunctionCall(U32[1], shared_spill_compare_exchange, index, value, comparator);
    }
    const Id pointer{OpAccessChain(shared_u32, shared_memory_u32, index)};
    const Id device_scope{Const(static_cast<u32>(spv::Scope::Device))};
    return OpAtomicCompareExchange(U32[1], pointer, device_scope, u32_zero_value, u32_zero_value,
                                   value, comparator);
}

void EmitContext::DefineCommonTypes(const Info& info) {
    void_id = TypeVoid();

    U1 = Name(TypeBool(), "u1");

    F32.Define(*this, TypeFloat(32), "f32");
    U32.Define(*this, TypeInt(32, false), "u32");
    S32.Define(*this, TypeInt(32, true), "s32");

    private_u32 = Name(TypePointer(spv::StorageClass::Private, U32[1]), "private_u32");

    input_f32 = Name(TypePointer(spv::StorageClass::Input, F32[1]), "input_f32");
    input_u32 = Name(TypePointer(spv::StorageClass::Input, U32[1]), "input_u32");
    input_s32 = Name(TypePointer(spv::StorageClass::Input, TypeInt(32, true)), "input_s32");

    output_f32 = Name(TypePointer(spv::StorageClass::Output, F32[1]), "output_f32");
    output_u32 = Name(TypePointer(spv::StorageClass::Output, U32[1]), "output_u32");

    if (info.uses_int8 && profile.support_int8) {
        AddCapability(spv::Capability::Int8);
        U8 = Name(TypeInt(8, false), "u8");
        S8 = Name(TypeInt(8, true), "s8");
    }
    if (info.uses_int16 && profile.support_int16) {
        AddCapability(spv::Capability::Int16);
        U16 = Name(TypeInt(16, false), "u16");
        S16 = Name(TypeInt(16, true), "s16");
    }
    if (info.uses_int64 && profile.support_int64) {
        AddCapability(spv::Capability::Int64);
        U64 = Name(TypeInt(64, false), "u64");
    }
    if (info.uses_fp16) {
        AddCapability(spv::Capability::Float16);
        F16.Define(*this, TypeFloat(16), "f16");
    }
    if (info.uses_fp64) {
        AddCapability(spv::Capability::Float64);
        F64.Define(*this, TypeFloat(64), "f64");
    }
}

void EmitContext::DefineCommonConstants() {
    true_value = ConstantTrue(U1);
    false_value = ConstantFalse(U1);
    u32_zero_value = Const(0U);
    f32_zero_value = Const(0.0f);
}

void EmitContext::DefineInterfaces(const IR::Program& program) {
    DefineInputs(program);
    DefineOutputs(program);
}

void EmitContext::DefineLocalMemory(const IR::Program& program) {
    if (program.local_memory_size == 0) {
        return;
    }
    // One spare word past the end: EmitLoadLocal/EmitWriteLocal clamp their index to it.
    local_memory_words = Common::DivCeil(program.local_memory_size, 4U);
    const Id element_type{TypeStruct(U32[1])};
    const Id type{TypeArray(element_type, Const(local_memory_words + 1))};
    const Id pointer{TypePointer(spv::StorageClass::Private, type)};
    local_memory = AddGlobalVariable(pointer, spv::StorageClass::Private);
    if (profile.supported_spirv >= 0x00010400) {
        interfaces.push_back(local_memory);
    }
}

void EmitContext::DefineSharedMemory(const IR::Program& program) {
    shared_spill = program.shared_memory_size != 0 && program.info.shared_spill_stride != 0;
    uses_explicit_workgroup_layout =
        !shared_spill && profile.support_explicit_workgroup_layout &&
        (!program.info.uses_int8 || profile.support_workgroup_layout_8bit_access) &&
        (!program.info.uses_int16 || profile.support_workgroup_layout_16bit_access);
    if (program.shared_memory_size == 0) {
        return;
    }
    const auto make{[&](Id element_type, u32 element_size) {
        const u32 num_elements{Common::DivCeil(program.shared_memory_size, element_size)};
        const Id array_type{TypeArray(element_type, Const(num_elements))};
        Decorate(array_type, spv::Decoration::ArrayStride, element_size);

        const Id struct_type{TypeStruct(array_type)};
        MemberDecorate(struct_type, 0U, spv::Decoration::Offset, 0U);
        Decorate(struct_type, spv::Decoration::Block);

        const Id pointer{TypePointer(spv::StorageClass::Workgroup, struct_type)};
        const Id element_pointer{TypePointer(spv::StorageClass::Workgroup, element_type)};
        const Id variable{AddGlobalVariable(pointer, spv::StorageClass::Workgroup)};
        Decorate(variable, spv::Decoration::Aliased);
        interfaces.push_back(variable);

        return std::make_tuple(variable, element_pointer, pointer);
    }};
    if (uses_explicit_workgroup_layout) {
        AddExtension("SPV_KHR_workgroup_memory_explicit_layout");
        AddCapability(spv::Capability::WorkgroupMemoryExplicitLayoutKHR);
        if (program.info.uses_int8 && profile.support_int8) {
            AddCapability(spv::Capability::WorkgroupMemoryExplicitLayout8BitAccessKHR);
            std::tie(shared_memory_u8, shared_u8, std::ignore) = make(U8, 1);
        }
        if (program.info.uses_int16 && profile.support_int16) {
            AddCapability(spv::Capability::WorkgroupMemoryExplicitLayout16BitAccessKHR);
            std::tie(shared_memory_u16, shared_u16, std::ignore) = make(U16, 2);
        }
        if (program.info.uses_int64 && profile.support_int64) {
            std::tie(shared_memory_u64, shared_u64, std::ignore) = make(U64, 8);
        }
        std::tie(shared_memory_u32, shared_u32, shared_memory_u32_type) = make(U32[1], 4);
        std::tie(shared_memory_u32x2, shared_u32x2, std::ignore) = make(U32[2], 8);
        std::tie(shared_memory_u32x4, shared_u32x4, std::ignore) = make(U32[4], 16);
        return;
    }
    // With the spill, only the bytes below the split are workgroup memory.
    const u32 workgroup_bytes{shared_spill ? program.info.shared_spill_split
                                           : program.shared_memory_size};
    shared_u32 = TypePointer(spv::StorageClass::Workgroup, U32[1]);
    if (workgroup_bytes != 0) {
        const u32 num_elements{Common::DivCeil(workgroup_bytes, 4U)};
        const Id type{TypeArray(U32[1], Const(num_elements))};
        shared_memory_u32_type = TypePointer(spv::StorageClass::Workgroup, type);
        shared_memory_u32 =
            AddGlobalVariable(shared_memory_u32_type, spv::StorageClass::Workgroup);
        interfaces.push_back(shared_memory_u32);
    }
    if (shared_spill) {
        shared_spill_split = program.info.shared_spill_split;
        shared_spill_stride = program.info.shared_spill_stride;
        DefineSharedSpill(*this, program.info);
    }

    const Id func_type{TypeFunction(void_id, U32[1], U32[1])};
    const auto make_function{[&](u32 mask, u32 size) {
        const Id loop_header{OpLabel()};
        const Id continue_block{OpLabel()};
        const Id merge_block{OpLabel()};

        const Id func{OpFunction(void_id, spv::FunctionControlMask::MaskNone, func_type)};
        const Id offset{OpFunctionParameter(U32[1])};
        const Id insert_value{OpFunctionParameter(U32[1])};
        AddLabel();
        OpBranch(loop_header);

        AddLabel(loop_header);
        const Id word_offset{OpShiftRightArithmetic(U32[1], offset, Const(2U))};
        const Id shift_offset{OpShiftLeftLogical(U32[1], offset, Const(3U))};
        const Id bit_offset{OpBitwiseAnd(U32[1], shift_offset, Const(mask))};
        const Id count{Const(size)};
        OpLoopMerge(merge_block, continue_block, spv::LoopControlMask::MaskNone);
        OpBranch(continue_block);

        AddLabel(continue_block);
        const Id old_value{SharedLoadWord(word_offset)};
        const Id new_value{OpBitFieldInsert(U32[1], old_value, insert_value, bit_offset, count)};
        const Id atomic_res{SharedCompareExchangeWord(word_offset, new_value, old_value)};
        const Id success{OpIEqual(U1, atomic_res, old_value)};
        OpBranchConditional(success, merge_block, loop_header);

        AddLabel(merge_block);
        OpReturn();
        OpFunctionEnd();
        return func;
    }};
    if (program.info.uses_int8) {
        shared_store_u8_func = make_function(24, 8);
    }
    if (program.info.uses_int16) {
        shared_store_u16_func = make_function(16, 16);
    }
}

void EmitContext::DefineSharedMemoryFunctions(const IR::Program& program) {
    if (program.info.uses_shared_increment) {
        increment_cas_shared = CasLoop(*this, Operation::Increment, shared_memory_u32_type,
                                       shared_u32, U32[1], U32[1], spv::Scope::Workgroup);
    }
    if (program.info.uses_shared_decrement) {
        decrement_cas_shared = CasLoop(*this, Operation::Decrement, shared_memory_u32_type,
                                       shared_u32, U32[1], U32[1], spv::Scope::Workgroup);
    }
}

void EmitContext::DefineAttributeMemAccess(const Info& info) {
    const auto make_load{[&] {
        // Inputs are arrays of vertices in these stages (DefineInput), and EmitGetAttributeIndexed
        // passes the vertex.
        const bool is_array{stage == Stage::TessellationControl ||
                            stage == Stage::TessellationEval || stage == Stage::Geometry};
        const Id end_block{OpLabel()};
        const Id default_label{OpLabel()};

        const Id func_type_load{is_array ? TypeFunction(F32[1], U32[1], U32[1])
                                         : TypeFunction(F32[1], U32[1])};
        const Id func{OpFunction(F32[1], spv::FunctionControlMask::MaskNone, func_type_load)};
        const Id offset{OpFunctionParameter(U32[1])};
        const Id vertex{is_array ? OpFunctionParameter(U32[1]) : Id{}};

        AddLabel();
        const Id base_index{OpShiftRightArithmetic(U32[1], offset, Const(2U))};
        const Id masked_index{OpBitwiseAnd(U32[1], base_index, Const(3U))};
        const Id compare_index{OpShiftRightArithmetic(U32[1], base_index, Const(2U))};
        std::vector<Sirit::Literal> literals;
        std::vector<Id> labels;
        if (info.loads.AnyComponent(IR::Attribute::PositionX)) {
            literals.push_back(static_cast<u32>(IR::Attribute::PositionX) >> 2);
            labels.push_back(OpLabel());
        }
        const u32 base_attribute_value = static_cast<u32>(IR::Attribute::Generic0X) >> 2;
        for (u32 index = 0; index < static_cast<u32>(IR::NUM_GENERICS); ++index) {
            if (!info.loads.Generic(index)) {
                continue;
            }
            literals.push_back(base_attribute_value + index);
            labels.push_back(OpLabel());
        }
        OpSelectionMerge(end_block, spv::SelectionControlMask::MaskNone);
        OpSwitch(compare_index, default_label, literals, labels);
        AddLabel(default_label);
        OpReturnValue(Const(0.0f));
        size_t label_index{0};
        if (info.loads.AnyComponent(IR::Attribute::PositionX)) {
            AddLabel(labels[label_index]);
            const Id pointer{[&]() {
                if (need_input_position_indirect) {
                    if (is_array)
                        return OpAccessChain(input_f32, input_position, vertex, u32_zero_value,
                                             masked_index);
                    else
                        return OpAccessChain(input_f32, input_position, u32_zero_value,
                                             masked_index);
                } else {
                    if (is_array)
                        return OpAccessChain(input_f32, input_position, vertex, masked_index);
                    else
                        return OpAccessChain(input_f32, input_position, masked_index);
                }
            }()};
            const Id result{OpLoad(F32[1], pointer)};
            OpReturnValue(result);
            ++label_index;
        }
        for (size_t index = 0; index < IR::NUM_GENERICS; ++index) {
            if (!info.loads.Generic(index)) {
                continue;
            }
            AddLabel(labels[label_index]);
            const auto& generic{input_generics.at(index)};
            const Id generic_id{generic.id};
            if (!ValidId(generic_id)) {
                // Missing generics read (0,0,0,1), just like the direct attribute path.
                const Id is_w{OpIEqual(U1, masked_index, Const(3U))};
                OpReturnValue(OpSelect(F32[1], is_w, Const(1.0f), Const(0.0f)));
                ++label_index;
                continue;
            }
            const Id pointer{
                is_array ? OpAccessChain(generic.pointer_type, generic_id, vertex, masked_index)
                         : OpAccessChain(generic.pointer_type, generic_id, masked_index)};
            const Id value{OpLoad(generic.component_type, pointer)};
            const Id result{[this, generic, value]() {
                switch (generic.load_op) {
                case InputGenericLoadOp::Bitcast:
                    return OpBitcast(F32[1], value);
                case InputGenericLoadOp::SToF:
                    return OpConvertSToF(F32[1], value);
                case InputGenericLoadOp::UToF:
                    return OpConvertUToF(F32[1], value);
                default:
                    return value;
                };
            }()};
            OpReturnValue(result);
            ++label_index;
        }
        AddLabel(end_block);
        OpUnreachable();
        OpFunctionEnd();
        return func;
    }};
    const auto make_store{[&] {
        // Tessellation control outputs are arrays of vertices and would need the invocation
        // index, but an indexed store there is refused when translated (AST).
        const Id end_block{OpLabel()};
        const Id default_label{OpLabel()};

        const Id func_type_store{TypeFunction(void_id, U32[1], F32[1])};
        const Id func{OpFunction(void_id, spv::FunctionControlMask::MaskNone, func_type_store)};
        const Id offset{OpFunctionParameter(U32[1])};
        const Id store_value{OpFunctionParameter(F32[1])};
        AddLabel();
        const Id base_index{OpShiftRightArithmetic(U32[1], offset, Const(2U))};
        const Id masked_index{OpBitwiseAnd(U32[1], base_index, Const(3U))};
        const Id compare_index{OpShiftRightArithmetic(U32[1], base_index, Const(2U))};
        // An indexed store addresses only the outputs the header lists, and only those still
        // declared. Outputs stored directly are declared and stored as such.
        const bool indexed_position{info.indexed_stores.AnyComponent(IR::Attribute::PositionX) &&
                                    info.stores.AnyComponent(IR::Attribute::PositionX)};
        const auto indexed_generic{[&](size_t index) {
            return info.indexed_stores.Generic(index) && info.stores.Generic(index);
        }};
        const bool indexed_clip_distances{info.indexed_stores.ClipDistances() &&
                                          info.stores.ClipDistances()};
        std::vector<Sirit::Literal> literals;
        std::vector<Id> labels;
        const bool indexed_point_size{info.indexed_stores[IR::Attribute::PointSize] &&
                                      info.stores[IR::Attribute::PointSize]};
        if (indexed_point_size) {
            literals.push_back(static_cast<u32>(IR::Attribute::PointSize) >> 2);
            labels.push_back(OpLabel());
        }
        if (indexed_position) {
            literals.push_back(static_cast<u32>(IR::Attribute::PositionX) >> 2);
            labels.push_back(OpLabel());
        }
        const u32 base_attribute_value = static_cast<u32>(IR::Attribute::Generic0X) >> 2;
        for (size_t index = 0; index < IR::NUM_GENERICS; ++index) {
            if (!indexed_generic(index)) {
                continue;
            }
            literals.push_back(base_attribute_value + static_cast<u32>(index));
            labels.push_back(OpLabel());
        }
        if (indexed_clip_distances) {
            if (profile.max_user_clip_distances >= 4) {
                literals.push_back(static_cast<u32>(IR::Attribute::ClipDistance0) >> 2);
                labels.push_back(OpLabel());
            }
            if (profile.max_user_clip_distances >= 8) {
                literals.push_back(static_cast<u32>(IR::Attribute::ClipDistance4) >> 2);
                labels.push_back(OpLabel());
            }
        }
        OpSelectionMerge(end_block, spv::SelectionControlMask::MaskNone);
        OpSwitch(compare_index, default_label, literals, labels);
        AddLabel(default_label);
        OpReturn();
        size_t label_index{0};
        if (indexed_point_size) {
            // PointSize is the last component of the system vector at 0x60. Do not write it
            // for a different component that happens to select the same switch case.
            AddLabel(labels[label_index++]);
            const Id write{OpLabel()};
            const Id done{OpLabel()};
            const Id is_w{OpIEqual(U1, masked_index, Const(3U))};
            OpSelectionMerge(done, spv::SelectionControlMask::MaskNone);
            OpBranchConditional(is_w, write, done);
            AddLabel(write);
            OpStore(output_point_size, store_value);
            OpBranch(done);
            AddLabel(done);
            OpReturn();
        }
        if (indexed_position) {
            AddLabel(labels[label_index]);
            const Id pointer{OpAccessChain(output_f32, output_position, masked_index)};
            OpStore(pointer, store_value);
            OpReturn();
            ++label_index;
        }
        for (size_t index = 0; index < IR::NUM_GENERICS; ++index) {
            if (!indexed_generic(index)) {
                continue;
            }
            if (output_generics[index][0].num_components != 4) {
                throw NotImplementedException("Physical stores and transform feedbacks");
            }
            AddLabel(labels[label_index]);
            const Id generic_id{output_generics[index][0].id};
            const Id pointer{OpAccessChain(output_f32, generic_id, masked_index)};
            OpStore(pointer, store_value);
            OpReturn();
            ++label_index;
        }
        if (indexed_clip_distances) {
            if (profile.max_user_clip_distances >= 4) {
                AddLabel(labels[label_index]);
                const Id pointer{OpAccessChain(output_f32, clip_distances, masked_index)};
                OpStore(pointer, store_value);
                OpReturn();
                ++label_index;
            }
            if (profile.max_user_clip_distances >= 8) {
                AddLabel(labels[label_index]);
                const Id fixed_index{OpIAdd(U32[1], masked_index, Const(4U))};
                const Id pointer{OpAccessChain(output_f32, clip_distances, fixed_index)};
                OpStore(pointer, store_value);
                OpReturn();
                ++label_index;
            }
        }
        AddLabel(end_block);
        OpUnreachable();
        OpFunctionEnd();
        return func;
    }};
    if (info.loads_indexed_attributes) {
        indexed_load_func = make_load();
    }
    if (info.stores_indexed_attributes) {
        indexed_store_func = make_store();
    }
}

void EmitContext::DefineWriteStorageCasLoopFunction(const Info& info) {
    // Must match the conditions in EmitWriteStorage{U,S}{8,16}: the CAS loop is also used when
    // storage buffer 8/16-bit access or descriptor aliasing is unavailable (e.g. Qualcomm).
    const bool direct_int8{profile.support_int8 && profile.support_storage_buffer_8bit &&
                           profile.support_descriptor_aliasing};
    const bool direct_int16{profile.support_int16 && profile.support_storage_buffer_16bit &&
                            profile.support_descriptor_aliasing};
    if ((direct_int8 || !info.uses_int8) && (direct_int16 || !info.uses_int16)) {
        return;
    }

    AddCapability(spv::Capability::VariablePointersStorageBuffer);

    const Id ptr_type{TypePointer(spv::StorageClass::StorageBuffer, U32[1])};
    const Id func_type{TypeFunction(void_id, ptr_type, U32[1], U32[1], U32[1])};
    const Id func{OpFunction(void_id, spv::FunctionControlMask::MaskNone, func_type)};
    const Id pointer{OpFunctionParameter(ptr_type)};
    const Id value{OpFunctionParameter(U32[1])};
    const Id bit_offset{OpFunctionParameter(U32[1])};
    const Id bit_count{OpFunctionParameter(U32[1])};

    AddLabel();
    const Id scope_device{Const(1u)};
    const Id ordering_relaxed{u32_zero_value};
    const Id body_label{OpLabel()};
    const Id continue_label{OpLabel()};
    const Id endloop_label{OpLabel()};
    const Id beginloop_label{OpLabel()};
    OpBranch(beginloop_label);

    AddLabel(beginloop_label);
    OpLoopMerge(endloop_label, continue_label, spv::LoopControlMask::MaskNone);
    OpBranch(body_label);

    AddLabel(body_label);
    const Id expected_value{OpLoad(U32[1], pointer)};
    const Id desired_value{OpBitFieldInsert(U32[1], expected_value, value, bit_offset, bit_count)};
    const Id actual_value{OpAtomicCompareExchange(U32[1], pointer, scope_device, ordering_relaxed,
                                                  ordering_relaxed, desired_value, expected_value)};
    const Id store_successful{OpIEqual(U1, expected_value, actual_value)};
    OpBranchConditional(store_successful, endloop_label, continue_label);

    AddLabel(endloop_label);
    OpReturn();

    AddLabel(continue_label);
    OpBranch(beginloop_label);

    OpFunctionEnd();

    write_storage_cas_loop_func = func;
}

/// Defines the functions that route global memory accesses and atomics to the storage buffer
/// holding the address at run time.
void EmitContext::DefineGlobalMemoryFunctions(const IR::Program& program) {
    const Info& info{program.info};
    if (!info.uses_global_memory || !profile.support_int64) {
        return;
    }
    using DefPtr = Id StorageDefinitions::*;
    const Id zero{u32_zero_value};
    const std::vector<RouteRun> route{
        storage_arrays && info.native_global_bounds ? PlanRoute(profile, info) : std::vector<RouteRun>{}};
    // EDEN_NX2_COH_WITNESS: the body being defined stores or does an atomic (else it loads)
    bool routed_write{};
    const auto define_body{[&](DefPtr ssbo_member, Id addr, Id element_pointer, u32 shift,
                               auto&& callback) {
        AddLabel();
        const size_t num_buffers{info.storage_buffers_descriptors.size()};
        const u64 ssbo_align_mask{~(profile.min_ssbo_alignment - 1U)};
        const auto base_address{[&](size_t index) {
            const auto& ssbo{info.storage_buffers_descriptors[index]};
            const Id words{EmitGetCbufU32x2(*this, IR::Value{ssbo.cbuf_index},
                                           IR::Value{ssbo.cbuf_offset})};
            if (ssbo.indirect_offset == ~0U) {
                return OpBitwiseAnd(U64, OpBitcast(U64, words), Constant(U64, ssbo_align_mask));
            }
            // The pointer is read through the buffer bound for the constant buffer pointer.
            const auto holder{std::ranges::find_if(
                info.storage_buffers_descriptors, [&ssbo](const auto& desc) {
                    return desc.cbuf_index == ssbo.cbuf_index &&
                           desc.cbuf_offset == ssbo.cbuf_offset && desc.indirect_offset == ~0U;
                })};
            if (holder == info.storage_buffers_descriptors.end()) {
                return Constant(U64, ~u64{0});
            }
            const size_t holder_index{static_cast<size_t>(
                std::distance(info.storage_buffers_descriptors.begin(), holder))};
            const Id holder_low{OpCompositeExtract(U32[1], words, 0U)};
            // The holder's buffer starts at its host base (StorageBufferBase), else at its own
            // pointer aligned down.
            const Id holder_offset{
                storage_bases_first != ~0U
                    ? OpISub(U32[1], holder_low, StorageBufferHostBase(holder_index))
                    : OpBitwiseAnd(U32[1], holder_low,
                                   Const(static_cast<u32>(profile.min_ssbo_alignment - 1)))};
            const Id byte{OpIAdd(U32[1], holder_offset, Const(ssbo.indirect_offset))};
            const Id word_index{OpShiftRightLogical(U32[1], byte, Const(2U))};
            const Id storage{StorageBuffer(holder_index, &StorageDefinitions::U32)};
            const auto load_word{[&](Id word) {
                return OpLoad(U32[1], OpAccessChain(storage_types.U32.element, storage, zero, word));
            }};
            const Id pointer_words{OpCompositeConstruct(
                U32[2], load_word(word_index), load_word(OpIAdd(U32[1], word_index, Const(1U))))};
            return OpBitwiseAnd(U64, OpBitcast(U64, pointer_words), Constant(U64, ssbo_align_mask));
        }};
        const auto access{[&](size_t index, Id ssbo_addr, Id cond) {
            const Id then_label{OpLabel()};
            const Id else_label{OpLabel()};
            OpSelectionMerge(else_label, spv::SelectionControlMask::MaskNone);
            OpBranchConditional(cond, then_label, else_label);
            AddLabel(then_label);
            const Id ssbo_id{StorageBuffer(index, ssbo_member)};
            // With host bases the buffer starts where the host bound it, which may be before the
            // pointer the shader picked it by (StorageBufferBase).
            const Id ssbo_offset{
                storage_bases_first != ~0U
                    ? OpISub(U32[1], OpUConvert(U32[1], addr), StorageBufferHostBase(index))
                    : OpUConvert(U32[1], OpISub(U64, addr, ssbo_addr))};
            const Id ssbo_index{OpShiftRightLogical(U32[1], ssbo_offset, Const(shift))};
            const Id ssbo_pointer{OpAccessChain(element_pointer, ssbo_id, zero, ssbo_index)};
            // EDEN_NX2_COH_WITNESS: the routed access, in the buffer it picked
            WitnessRouted(static_cast<u32>(index), Id{}, ssbo_offset, 1U << shift, routed_write);
            callback(ssbo_pointer, ssbo_id, ssbo_index);
            AddLabel(else_label);
        }};
        // Upstream 9b48ab45ae: a constant buffer pointer and the pointers loaded from it
        // (StorageBufferDescriptor::paired_range) take an address only when their bound range
        // covers every byte of the access, the constant buffer pointer first, so an address it
        // still covers is not taken by a loaded pointer or by any other buffer. They are left out
        // of the nearest-base choice below: a nearer short binding read the paired buffer's
        // records as zeros (Ocarina of Time's near foliage thinned out).
        if (std::ranges::any_of(info.storage_buffers_descriptors,
                                [](const auto& desc) { return desc.paired_range; })) {
            const bool host_bases{storage_bases_first != ~0U};
            const Id width{Constant(U64, u64{1} << shift)};
            const auto try_paired{[&](bool loaded) {
                for (size_t index = 0; index < num_buffers; ++index) {
                    const auto& ssbo{info.storage_buffers_descriptors[index]};
                    if (!ssbo.paired_range || (ssbo.indirect_offset != ~0U) != loaded) {
                        continue;
                    }
                    const Id base{base_address(index)};
                    // The bound byte length: OpArrayLength's element count of the U32 view, times 4
                    // (an OpIAdd stand-in, rewritten after assembly: PatchArrayLengths).
                    const Id elements{
                        OpIAdd(U32[1], StorageBuffer(index, &StorageDefinitions::U32), zero)};
                    array_length_ids.push_back(elements.value);
                    const Id bytes{OpIMul(U64, OpUConvert(U64, elements),
                                          Constant(U64, u64{sizeof(u32)}))};
                    // addr below base wraps the subtract past the u32 range: no match.
                    const Id distance{OpISub(U64, addr, base)};
                    const Id fits{
                        OpULessThanEqual(U1, distance, Constant(U64, u64{0xFFFF'FFFFU}))};
                    // Where access() indexes the binding from.
                    const Id offset{
                        host_bases ? OpUConvert(U64, OpISub(U32[1], OpUConvert(U32[1], addr),
                                                            StorageBufferHostBase(index)))
                                   : distance};
                    const Id wide_enough{OpUGreaterThanEqual(U1, bytes, width)};
                    const Id limit{OpSelect(U64, wide_enough, OpISub(U64, bytes, width),
                                            Constant(U64, u64{0}))};
                    const Id in_binding{OpULessThanEqual(U1, offset, limit)};
                    access(index, base,
                           OpLogicalAnd(U1, wide_enough, OpLogicalAnd(U1, fits, in_binding)));
                }
            }};
            try_paired(false);
            try_paired(true);
        }
        if (info.native_global_bounds && storage_arrays) {
            // Profile::route_loop: the choice below as data. Function variables hold the best
            // candidate so far (the first wins ties: strictly closer replaces it); pointer table
            // runs loop (PlanRoute); every pointer is read where the access is, as below. Then
            // one access through the storage buffer array at the winner, none on a miss.
            const bool host_bases{storage_bases_first != ~0U};
            const Id function_u64{TypePointer(spv::StorageClass::Function, U64)};
            const Id function_u32{TypePointer(spv::StorageClass::Function, U32[1])};
            const Id best_distance{AddLocalVariable(function_u64, spv::StorageClass::Function)};
            const Id best_index{AddLocalVariable(function_u32, spv::StorageClass::Function)};
            const Id best_base{host_bases ? Id{}
                                          : AddLocalVariable(function_u64,
                                                             spv::StorageClass::Function)};
            const Id counter{AddLocalVariable(function_u32, spv::StorageClass::Function)};
            OpStore(best_distance, Constant(U64, ~u64{0}));
            OpStore(best_index, Const(~0U));
            if (!host_bases) {
                OpStore(best_base, Constant(U64, u64{0}));
            }
            const Id mask{Constant(U64, ssbo_align_mask)};
            const auto consider{[&](Id index, Id base) {
                const Id distance{OpISub(U64, addr, base)};
                const Id current{OpLoad(U64, best_distance)};
                const Id better{OpLogicalAnd(U1, OpUGreaterThanEqual(U1, addr, base),
                                             OpULessThan(U1, distance, current))};
                OpStore(best_distance, OpSelect(U64, better, distance, current));
                OpStore(best_index, OpSelect(U32[1], better, index, OpLoad(U32[1], best_index)));
                if (!host_bases) {
                    OpStore(best_base, OpSelect(U64, better, base, OpLoad(U64, best_base)));
                }
            }};
            // A trip count Metal cannot see: + the zero push constant word after the host bases
            // (Info::StorageBaseWords), else Apple's compiler unrolls the loop.
            // Info::storage_route_trip_word: the same plan has loops.
            const Id trip_zero{host_bases && info.storage_route_trip_word
                                   ? StorageBufferHostBase(num_buffers)
                                   : Id{}};
            const auto affine{[&](Id j, u32 step, u32 start) {
                return OpIAdd(U32[1], OpIMul(U32[1], j, Const(step)), Const(start));
            }};
            for (const RouteRun& run : route) {
                if (run.iterations == 1) {
                    if (!info.storage_buffers_descriptors[run.first].paired_range) {
                        consider(Const(run.first), base_address(run.first));
                    }
                    continue;
                }
                // min(): a wrong word can only shorten the walk, never index past the run.
                const Id trip{host_bases
                                  ? OpUMin(U32[1], OpIAdd(U32[1], Const(run.iterations), trip_zero),
                                           Const(run.iterations))
                                  : Const(run.iterations)};
                const Id header_label{OpLabel()};
                const Id body_label{OpLabel()};
                const Id continue_label{OpLabel()};
                const Id merge_label{OpLabel()};
                OpStore(counter, zero);
                OpBranch(header_label);
                AddLabel(header_label);
                const Id j{OpLoad(U32[1], counter)};
                const Id more{OpULessThan(U1, j, trip)};
                OpLoopMerge(merge_label, continue_label, spv::LoopControlMask::DontUnroll);
                OpBranchConditional(more, body_label, merge_label);
                AddLabel(body_label);
                for (u32 e = 0; e < run.period; ++e) {
                    const RouteElement& element{run.elements[e]};
                    // The pointer word: GetCbuf's u32x2 view at the element's offset this time.
                    const Id word_index{affine(j, element.stride / 8, element.cbuf_offset / 8)};
                    const Id words{OpLoad(
                        U32[2], OpAccessChain(uniform_types.U32x2,
                                              cbufs[element.cbuf_index].U32x2, zero, word_index))};
                    Id base;
                    if (element.indirect_offset == ~0U) {
                        base = OpBitwiseAnd(U64, OpBitcast(U64, words), mask);
                    } else {
                        // As base_address: the pointer stored in the holder's buffer.
                        const Id holder{affine(j, element.holder_step, element.holder)};
                        const Id holder_low{OpCompositeExtract(U32[1], words, 0U)};
                        const Id holder_offset{
                            host_bases ? OpISub(U32[1], holder_low, StorageBufferHostBase(holder))
                                       : OpBitwiseAnd(U32[1], holder_low,
                                                      Const(static_cast<u32>(
                                                          profile.min_ssbo_alignment - 1)))};
                        const Id byte{OpIAdd(U32[1], holder_offset, Const(element.indirect_offset))};
                        const Id word{OpShiftRightLogical(U32[1], byte, Const(2U))};
                        const Id storage{OpAccessChain(ssbo_element_pointers.U32, ssbo_arrays.U32,
                                                       holder)};
                        const auto load_word{[&](Id index) {
                            return OpLoad(U32[1], OpAccessChain(storage_types.U32.element, storage,
                                                                zero, index));
                        }};
                        const Id pointer_words{OpCompositeConstruct(
                            U32[2], load_word(word), load_word(OpIAdd(U32[1], word, Const(1U))))};
                        base = OpBitwiseAnd(U64, OpBitcast(U64, pointer_words), mask);
                    }
                    consider(affine(j, run.period, run.first + e), base);
                }
                OpBranch(continue_label);
                AddLabel(continue_label);
                OpStore(counter, OpIAdd(U32[1], j, Const(1U)));
                OpBranch(header_label);
                AddLabel(merge_label);
            }
            const Id index{OpLoad(U32[1], best_index)};
            Decorate(index, spv::Decoration::NonUniform);
            const Id hit{OpINotEqual(U1, index, Const(~0U))};
            const Id then_label{OpLabel()};
            const Id else_label{OpLabel()};
            OpSelectionMerge(else_label, spv::SelectionControlMask::MaskNone);
            OpBranchConditional(hit, then_label, else_label);
            AddLabel(then_label);
            const Id ssbo_id{
                OpAccessChain(ssbo_element_pointers.*ssbo_member, ssbo_arrays.*ssbo_member, index)};
            Decorate(ssbo_id, spv::Decoration::NonUniform);
            const Id ssbo_offset{
                host_bases ? OpISub(U32[1], OpUConvert(U32[1], addr), StorageBufferHostBase(index))
                           : OpUConvert(U32[1], OpISub(U64, addr, OpLoad(U64, best_base)))};
            const Id ssbo_index{OpShiftRightLogical(U32[1], ssbo_offset, Const(shift))};
            const Id pointer{OpAccessChain(element_pointer, ssbo_id, zero, ssbo_index)};
            Decorate(pointer, spv::Decoration::NonUniform);
            WitnessRouted(0, index, ssbo_offset, 1U << shift, routed_write); // EDEN_NX2_COH_WITNESS
            callback(pointer, ssbo_id, ssbo_index);
            AddLabel(else_label);
            return;
        }
        if (info.native_global_bounds) {
            // Native pointers carry no NVN size word. The address belongs to the candidate buffer
            // whose base is the closest one at or below it (bounds come from the binding).
            std::vector<Id> bases(num_buffers);
            Id best_index{Const(~0U)};
            Id best_distance{Constant(U64, ~u64{0})};
            for (size_t index = 0; index < num_buffers; ++index) {
                if (info.storage_buffers_descriptors[index].paired_range) {
                    continue;
                }
                bases[index] = base_address(index);
                const Id distance{OpISub(U64, addr, bases[index])};
                const Id better{OpLogicalAnd(U1, OpUGreaterThanEqual(U1, addr, bases[index]),
                                             OpULessThan(U1, distance, best_distance))};
                best_distance = OpSelect(U64, better, distance, best_distance);
                best_index = OpSelect(U32[1], better, Const(static_cast<u32>(index)), best_index);
            }
            for (size_t index = 0; index < num_buffers; ++index) {
                if (info.storage_buffers_descriptors[index].paired_range) {
                    continue;
                }
                access(index, bases[index],
                       OpIEqual(U1, best_index, Const(static_cast<u32>(index))));
            }
            return;
        }
        for (size_t index = 0; index < num_buffers; ++index) {
            if (info.storage_buffers_descriptors[index].paired_range ||
                !UsesNvnStorageDescriptor(info, info.storage_buffers_descriptors[index])) {
                continue;
            }
            const auto& ssbo{info.storage_buffers_descriptors[index]};
            const Id ssbo_addr{base_address(index)};
            const Id size{EmitGetCbufU32(*this, IR::Value{ssbo.cbuf_index},
                                       IR::Value{ssbo.cbuf_offset + 8})};
            const Id ssbo_size{OpUConvert(U64, size)};
            const Id ssbo_end{OpIAdd(U64, ssbo_addr, ssbo_size)};
            const Id cond{OpLogicalAnd(U1, OpUGreaterThanEqual(U1, addr, ssbo_addr),
                                       OpULessThan(U1, addr, ssbo_end))};
            access(index, ssbo_addr, cond);
        }
    }};
    const auto define_load{[&](DefPtr ssbo_member, Id element_pointer, Id type, u32 shift) {
        const Id function_type{TypeFunction(type, U64)};
        const Id func_id{OpFunction(type, spv::FunctionControlMask::MaskNone, function_type)};
        const Id addr{OpFunctionParameter(U64)};
        if (!profile.support_descriptor_aliasing && shift > 2) {
            AddLabel();
            std::array<Id, 4> words;
            const u32 count = 1U << (shift - 2);
            for (u32 i = 0; i < count; ++i) {
                const Id word_address{OpIAdd(U64, addr, Constant(U64, i * sizeof(u32)))};
                words[i] = OpFunctionCall(U32[1], load_global_func_u32, word_address);
            }
            OpReturnValue(OpCompositeConstruct(type, std::span{words}.first(count)));
            OpFunctionEnd();
            return func_id;
        }
        routed_write = false;
        define_body(ssbo_member, addr, element_pointer, shift,
                    [&](Id ssbo_pointer, Id, Id) { OpReturnValue(OpLoad(type, ssbo_pointer)); });
        OpReturnValue(ConstantNull(type));
        OpFunctionEnd();
        return func_id;
    }};
    const auto define_write{[&](DefPtr ssbo_member, Id element_pointer, Id type, u32 shift) {
        const Id function_type{TypeFunction(void_id, U64, type)};
        const Id func_id{OpFunction(void_id, spv::FunctionControlMask::MaskNone, function_type)};
        const Id addr{OpFunctionParameter(U64)};
        const Id data{OpFunctionParameter(type)};
        if (!profile.support_descriptor_aliasing && shift > 2) {
            AddLabel();
            const u32 count = 1U << (shift - 2);
            for (u32 i = 0; i < count; ++i) {
                const Id word_address{OpIAdd(U64, addr, Constant(U64, i * sizeof(u32)))};
                const Id word{OpCompositeExtract(U32[1], data, i)};
                OpFunctionCall(void_id, write_global_func_u32, word_address, word);
            }
            OpReturn();
            OpFunctionEnd();
            return func_id;
        }
        routed_write = true;
        define_body(ssbo_member, addr, element_pointer, shift, [&](Id ssbo_pointer, Id, Id) {
            OpStore(ssbo_pointer, data);
            OpReturn();
        });
        OpReturn();
        OpFunctionEnd();
        return func_id;
    }};
    const auto define{
        [&](DefPtr ssbo_member, const StorageTypeDefinition& type_def, Id type, size_t size) {
            const Id element_type{type_def.element};
            const u32 shift{static_cast<u32>(std::countr_zero(size))};
            const Id load_func{define_load(ssbo_member, element_type, type, shift)};
            const Id write_func{define_write(ssbo_member, element_type, type, shift)};
            return std::make_pair(load_func, write_func);
        }};
    std::tie(load_global_func_u32, write_global_func_u32) =
        define(&StorageDefinitions::U32, storage_types.U32, U32[1], sizeof(u32));
    std::tie(load_global_func_u32x2, write_global_func_u32x2) =
        define(&StorageDefinitions::U32x2, storage_types.U32x2, U32[2], sizeof(u32[2]));
    std::tie(load_global_func_u32x4, write_global_func_u32x4) =
        define(&StorageDefinitions::U32x4, storage_types.U32x4, U32[4], sizeof(u32[4]));

    if (!std::ranges::any_of(info.storage_buffers_descriptors, [&](const auto& descriptor) {
            return info.native_global_bounds || descriptor.paired_range ||
                   UsesNvnStorageDescriptor(info, descriptor);
        })) {
        return;
    }
    // Atomics the storage buffer pass could not track: the same routing, with the operation on
    // the routed word. INC and DEC go through their storage buffer CAS loops; F32 add is native
    // where the buffer has a float view (Profile::native_f32_add), else its CAS loop.
    using enum GlobalAtomic;
    const auto kind_of = [](IR::Opcode opcode) -> std::optional<GlobalAtomic> {
        switch (opcode) {
        case IR::Opcode::GlobalAtomicIAdd32:
            return IAdd;
        case IR::Opcode::GlobalAtomicSMin32:
            return SMin;
        case IR::Opcode::GlobalAtomicUMin32:
            return UMin;
        case IR::Opcode::GlobalAtomicSMax32:
            return SMax;
        case IR::Opcode::GlobalAtomicUMax32:
            return UMax;
        case IR::Opcode::GlobalAtomicInc32:
            return Inc;
        case IR::Opcode::GlobalAtomicDec32:
            return Dec;
        case IR::Opcode::GlobalAtomicAnd32:
            return And;
        case IR::Opcode::GlobalAtomicOr32:
            return Or;
        case IR::Opcode::GlobalAtomicXor32:
            return Xor;
        case IR::Opcode::GlobalAtomicExchange32:
            return Exchange;
        case IR::Opcode::GlobalAtomicAddF32:
            return AddF32;
        default:
            return std::nullopt;
        }
    };
    std::array<bool, static_cast<size_t>(Count)> used{};
    for (const IR::Block* const block : program.blocks) {
        for (const IR::Inst& inst : block->Instructions()) {
            if (const auto kind = kind_of(inst.GetOpcode())) {
                used[static_cast<size_t>(*kind)] = true;
            }
        }
    }
    for (size_t index = 0; index < used.size(); ++index) {
        if (!used[index]) {
            continue;
        }
        const auto kind = static_cast<GlobalAtomic>(index);
        const bool native_add{kind == AddF32 && native_f32_add};
        const Id type{kind == AddF32 ? F32[1] : U32[1]};
        const Id function{OpFunction(type, spv::FunctionControlMask::MaskNone,
                                     TypeFunction(type, U64, type))};
        global_atomic_funcs[index] = function;
        const Id address{OpFunctionParameter(U64)};
        const Id value{OpFunctionParameter(type)};
        const Id scope{Const(static_cast<u32>(spv::Scope::Device))};
        routed_write = true;
        define_body(native_add ? &StorageDefinitions::F32 : &StorageDefinitions::U32, address,
                    native_add ? storage_types.F32.element : storage_types.U32.element, 2,
                    [&](Id pointer, Id ssbo, Id word) {
                        const auto atomic = [&](Id (Sirit::Module::*op)(Id, Id, Id, Id, Id)) {
                            return (this->*op)(U32[1], pointer, scope, u32_zero_value, value);
                        };
                        switch (kind) {
                        case IAdd:
                            OpReturnValue(atomic(&Sirit::Module::OpAtomicIAdd));
                            break;
                        case SMin:
                            OpReturnValue(atomic(&Sirit::Module::OpAtomicSMin));
                            break;
                        case UMin:
                            OpReturnValue(atomic(&Sirit::Module::OpAtomicUMin));
                            break;
                        case SMax:
                            OpReturnValue(atomic(&Sirit::Module::OpAtomicSMax));
                            break;
                        case UMax:
                            OpReturnValue(atomic(&Sirit::Module::OpAtomicUMax));
                            break;
                        case And:
                            OpReturnValue(atomic(&Sirit::Module::OpAtomicAnd));
                            break;
                        case Or:
                            OpReturnValue(atomic(&Sirit::Module::OpAtomicOr));
                            break;
                        case Xor:
                            OpReturnValue(atomic(&Sirit::Module::OpAtomicXor));
                            break;
                        case Exchange:
                            OpReturnValue(atomic(&Sirit::Module::OpAtomicExchange));
                            break;
                        case Inc:
                            OpReturnValue(
                                OpFunctionCall(U32[1], increment_cas_ssbo, word, value, ssbo));
                            break;
                        case Dec:
                            OpReturnValue(
                                OpFunctionCall(U32[1], decrement_cas_ssbo, word, value, ssbo));
                            break;
                        case AddF32:
                            if (native_add) {
                                // As EmitStorageAtomicAddF32: OpAtomicFMinEXT stands in for
                                // OpAtomicFAddEXT, which RewriteOpcodes puts in after assembly.
                                const Id result{
                                    OpAtomicFMin(F32[1], pointer, scope, u32_zero_value, value)};
                                opcode_rewrites.emplace_back(result.value,
                                                             spv::Op::OpAtomicFAddEXT);
                                OpReturnValue(result);
                            } else {
                                OpReturnValue(
                                    OpFunctionCall(F32[1], f32_add_cas, word, value, ssbo));
                            }
                            break;
                        case Count:
                            break;
                        }
                    });
        OpReturnValue(kind == AddF32 ? f32_zero_value : u32_zero_value);
        OpFunctionEnd();
    }
    if (std::ranges::any_of(program.blocks, [](const IR::Block* block) {
            return std::ranges::any_of(block->Instructions(), [](const IR::Inst& inst) {
                return inst.GetOpcode() == IR::Opcode::GlobalAtomicCompareExchange32;
            });
        })) {
        const Id function_type{TypeFunction(U32[1], U64, U32[1], U32[1])};
        atomic_cas_global_func_u32 =
            OpFunction(U32[1], spv::FunctionControlMask::MaskNone, function_type);
        const Id address{OpFunctionParameter(U64)};
        const Id comparator{OpFunctionParameter(U32[1])};
        const Id value{OpFunctionParameter(U32[1])};
        const Id scope{Const(static_cast<u32>(spv::Scope::Device))};
        routed_write = true;
        define_body(&StorageDefinitions::U32, address, storage_types.U32.element, 2,
                    [&](Id pointer, Id, Id) {
                        OpReturnValue(OpAtomicCompareExchange(U32[1], pointer, scope,
                                                              u32_zero_value, u32_zero_value,
                                                              value, comparator));
                    });
        // No buffer matched: report success so a guest CAS retry loop cannot spin forever.
        OpReturnValue(comparator);
        OpFunctionEnd();
    }
}

Id EmitContext::StorageBufferHostBase(size_t index) {
    const Id pointer_type{TypePointer(spv::StorageClass::PushConstant, U32[1])};
    const Id pointer{OpAccessChain(pointer_type, rescaling_push_constants,
                                   Const(storage_bases_member_index),
                                   Const(static_cast<u32>(index)))};
    return OpLoad(U32[1], pointer);
}

Id EmitContext::StorageBufferHostBase(Id index) {
    const Id pointer_type{TypePointer(spv::StorageClass::PushConstant, U32[1])};
    const Id pointer{OpAccessChain(pointer_type, rescaling_push_constants,
                                   Const(storage_bases_member_index), index)};
    return OpLoad(U32[1], pointer);
}

Id EmitContext::StorageBuffer(size_t index, Id StorageDefinitions::*member) {
    if (!storage_arrays) {
        return ssbos[index].*member;
    }
    return OpAccessChain(ssbo_element_pointers.*member, ssbo_arrays.*member,
                         Const(static_cast<u32>(index)));
}

void EmitContext::DefineRescalingInput(const Info& info) {
    if (!info.uses_rescaling_uniform && storage_bases_first == ~0U) {
        return;
    }
    if (profile.unified_descriptor_binding) {
        DefineRescalingInputPushConstant(info);
    } else {
        DefineRescalingInputUniformConstant();
    }
}

void EmitContext::DefineRescalingInputPushConstant(const Info& info) {
    // One push constant block per entry point: the storage buffer host bases join the rescaling
    // words, and the render area too when the stage reads no rescaling words (both sit at 0).
    const bool rescaling{info.uses_rescaling_uniform};
    const bool render_area{info.uses_render_area && !rescaling};
    boost::container::static_vector<Id, 5> members{};
    u32 member_index{0};
    // u32 arrays of the same length are one type: ArrayStride may be decorated only once.
    boost::container::static_vector<u32, 7> strided{};
    const auto u32_array{[&](u32 count) {
        const Id type{TypeArray(U32[1], Const(count))};
        if (std::ranges::find(strided, type.value) == strided.end()) {
            Decorate(type, spv::Decoration::ArrayStride, 4u);
            strided.push_back(type.value);
        }
        return type;
    }};
    if (rescaling) {
        rescaling_textures_type = u32_array(4u);
        members.push_back(rescaling_textures_type);
        rescaling_textures_member_index = member_index++;

        rescaling_images_type = u32_array(NUM_IMAGE_SCALING_WORDS);
        members.push_back(rescaling_images_type);
        rescaling_images_member_index = member_index++;

        if (stage != Stage::Compute) {
            members.push_back(F32[1]);
            rescaling_downfactor_member_index = member_index++;
        }
    }
    if (render_area) {
        members.push_back(F32[4]);
        render_are_member_index = member_index++;
    }
    if (storage_bases_first != ~0U) {
        const u32 count{info.StorageBaseWords()};
        const Id storage_bases_type{u32_array(count)};
        members.push_back(storage_bases_type);
        storage_bases_member_index = member_index++;
    }
    const Id push_constant_struct{TypeStruct(std::span(members.data(), members.size()))};
    Decorate(push_constant_struct, spv::Decoration::Block);
    Name(push_constant_struct, "ResolutionInfo");

    if (rescaling) {
        MemberDecorate(push_constant_struct, rescaling_textures_member_index,
                       spv::Decoration::Offset,
                       static_cast<u32>(offsetof(RescalingLayout, rescaling_textures)));
        MemberName(push_constant_struct, rescaling_textures_member_index, "rescaling_textures");

        MemberDecorate(push_constant_struct, rescaling_images_member_index,
                       spv::Decoration::Offset,
                       static_cast<u32>(offsetof(RescalingLayout, rescaling_images)));
        MemberName(push_constant_struct, rescaling_images_member_index, "rescaling_images");

        if (stage != Stage::Compute) {
            MemberDecorate(push_constant_struct, rescaling_downfactor_member_index,
                           spv::Decoration::Offset,
                           static_cast<u32>(offsetof(RescalingLayout, down_factor)));
            MemberName(push_constant_struct, rescaling_downfactor_member_index, "down_factor");
        }
    }
    if (render_area) {
        MemberDecorate(push_constant_struct, render_are_member_index, spv::Decoration::Offset,
                       RENDERAREA_LAYOUT_OFFSET);
        MemberName(push_constant_struct, render_are_member_index, "render_area");
    }
    if (storage_bases_first != ~0U) {
        MemberDecorate(push_constant_struct, storage_bases_member_index, spv::Decoration::Offset,
                       STORAGE_BASES_OFFSET + storage_bases_first * 4);
        MemberName(push_constant_struct, storage_bases_member_index, "storage_bases");
    }
    const Id pointer_type{TypePointer(spv::StorageClass::PushConstant, push_constant_struct)};
    rescaling_push_constants = AddGlobalVariable(pointer_type, spv::StorageClass::PushConstant);
    Name(rescaling_push_constants, "rescaling_push_constants");
    if (render_area) {
        render_area_push_constant = rescaling_push_constants;
        render_area_merged = true;
    }

    if (profile.supported_spirv >= 0x00010400) {
        interfaces.push_back(rescaling_push_constants);
    }
}

void EmitContext::DefineRescalingInputUniformConstant() {
    const Id pointer_type{TypePointer(spv::StorageClass::UniformConstant, F32[4])};
    rescaling_uniform_constant =
        AddGlobalVariable(pointer_type, spv::StorageClass::UniformConstant);
    Decorate(rescaling_uniform_constant, spv::Decoration::Location, 0u);

    if (profile.supported_spirv >= 0x00010400) {
        interfaces.push_back(rescaling_uniform_constant);
    }
}

void EmitContext::DefineRenderArea(const Info& info) {
    if (!info.uses_render_area || render_area_merged) {
        return;
    }

    if (profile.unified_descriptor_binding) {
        boost::container::static_vector<Id, 1> members{};
        u32 member_index{0};

        members.push_back(F32[4]);
        render_are_member_index = member_index++;

        const Id push_constant_struct{TypeStruct(std::span(members.data(), members.size()))};
        Decorate(push_constant_struct, spv::Decoration::Block);
        Name(push_constant_struct, "RenderAreaInfo");

        MemberDecorate(push_constant_struct, render_are_member_index, spv::Decoration::Offset, 0);
        MemberName(push_constant_struct, render_are_member_index, "render_area");

        const Id pointer_type{TypePointer(spv::StorageClass::PushConstant, push_constant_struct)};
        render_area_push_constant =
            AddGlobalVariable(pointer_type, spv::StorageClass::PushConstant);
        Name(render_area_push_constant, "render_area_push_constants");

        if (profile.supported_spirv >= 0x00010400) {
            interfaces.push_back(render_area_push_constant);
        }
    }
}

void EmitContext::DefineConstantBuffers(const Info& info, u32& binding) {
    if (info.constant_buffer_descriptors.empty()) {
        return;
    }
    if (!profile.support_descriptor_aliasing) {
        DefineConstBuffers(*this, info, &UniformDefinitions::U32x4, binding, U32[4], 'u',
                           sizeof(u32[4]));
        for (const ConstantBufferDescriptor& desc : info.constant_buffer_descriptors) {
            binding += desc.count;
        }
        return;
    }
    IR::Type types{info.used_constant_buffer_types | info.used_indirect_cbuf_types};
    if (True(types & IR::Type::U8)) {
        if (profile.support_int8 && profile.support_uniform_and_storage_buffer_8bit) {
            DefineConstBuffers(*this, info, &UniformDefinitions::U8, binding, U8, 'u', sizeof(u8));
            DefineConstBuffers(*this, info, &UniformDefinitions::S8, binding, S8, 's', sizeof(s8));
        } else {
            types |= IR::Type::U32;
        }
    }
    if (True(types & IR::Type::U16)) {
        if (profile.support_int16 && profile.support_uniform_and_storage_buffer_16bit) {
            DefineConstBuffers(*this, info, &UniformDefinitions::U16, binding, U16, 'u',
                               sizeof(u16));
            DefineConstBuffers(*this, info, &UniformDefinitions::S16, binding, S16, 's',
                               sizeof(s16));
        } else {
            types |= IR::Type::U32;
        }
    }
    if (True(types & IR::Type::U32)) {
        DefineConstBuffers(*this, info, &UniformDefinitions::U32, binding, U32[1], 'u',
                           sizeof(u32));
    }
    if (True(types & IR::Type::F32)) {
        DefineConstBuffers(*this, info, &UniformDefinitions::F32, binding, F32[1], 'f',
                           sizeof(f32));
    }
    if (True(types & IR::Type::U32x2)) {
        DefineConstBuffers(*this, info, &UniformDefinitions::U32x2, binding, U32[2], 'u',
                           sizeof(u32[2]));
    }
    binding += static_cast<u32>(info.constant_buffer_descriptors.size());
}

void EmitContext::DefineConstantBufferIndirectFunctions(const Info& info) {
    if (!info.uses_cbuf_indirect) {
        return;
    }
    const auto make_accessor{[&](Id buffer_type, Id UniformDefinitions::*member_ptr) {
        const Id func_type{TypeFunction(buffer_type, U32[1], U32[1])};
        const Id func{OpFunction(buffer_type, spv::FunctionControlMask::MaskNone, func_type)};
        const Id binding{OpFunctionParameter(U32[1])};
        const Id offset{OpFunctionParameter(U32[1])};

        AddLabel();

        const Id merge_label{OpLabel()};
        const Id uniform_type{uniform_types.*member_ptr};

        std::array<Id, Info::MAX_INDIRECT_CBUFS> buf_labels;
        std::array<Sirit::Literal, Info::MAX_INDIRECT_CBUFS> buf_literals;
        for (u32 i = 0; i < Info::MAX_INDIRECT_CBUFS; i++) {
            buf_labels[i] = OpLabel();
            buf_literals[i] = Sirit::Literal{i};
        }
        OpSelectionMerge(merge_label, spv::SelectionControlMask::MaskNone);
        OpSwitch(binding, buf_labels[0], buf_literals, buf_labels);
        for (u32 i = 0; i < Info::MAX_INDIRECT_CBUFS; i++) {
            AddLabel(buf_labels[i]);
            const Id cbuf{cbufs[i].*member_ptr};
            const Id access_chain{OpAccessChain(uniform_type, cbuf, u32_zero_value, offset)};
            const Id result{OpLoad(buffer_type, access_chain)};
            OpReturnValue(result);
        }
        AddLabel(merge_label);
        OpUnreachable();
        OpFunctionEnd();
        return func;
    }};
    IR::Type types{info.used_indirect_cbuf_types};
    bool supports_aliasing = profile.support_descriptor_aliasing;
    if (supports_aliasing && True(types & IR::Type::U8)) {
        if (profile.support_int8 && profile.support_uniform_and_storage_buffer_8bit) {
            load_const_func_u8 = make_accessor(U8, &UniformDefinitions::U8);
        } else {
            types |= IR::Type::U32;
        }
    }
    if (supports_aliasing && True(types & IR::Type::U16)) {
        if (profile.support_int16 && profile.support_uniform_and_storage_buffer_16bit) {
            load_const_func_u16 = make_accessor(U16, &UniformDefinitions::U16);
        } else {
            types |= IR::Type::U32;
        }
    }
    if (supports_aliasing && True(types & IR::Type::F32)) {
        load_const_func_f32 = make_accessor(F32[1], &UniformDefinitions::F32);
    }
    if (supports_aliasing && True(types & IR::Type::U32)) {
        load_const_func_u32 = make_accessor(U32[1], &UniformDefinitions::U32);
    }
    if (supports_aliasing && True(types & IR::Type::U32x2)) {
        load_const_func_u32x2 = make_accessor(U32[2], &UniformDefinitions::U32x2);
    }
    if (!supports_aliasing || True(types & IR::Type::U32x4)) {
        load_const_func_u32x4 = make_accessor(U32[4], &UniformDefinitions::U32x4);
    }
}

void EmitContext::DefineStorageBuffers(const Info& info, u32& binding) {
    if (info.storage_buffers_descriptors.empty()) {
        return;
    }
    AddExtension("SPV_KHR_storage_buffer_storage_class");

    IR::Type used_types{profile.support_descriptor_aliasing ? info.used_storage_buffer_types
                                                            : IR::Type::U32};
    used_types |= IR::Type::U32;
    // Profile::native_f32_add: OpAtomicFAddEXT needs a float view of the buffer (aliasing the u32
    // one). The CAS loop stays only for the subgroup wrapper (compute).
    native_f32_add = info.uses_atomic_f32_add && profile.native_f32_add &&
                     profile.support_descriptor_aliasing;
    const bool f32_add_loop{info.uses_atomic_f32_add &&
                            (!native_f32_add ||
                             (profile.atomic_subgroup && stage == Stage::Compute))};
    if (native_f32_add) {
        used_types |= IR::Type::F32;
        AddCapability(spv::Capability::AtomicFloat32AddEXT);
        AddExtension("SPV_EXT_shader_atomic_float_add");
    }
    if (profile.support_int8 && profile.support_storage_buffer_8bit &&
        True(used_types & IR::Type::U8)) {
        DefineSsbos(*this, storage_types.U8, &StorageDefinitions::U8, info, binding, U8,
                    sizeof(u8));
        DefineSsbos(*this, storage_types.S8, &StorageDefinitions::S8, info, binding, S8,
                    sizeof(u8));
    }
    if (profile.support_int16 && profile.support_storage_buffer_16bit &&
        True(used_types & IR::Type::U16)) {
        DefineSsbos(*this, storage_types.U16, &StorageDefinitions::U16, info, binding, U16,
                    sizeof(u16));
        DefineSsbos(*this, storage_types.S16, &StorageDefinitions::S16, info, binding, S16,
                    sizeof(u16));
    }
    if (True(used_types & IR::Type::U32)) {
        DefineSsbos(*this, storage_types.U32, &StorageDefinitions::U32, info, binding, U32[1],
                    sizeof(u32));
    }
    if (True(used_types & IR::Type::F32)) {
        DefineSsbos(*this, storage_types.F32, &StorageDefinitions::F32, info, binding, F32[1],
                    sizeof(f32));
    }
    if (True(used_types & IR::Type::U64)) {
        DefineSsbos(*this, storage_types.U64, &StorageDefinitions::U64, info, binding, U64,
                    sizeof(u64));
    }
    if (True(used_types & IR::Type::U32x2)) {
        DefineSsbos(*this, storage_types.U32x2, &StorageDefinitions::U32x2, info, binding, U32[2],
                    sizeof(u32[2]));
    }
    if (True(used_types & IR::Type::U32x4)) {
        DefineSsbos(*this, storage_types.U32x4, &StorageDefinitions::U32x4, info, binding, U32[4],
                    sizeof(u32[4]));
    }
    for (const StorageBufferDescriptor& desc : info.storage_buffers_descriptors) {
        binding += desc.count;
    }
    const bool needs_function{
        info.uses_global_increment || info.uses_global_decrement || f32_add_loop ||
        info.uses_atomic_f16x2_add || info.uses_atomic_f16x2_min || info.uses_atomic_f16x2_max ||
        info.uses_atomic_f32x2_add || info.uses_atomic_f32x2_min || info.uses_atomic_f32x2_max};
    if (needs_function) {
        AddCapability(spv::Capability::VariablePointersStorageBuffer);
    }
    if (info.uses_global_increment) {
        increment_cas_ssbo = CasLoop(*this, Operation::Increment, storage_types.U32.array,
                                     storage_types.U32.element, U32[1], U32[1], spv::Scope::Device);
    }
    if (info.uses_global_decrement) {
        decrement_cas_ssbo = CasLoop(*this, Operation::Decrement, storage_types.U32.array,
                                     storage_types.U32.element, U32[1], U32[1], spv::Scope::Device);
    }
    if (f32_add_loop) {
        f32_add_cas = CasLoop(*this, Operation::FPAdd, storage_types.U32.array,
                              storage_types.U32.element, F32[1], U32[1], spv::Scope::Device);
    }
    // f16x2: the word is loaded and compared as u32 and bitcast to half2 for the operation.
    if (info.uses_atomic_f16x2_add) {
        f16x2_add_cas = CasLoop(*this, Operation::FPAdd, storage_types.U32.array,
                                storage_types.U32.element, F16[2], U32[1], spv::Scope::Device);
    }
    if (info.uses_atomic_f16x2_min) {
        f16x2_min_cas = CasLoop(*this, Operation::FPMin, storage_types.U32.array,
                                storage_types.U32.element, F16[2], U32[1], spv::Scope::Device);
    }
    if (info.uses_atomic_f16x2_max) {
        f16x2_max_cas = CasLoop(*this, Operation::FPMax, storage_types.U32.array,
                                storage_types.U32.element, F16[2], U32[1], spv::Scope::Device);
    }
    if (info.uses_atomic_f32x2_add) {
        f32x2_add_cas = CasLoop(*this, Operation::FPAdd, storage_types.U32.array,
                                storage_types.U32.element, F32[2], F32[2], spv::Scope::Device);
    }
    if (info.uses_atomic_f32x2_min) {
        f32x2_min_cas = CasLoop(*this, Operation::FPMin, storage_types.U32.array,
                                storage_types.U32.element, F32[2], F32[2], spv::Scope::Device);
    }
    if (info.uses_atomic_f32x2_max) {
        f32x2_max_cas = CasLoop(*this, Operation::FPMax, storage_types.U32.array,
                                storage_types.U32.element, F32[2], F32[2], spv::Scope::Device);
    }
}

void EmitContext::DefineSubgroupCasFunctions(const IR::Program& program) {
    // The fold reads every lane id below max_subgroup_size from a 128-bit ballot.
    if (!profile.atomic_subgroup || stage != Stage::Compute || profile.max_subgroup_size == 0 ||
        profile.max_subgroup_size > 128) {
        return;
    }
    // f32 add only (the f16x2 and f32x2 atomics stay on the plain loop), at sites every thread
    // executes (blocks outside any If or Loop of the syntax list) whose word index is uniform by
    // construction; the wrapper's run-time vote still falls back to the loop. Without such a
    // site the module is as with the switch off.
    if (!Sirit::ValidId(f32_add_cas)) {
        return;
    }
    // After a Return or Unreachable inside an If or Loop, some threads may have left: later
    // blocks outside any If or Loop no longer run on every thread.
    std::vector<const IR::Block*> top_level;
    int depth{};
    bool after_divergent_exit{};
    for (const IR::AbstractSyntaxNode& node : program.syntax_list) {
        switch (node.type) {
        case IR::AbstractSyntaxNode::Type::Block:
            if (depth == 0 && !after_divergent_exit) {
                top_level.push_back(node.data.block);
            }
            break;
        case IR::AbstractSyntaxNode::Type::If:
        case IR::AbstractSyntaxNode::Type::Loop:
            ++depth;
            break;
        case IR::AbstractSyntaxNode::Type::EndIf:
        case IR::AbstractSyntaxNode::Type::Repeat:
            --depth;
            break;
        case IR::AbstractSyntaxNode::Type::Return:
        case IR::AbstractSyntaxNode::Type::Unreachable:
            after_divergent_exit |= depth > 0;
            break;
        default:
            break;
        }
    }
    ASSERT(depth == 0);
    for (const IR::Block* const block : program.blocks) {
        const bool every_thread{std::ranges::find(top_level, block) != top_level.end()};
        for (const IR::Inst& inst : block->Instructions()) {
            if (inst.GetOpcode() != IR::Opcode::StorageAtomicAddF32 || inst.HasUses()) {
                continue;
            }
            const bool uniform{UniformByConstruction(inst.Arg(1))};
            if (every_thread && uniform) {
                subgroup_cas_sites.push_back(&inst);
                continue;
            }
            ++atomic_subgroup_rejected;
            atomic_subgroup_rejected_depth += every_thread ? 0 : 1;
            atomic_subgroup_rejected_uniform += uniform ? 0 : 1;
        }
    }
    if (subgroup_cas_sites.empty()) {
        return;
    }
    AddCapability(spv::Capability::GroupNonUniform);
    AddCapability(spv::Capability::GroupNonUniformVote);
    AddCapability(spv::Capability::GroupNonUniformBallot);
    AddCapability(spv::Capability::GroupNonUniformShuffle);
    subgroup_cas.emplace_back(f32_add_cas.value,
                              SubgroupCasFunction(*this, Operation::FPAdd, f32_add_cas,
                                                  storage_types.U32.array,
                                                  storage_types.U32.element, F32[1]));
}

void EmitContext::DefineTextureBuffers(const Info& info, u32& binding) {
    if (info.texture_buffer_descriptors.empty()) {
        return;
    }
    const spv::ImageFormat format{spv::ImageFormat::Unknown};
    image_buffer_type = TypeImage(F32[1], spv::Dim::Buffer, 0U, false, false, 1, format);

    const Id type{TypePointer(spv::StorageClass::UniformConstant, image_buffer_type)};
    texture_buffers.reserve(info.texture_buffer_descriptors.size());
    for (const TextureBufferDescriptor& desc : info.texture_buffer_descriptors) {
        if (desc.count != 1) {
            throw NotImplementedException("Array of texture buffers");
        }
        const Id id{AddGlobalVariable(type, spv::StorageClass::UniformConstant)};
        Decorate(id, spv::Decoration::Binding, binding);
        Decorate(id, spv::Decoration::DescriptorSet, 0U);
        Name(id, NameOf(stage, desc, "texbuf"));
        texture_buffers.push_back({
            .id = id,
            .count = desc.count,
        });
        if (profile.supported_spirv >= 0x00010400) {
            interfaces.push_back(id);
        }
        ++binding;
    }
}

void EmitContext::DefineImageBuffers(const Info& info, u32& binding) {
    image_buffers.reserve(info.image_buffer_descriptors.size());
    for (const ImageBufferDescriptor& desc : info.image_buffer_descriptors) {
        const spv::ImageFormat format{GetImageFormat(desc.format)};
        const StorageSampled sampled{StorageSampledOf(desc.format, desc.is_integer)};
        const Id sampled_type{StorageSampledType(*this, sampled)};
        const Id image_type{
            TypeImage(sampled_type, spv::Dim::Buffer, false, false, false, 2, format)};
        // The declared type needs these whether or not an instruction still uses it.
        AddCapability(spv::Capability::ImageBuffer);
        if (NeedsExtendedFormats(format)) {
            AddCapability(spv::Capability::StorageImageExtendedFormats);
        }
        const Id pointer_type{TypePointer(spv::StorageClass::UniformConstant, image_type)};
        const Id id{AddGlobalVariable(pointer_type, spv::StorageClass::UniformConstant)};
        Decorate(id, spv::Decoration::Binding, binding);
        Decorate(id, spv::Decoration::DescriptorSet, 0U);
        Name(id, NameOf(stage, desc, "imgbuf"));
        if (info.requires_coherent_image_memory) {
            Decorate(id, spv::Decoration::Coherent);
        }
        image_buffers.push_back({
            .id = id,
            .image_type = image_type,
            .pointer_type = pointer_type,
            .count = desc.count,
            .is_integer = sampled != StorageSampled::Float,
            .is_signed = sampled == StorageSampled::Signed,
        });
        if (profile.supported_spirv >= 0x00010400) {
            interfaces.push_back(id);
        }
        ++binding;
    }
}

void EmitContext::DefineTextures(const Info& info, u32& binding, u32& scaling_index) {
    textures.reserve(info.texture_descriptors.size());
    for (const TextureDescriptor& desc : info.texture_descriptors) {
        const Id image_type{ImageType(*this, desc)};
        // Declared from the descriptor: dead code elimination may have removed every
        // instruction that samples it, and the info pass sets uses_sampled_1d from those.
        if (Is1D(desc.type)) {
            AddCapability(spv::Capability::Sampled1D);
        }
        const Id sampled_type{TypeSampledImage(image_type)};
        const Id pointer_type{TypePointer(spv::StorageClass::UniformConstant, sampled_type)};
        const Id desc_type{DescType(*this, sampled_type, pointer_type, desc.count)};
        const Id id{AddGlobalVariable(desc_type, spv::StorageClass::UniformConstant)};
        Decorate(id, spv::Decoration::Binding, binding);
        Decorate(id, spv::Decoration::DescriptorSet, 0U);
        Name(id, NameOf(stage, desc, "tex"));
        textures.push_back({
            .id = id,
            .sampled_type = sampled_type,
            .pointer_type = pointer_type,
            .image_type = image_type,
            .count = desc.count,
            .is_multisample = desc.is_multisample,
            .is_integer = desc.is_integer,
        });
        if (profile.supported_spirv >= 0x00010400) {
            interfaces.push_back(id);
        }
        ++binding;
        ++scaling_index;
    }
    if (info.uses_atomic_image_u32) {
        image_u32 = TypePointer(spv::StorageClass::Image, U32[1]);
    }
}

void EmitContext::DefineImages(const Info& info, u32& binding, u32& scaling_index) {
    images.reserve(info.image_descriptors.size());
    for (const ImageDescriptor& desc : info.image_descriptors) {
        const StorageSampled sampled{StorageSampledOf(desc.format, desc.is_integer)};
        const Id sampled_type{StorageSampledType(*this, sampled)};
        const Id image_type{ImageType(*this, desc, sampled_type)};
        if (NeedsExtendedFormats(GetImageFormat(desc.format))) {
            AddCapability(spv::Capability::StorageImageExtendedFormats);
        }
        if (Is1D(desc.type)) {
            AddCapability(spv::Capability::Image1D);
        }
        const Id pointer_type{TypePointer(spv::StorageClass::UniformConstant, image_type)};
        const Id id{AddGlobalVariable(pointer_type, spv::StorageClass::UniformConstant)};
        Decorate(id, spv::Decoration::Binding, binding);
        Decorate(id, spv::Decoration::DescriptorSet, 0U);
        Name(id, NameOf(stage, desc, "img"));
        if (info.requires_coherent_image_memory) {
            Decorate(id, spv::Decoration::Coherent);
        }
        images.push_back({
            .id = id,
            .image_type = image_type,
            .pointer_type = pointer_type,
            .count = desc.count,
            .is_integer = sampled != StorageSampled::Float,
            .is_signed = sampled == StorageSampled::Signed,
        });
        if (profile.supported_spirv >= 0x00010400) {
            interfaces.push_back(id);
        }
        ++binding;
        ++scaling_index;
    }
}

void EmitContext::DefineInputs(const IR::Program& program) {
    const Info& info{program.info};
    const VaryingState& loads{info.loads};

    if (info.uses_workgroup_id) {
        workgroup_id = DefineInput(*this, U32[3], false, spv::BuiltIn::WorkgroupId);
    }
    if (info.uses_local_invocation_id) {
        local_invocation_id = DefineInput(*this, U32[3], false, spv::BuiltIn::LocalInvocationId);
    }
    // A tessellation control program indexes its outputs by the invocation ID, also when it
    // never reads the ID itself.
    if (info.uses_invocation_id || stage == Stage::TessellationControl) {
        invocation_id = DefineInput(*this, U32[1], false, spv::BuiltIn::InvocationId);
    }
    if (info.uses_invocation_info &&
        (stage == Shader::Stage::TessellationControl || stage == Shader::Stage::TessellationEval)) {
        patch_vertices_in = DefineInput(*this, U32[1], false, spv::BuiltIn::PatchVertices);
    }
    if (info.uses_sample_id) {
        sample_id = DefineInput(*this, U32[1], false, spv::BuiltIn::SampleId);
        if (stage == Stage::Fragment) {
            Decorate(sample_id, spv::Decoration::Flat);
        }
    }
    if (info.uses_is_helper_invocation) {
        is_helper_invocation = DefineInput(*this, U1, false, spv::BuiltIn::HelperInvocation);
    }
    if (info.uses_subgroup_mask && profile.SupportsSubgroupStage(stage)) {
        subgroup_mask_eq = DefineInput(*this, U32[4], false, spv::BuiltIn::SubgroupEqMaskKHR);
        subgroup_mask_lt = DefineInput(*this, U32[4], false, spv::BuiltIn::SubgroupLtMaskKHR);
        subgroup_mask_le = DefineInput(*this, U32[4], false, spv::BuiltIn::SubgroupLeMaskKHR);
        subgroup_mask_gt = DefineInput(*this, U32[4], false, spv::BuiltIn::SubgroupGtMaskKHR);
        subgroup_mask_ge = DefineInput(*this, U32[4], false, spv::BuiltIn::SubgroupGeMaskKHR);
        if (stage == Stage::Fragment) {
            Decorate(subgroup_mask_eq, spv::Decoration::Flat);
            Decorate(subgroup_mask_lt, spv::Decoration::Flat);
            Decorate(subgroup_mask_le, spv::Decoration::Flat);
            Decorate(subgroup_mask_gt, spv::Decoration::Flat);
            Decorate(subgroup_mask_ge, spv::Decoration::Flat);
        }
    }
    if ((info.uses_fswzadd || info.uses_subgroup_invocation_id || info.uses_subgroup_shuffles ||
         (profile.warp_size_potentially_larger_than_guest &&
          (info.uses_subgroup_vote || info.uses_subgroup_mask))) &&
        profile.SupportsSubgroupStage(stage)) {
        AddCapability(spv::Capability::GroupNonUniform);
        subgroup_local_invocation_id =
            DefineInput(*this, U32[1], false, spv::BuiltIn::SubgroupLocalInvocationId);
        if (stage == Stage::Fragment) {
            Decorate(subgroup_local_invocation_id, spv::Decoration::Flat);
        }
    }
    if (info.uses_fswzadd) {
        const Id f32_one{Const(1.0f)};
        const Id f32_minus_one{Const(-1.0f)};
        const Id f32_zero{Const(0.0f)};
        // Lane codes 0 = a+b, 1 = a-b, 2 = b-a, 3 = b (NAK FSwzAddOp add/sub/subr/mov2, nvdisasm
        // PP/PN/NP/ZP, Ryujinx's codes 0 and 3). Derivatives only use codes 1 and 2.
        fswzadd_lut_a = ConstantComposite(F32[4], f32_one, f32_one, f32_minus_one, f32_zero);
        fswzadd_lut_b = ConstantComposite(F32[4], f32_one, f32_minus_one, f32_one, f32_one);
    }
    if (loads[IR::Attribute::PrimitiveId]) {
        primitive_id = DefineInput(*this, U32[1], false, spv::BuiltIn::PrimitiveId);
        if (stage == Stage::Fragment) {
            // A fragment PrimitiveId input requires Geometry (geometryShader is a required feature).
            AddCapability(spv::Capability::Geometry);
            Decorate(primitive_id, spv::Decoration::Flat);
        }
    }
    if (loads[IR::Attribute::Layer]) {
        AddCapability(spv::Capability::Geometry);
        layer = DefineInput(*this, U32[1], false, spv::BuiltIn::Layer);
        Decorate(layer, spv::Decoration::Flat);
    }
    const bool quantized_frag_depth{stage == Stage::Fragment && info.stores_frag_depth &&
                                    runtime_info.quantize_frag_depth_d24};
    if (loads.AnyComponent(IR::Attribute::PositionX) ||
        info.passthrough.AnyComponent(IR::Attribute::PositionX) || quantized_frag_depth) {
        const bool is_fragment{stage == Stage::Fragment};
        if (!is_fragment && profile.has_broken_spirv_position_input) {
            need_input_position_indirect = true;

            const Id input_position_struct = TypeStruct(F32[4]);
            input_position = DefineInput(*this, input_position_struct, true);

            MemberDecorate(input_position_struct, 0, spv::Decoration::BuiltIn,
                           static_cast<unsigned>(spv::BuiltIn::Position));
            Decorate(input_position_struct, spv::Decoration::Block);
        } else {
            const spv::BuiltIn built_in{is_fragment ? spv::BuiltIn::FragCoord
                                                    : spv::BuiltIn::Position};
            input_position = DefineInput(*this, F32[4], true, built_in);

            if (profile.support_geometry_shader_passthrough) {
                if (info.passthrough.AnyComponent(IR::Attribute::PositionX)) {
                    Decorate(input_position, spv::Decoration::PassthroughNV);
                }
            }
        }
    }
    // BaseInstance, BaseVertex and DrawIndex are only valid with the DrawParameters capability.
    const auto define_draw_parameter{[this](spv::BuiltIn builtin) {
        AddExtension("SPV_KHR_shader_draw_parameters");
        AddCapability(spv::Capability::DrawParameters);
        return DefineInput(*this, U32[1], true, builtin);
    }};
    if (loads[IR::Attribute::InstanceId]) {
        if (profile.support_vertex_instance_id) {
            instance_id = DefineInput(*this, U32[1], true, spv::BuiltIn::InstanceId);
            if (loads[IR::Attribute::BaseInstance]) {
                base_instance = define_draw_parameter(spv::BuiltIn::BaseInstance);
            }
        } else {
            instance_index = DefineInput(*this, U32[1], true, spv::BuiltIn::InstanceIndex);
            base_instance = define_draw_parameter(spv::BuiltIn::BaseInstance);
        }
    } else if (loads[IR::Attribute::BaseInstance]) {
        base_instance = define_draw_parameter(spv::BuiltIn::BaseInstance);
    }
    if (loads[IR::Attribute::VertexId]) {
        if (profile.support_vertex_instance_id) {
            vertex_id = DefineInput(*this, U32[1], true, spv::BuiltIn::VertexId);
            if (loads[IR::Attribute::BaseVertex]) {
                base_vertex = define_draw_parameter(spv::BuiltIn::BaseVertex);
            }
        } else {
            vertex_index = DefineInput(*this, U32[1], true, spv::BuiltIn::VertexIndex);
            base_vertex = define_draw_parameter(spv::BuiltIn::BaseVertex);
        }
    } else if (loads[IR::Attribute::BaseVertex]) {
        base_vertex = define_draw_parameter(spv::BuiltIn::BaseVertex);
    }
    if (loads[IR::Attribute::DrawID]) {
        draw_index = define_draw_parameter(spv::BuiltIn::DrawIndex);
    }
    if (loads[IR::Attribute::FrontFace]) {
        front_face = DefineInput(*this, U1, true, spv::BuiltIn::FrontFacing);
    }
    if (loads[IR::Attribute::PointSpriteS] || loads[IR::Attribute::PointSpriteT]) {
        point_coord = DefineInput(*this, F32[2], true, spv::BuiltIn::PointCoord);
    }
    if (loads[IR::Attribute::TessellationEvaluationPointU] ||
        loads[IR::Attribute::TessellationEvaluationPointV]) {
        tess_coord = DefineInput(*this, F32[3], false, spv::BuiltIn::TessCoord);
    }
    for (size_t index = 0; index < IR::NUM_GENERICS; ++index) {
        const AttributeType input_type{runtime_info.generic_input_types[index]};
        if (!runtime_info.previous_stage_stores.Generic(index)) {
            continue;
        }
        if (!loads.Generic(index) && !info.passthrough.Generic(index)) {
            continue;
        }
        if (input_type == AttributeType::Disabled) {
            continue;
        }
        const Id type{GetAttributeType(*this, input_type)};
        const Id id{DefineInput(*this, type, true)};
        Decorate(id, spv::Decoration::Location, static_cast<u32>(index));
        Name(id, fmt::format("in_attr{}", index));
        input_generics[index] = GetAttributeInfo(*this, input_type, id);

        if (info.passthrough.Generic(index) && profile.support_geometry_shader_passthrough) {
            Decorate(id, spv::Decoration::PassthroughNV);
        }
        if (stage != Stage::Fragment) {
            continue;
        }
        const bool is_integer = input_type == AttributeType::SignedInt ||
                                input_type == AttributeType::UnsignedInt;
        if (runtime_info.per_primitive_generics.test(index)) {
            // Written per primitive by a mesh program: constant over the primitive.
            AddExtension("SPV_EXT_mesh_shader");
            AddCapability(spv::Capability::MeshShadingEXT);
            Decorate(id, spv::Decoration::PerPrimitiveEXT);
            if (is_integer) {
                Decorate(id, spv::Decoration::Flat);
            }
            continue;
        }
        if (is_integer) {
            Decorate(id, spv::Decoration::Flat);
        } else {
            switch (info.interpolation[index]) {
            case Interpolation::Smooth:
                break;
            case Interpolation::NoPerspective:
                Decorate(id, spv::Decoration::NoPerspective);
                break;
            case Interpolation::Flat:
                Decorate(id, spv::Decoration::Flat);
                break;
            }
        }
    }
    if (stage == Stage::TessellationEval) {
        for (size_t index = 0; index < info.uses_patches.size(); ++index) {
            if (!info.uses_patches[index]) {
                continue;
            }
            const Id id{DefineInput(*this, F32[4], false)};
            Decorate(id, spv::Decoration::Patch);
            Decorate(id, spv::Decoration::Location, static_cast<u32>(index));
            patches[index] = id;
        }
    }
}

void EmitContext::DefineMeshTrace(const Info& info, u32& binding) {
    if (!info.mesh_trace) {
        return;
    }
    // After every guest descriptor, as DescriptorLayoutBuilder::Add lays it out. The guest u32
    // storage buffers' block type when there are any (it is decorated once), else the same type.
    AddExtension("SPV_KHR_storage_buffer_storage_class");
    Id buffer_type{storage_types.U32.array};
    if (!Sirit::ValidId(buffer_type)) {
        const Id array_type{TypeRuntimeArray(U32[1])};
        const Id struct_type{TypeStruct(array_type)};
        // The shared spill buffer's type when it has one (DefineSharedSpill decorated it).
        if (struct_type.value != shared_spill_type.value) {
            Decorate(array_type, spv::Decoration::ArrayStride, 4U);
            Decorate(struct_type, spv::Decoration::Block);
            MemberDecorate(struct_type, 0, spv::Decoration::Offset, 0U);
        }
        buffer_type = TypePointer(spv::StorageClass::StorageBuffer, struct_type);
    }
    mesh_trace_u32 = TypePointer(spv::StorageClass::StorageBuffer, U32[1]);
    mesh_trace_buffer = AddGlobalVariable(buffer_type, spv::StorageClass::StorageBuffer);
    Decorate(mesh_trace_buffer, spv::Decoration::Binding, binding++);
    Decorate(mesh_trace_buffer, spv::Decoration::DescriptorSet, 0U);
    Name(mesh_trace_buffer, "mesh_trace");
    if (profile.supported_spirv >= 0x00010400) {
        interfaces.push_back(mesh_trace_buffer);
    }
}

void EmitContext::DefineWriteBoundCheck(const Info& info, u32& binding) {
    if (!info.write_bound_check) {
        return;
    }
    // After every other descriptor, as DescriptorLayoutBuilder::Add lays it out; the same type
    // choice as DefineMeshTrace.
    AddExtension("SPV_KHR_storage_buffer_storage_class");
    Id buffer_type{storage_types.U32.array};
    if (!Sirit::ValidId(buffer_type)) {
        const Id array_type{TypeRuntimeArray(U32[1])};
        const Id struct_type{TypeStruct(array_type)};
        if (struct_type.value != shared_spill_type.value) {
            Decorate(array_type, spv::Decoration::ArrayStride, 4U);
            Decorate(struct_type, spv::Decoration::Block);
            MemberDecorate(struct_type, 0, spv::Decoration::Offset, 0U);
        }
        buffer_type = TypePointer(spv::StorageClass::StorageBuffer, struct_type);
    }
    write_bound_check_u32 = TypePointer(spv::StorageClass::StorageBuffer, U32[1]);
    write_bound_check_buffer = AddGlobalVariable(buffer_type, spv::StorageClass::StorageBuffer);
    Decorate(write_bound_check_buffer, spv::Decoration::Binding, binding++);
    Decorate(write_bound_check_buffer, spv::Decoration::DescriptorSet, 0U);
    Name(write_bound_check_buffer, "write_bound_check");
    // (a store in this block: the function's shape is the profile's)
    coh_witness = CohWitness::row.load(std::memory_order_relaxed);
    if (profile.supported_spirv >= 0x00010400) {
        interfaces.push_back(write_bound_check_buffer);
    }
}

void EmitContext::DefineCohWitnessRow(const Info& info) noexcept {
    witness_header = CohWitness::BINDINGS; // (a compute program's row)
    witness_bindings = (std::min)(NumDescriptors(info.storage_buffers_descriptors),
                                  static_cast<u32>(Info::MAX_SSBOS));
    if (!CohWitness::graphics.load(std::memory_order_relaxed) ||
        static_cast<u32>(stage) >= CohWitness::GSTAGES || info.storage_buffers_descriptors.empty() ||
        Sirit::ValidId(write_bound_check_buffer)) {
        return;
    }
    // As DefineWriteBoundCheck's buffer, in a descriptor set of its own: the stage's storage
    // loads, stores and atomics mark it through the same two hooks
    AddExtension("SPV_KHR_storage_buffer_storage_class");
    Id buffer_type{storage_types.U32.array};
    if (!Sirit::ValidId(buffer_type)) {
        const Id array_type{TypeRuntimeArray(U32[1])};
        const Id struct_type{TypeStruct(array_type)};
        if (struct_type.value != shared_spill_type.value) {
            Decorate(array_type, spv::Decoration::ArrayStride, 4U);
            Decorate(struct_type, spv::Decoration::Block);
            MemberDecorate(struct_type, 0, spv::Decoration::Offset, 0U);
        }
        buffer_type = TypePointer(spv::StorageClass::StorageBuffer, struct_type);
    }
    write_bound_check_u32 = TypePointer(spv::StorageClass::StorageBuffer, U32[1]);
    write_bound_check_buffer = AddGlobalVariable(buffer_type, spv::StorageClass::StorageBuffer);
    Decorate(write_bound_check_buffer, spv::Decoration::Binding, 0U);
    Decorate(write_bound_check_buffer, spv::Decoration::DescriptorSet, 1U);
    Name(write_bound_check_buffer, "coh_witness_row");
    if (profile.supported_spirv >= 0x00010400) {
        interfaces.push_back(write_bound_check_buffer);
    }
    coh_witness = true;
    witness_header = CohWitness::GBINDINGS;
    witness_first = static_cast<u32>(stage) * CohWitness::BINDINGS;
}

void EmitContext::WitnessAccess(u32 binding, Id start, Id end, bool write) {
    const Id scope{Const(static_cast<u32>(spv::Scope::Device))};
    const auto word = [&](u32 index) {
        return OpAccessChain(write_bound_check_u32, write_bound_check_buffer, u32_zero_value,
                             Const(CohWitness::RowBase(witness_header, witness_first + binding) +
                                   index));
    };
    // Bit i: [start, end) overlaps interval i (an empty interval overlaps nothing); the bounds
    // were loaded at the program's start (a binding without a descriptor has none: only the
    // access itself is marked)
    static_assert(std::tuple_size_v<decltype(witness_bounds)> ==
                  Info::MAX_SSBOS * 2 * CohWitness::SLOTS);
    Id mask{Const(CohWitness::USED)};
    const u32* const bounds{witness_bounds.data() + size_t{binding} * 2 * CohWitness::SLOTS};
    for (u32 i = 0; i < CohWitness::SLOTS && binding < witness_bindings; ++i) {
        const Id hit{OpLogicalAnd(U1, OpULessThan(U1, start, Id{bounds[CohWitness::SLOTS + i]}),
                                  OpULessThan(U1, Id{bounds[i]}, end))};
        mask = OpBitwiseOr(U32[1], mask, OpSelect(U32[1], hit, Const(1U << i), u32_zero_value));
    }
    // (at the access, not at the shader's end: a store before a discard counts. One atomic:
    // the driver bounds each with a branch)
    OpAtomicOr(U32[1], word(2 * CohWitness::SLOTS + (write ? 1U : 0U)), scope, u32_zero_value,
               mask);
}

void EmitContext::WitnessRouted(u32 fixed, Id index, Id offset, u32 bytes, bool write) noexcept {
    if (!coh_witness) {
        return;
    }
    const Id scope{Const(static_cast<u32>(spv::Scope::Device))};
    const Id end{OpIAdd(U32[1], offset, Const(bytes))};
    // (an end that wraps past 2^32 is past any binding: the largest value)
    const Id last{OpSelect(U32[1], OpULessThan(U1, end, offset), Const(~0U), end)};
    const u32 first_word{witness_header + (write ? CohWitness::ROUTED_WRITE
                                                 : CohWitness::ROUTED_READ)};
    // The envelope's first word in the picked binding's block
    const Id block{Sirit::ValidId(index)
                       ? OpIAdd(U32[1],
                                OpIMul(U32[1], OpIAdd(U32[1], index, Const(witness_first)),
                                       Const(CohWitness::STRIDE)),
                                Const(first_word))
                       : Const(first_word + (witness_first + fixed) * CohWitness::STRIDE)};
    const auto word = [&](u32 k) {
        return OpAccessChain(write_bound_check_u32, write_bound_check_buffer, u32_zero_value,
                             OpIAdd(U32[1], block, Const(k)));
    };
    // (the smallest start as the largest complement: a row starts as zeros)
    OpAtomicUMax(U32[1], word(0), scope, u32_zero_value, OpNot(U32[1], offset));
    OpAtomicUMax(U32[1], word(1), scope, u32_zero_value, last);
}

void EmitContext::WitnessPrologue() noexcept {
    if (!coh_witness) {
        return;
    }
    for (u32 binding = 0; binding < witness_bindings; ++binding) {
        for (u32 i = 0; i < 2 * CohWitness::SLOTS; ++i) {
            witness_bounds[size_t{binding} * 2 * CohWitness::SLOTS + i] =
                OpLoad(U32[1],
                       OpAccessChain(write_bound_check_u32, write_bound_check_buffer,
                                     u32_zero_value,
                                     Const(CohWitness::RowBase(witness_header,
                                                               witness_first + binding) +
                                           i)))
                    .value;
        }
    }
}

void EmitContext::NoteStorageRead(const IR::Value& binding, const IR::Value& offset,
                                  u32 bytes) noexcept {
    if (!coh_witness || !binding.IsImmediate()) {
        return;
    }
    const Id start{Def(offset)};
    const Id end{OpIAdd(U32[1], start, Const(bytes))};
    // (an end that wraps past 2^32 is past any binding: the largest value)
    WitnessAccess(binding.U32(), start,
                  OpSelect(U32[1], OpULessThan(U1, end, start), Const(~0U), end), false);
}

void EmitContext::NoteStorageWrite(const IR::Value& binding, const IR::Value& offset, u32 bytes) {
    const Id start{Def(offset)};
    const Id end{OpIAdd(U32[1], start, Const(bytes))};
    // An end that wraps past 2^32 is past any binding: the largest value.
    const Id value{OpSelect(U32[1], OpULessThan(U1, end, start), Const(~0U), end)};
    // (the witness's row of a graphics stage: the stage's own bindings; else witness_first 0)
    const Id pointer{OpAccessChain(write_bound_check_u32, write_bound_check_buffer, u32_zero_value,
                                   Const(witness_first + binding.U32()))};
    OpAtomicUMax(U32[1], pointer, Const(static_cast<u32>(spv::Scope::Device)), u32_zero_value,
                 value);
    if (coh_witness) {
        WitnessAccess(binding.U32(), start, value, true);
    }
}

void EmitContext::DefineMesh(const IR::Program& program) {
    if (stage != Stage::Task && stage != Stage::Mesh) {
        return;
    }
    AddExtension("SPV_EXT_mesh_shader");
    AddCapability(spv::Capability::MeshShadingEXT);
    mesh_info = program.mesh;
    mesh_threads = program.workgroup_size[0];
    // The task's output region, which its mesh workgroups read as their input region.
    const Id payload_type{TypeArray(U32[1], Const(mesh_info.payload_words))};
    mesh_payload = DefineVariable(*this, payload_type, std::nullopt,
                                  spv::StorageClass::TaskPayloadWorkgroupEXT);
    Name(mesh_payload, "task_payload");
    mesh_payload_u32 = TypePointer(spv::StorageClass::TaskPayloadWorkgroupEXT, U32[1]);
    if (stage == Stage::Task) {
        return;
    }
    // Output attribute region: groups of 32 vertices, then groups of 32 primitives, one 32-word
    // line per attribute. The map region keeps one map byte per word.
    const u32 vertex_lines{static_cast<u32>(mesh_info.vertex_lines.size())};
    const u32 primitive_lines{static_cast<u32>(mesh_info.primitive_lines.size())};
    mesh_primitive_base = Common::DivCeil(mesh_info.max_vertices, 32U) * vertex_lines * 32;
    mesh_attribute_words = (std::max)(
        mesh_primitive_base + Common::DivCeil(mesh_info.max_primitives, 32U) * primitive_lines * 32,
        1U);
    mesh_map_bytes = 4 + mesh_info.PrimitiveVertices() * mesh_info.max_primitives;
    mesh_shared_u32 = TypePointer(spv::StorageClass::Workgroup, U32[1]);
    mesh_attributes = DefineVariable(*this, TypeArray(U32[1], Const(mesh_attribute_words)),
                                     std::nullopt, spv::StorageClass::Workgroup);
    Name(mesh_attributes, "isbe_attributes");
    mesh_map = DefineVariable(*this, TypeArray(U32[1], Const(mesh_map_bytes)), std::nullopt,
                              spv::StorageClass::Workgroup);
    Name(mesh_map, "isbe_map");
    mesh_primitive_count =
        DefineVariable(*this, U32[1], std::nullopt, spv::StorageClass::Workgroup);
    Name(mesh_primitive_count, "isbe_primitive_count");

    const Id vertex_count{Const(mesh_info.max_vertices)};
    const Id primitive_count{Const(mesh_info.max_primitives)};
    const u32 primitive_vertices{mesh_info.PrimitiveVertices()};
    mesh_primitive_indices = DefineVariable(
        *this, TypeArray(U32[primitive_vertices], primitive_count),
        primitive_vertices == 1   ? spv::BuiltIn::PrimitivePointIndicesEXT
        : primitive_vertices == 2 ? spv::BuiltIn::PrimitiveLineIndicesEXT
                                  : spv::BuiltIn::PrimitiveTriangleIndicesEXT,
        spv::StorageClass::Output);
    std::array<Id, IR::NUM_GENERICS> generics[2]{};
    Id& point_size{mesh_point_size};
    Id primitive_layer{}, primitive_viewport{}, primitive_id_output{};
    if (primitive_vertices == 1) {
        point_size = DefineVariable(*this, TypeArray(F32[1], vertex_count), spv::BuiltIn::PointSize,
                                    spv::StorageClass::Output);
    }
    const auto per_primitive_builtin = [&](Id& variable, spv::BuiltIn builtin) {
        if (!Sirit::ValidId(variable)) {
            variable = DefineVariable(*this, TypeArray(U32[1], primitive_count), builtin,
                                      spv::StorageClass::Output);
            Decorate(variable, spv::Decoration::PerPrimitiveEXT);
        }
        return MeshLineTarget{variable, ~0U, false};
    };
    const auto target = [&](u32 line, bool per_primitive) -> MeshLineTarget {
        const IR::Attribute attribute{line};
        if (IR::IsGeneric(attribute)) {
            const u32 index{IR::GenericAttributeIndex(attribute)};
            Id& variable{generics[per_primitive][index]};
            if (!Sirit::ValidId(variable)) {
                variable = DefineVariable(
                    *this, TypeArray(F32[4], per_primitive ? primitive_count : vertex_count),
                    std::nullopt, spv::StorageClass::Output);
                Decorate(variable, spv::Decoration::Location, index);
                if (per_primitive) {
                    Decorate(variable, spv::Decoration::PerPrimitiveEXT);
                }
            }
            return {variable, IR::GenericAttributeElement(attribute), true};
        }
        if (per_primitive) {
            switch (attribute) {
            case IR::Attribute::PrimitiveId:
                return per_primitive_builtin(primitive_id_output, spv::BuiltIn::PrimitiveId);
            case IR::Attribute::Layer:
                return per_primitive_builtin(primitive_layer, spv::BuiltIn::Layer);
            case IR::Attribute::ViewportIndex:
                return per_primitive_builtin(primitive_viewport, spv::BuiltIn::ViewportIndex);
            default:
                return {};
            }
        }
        switch (attribute) {
        case IR::Attribute::PositionX:
        case IR::Attribute::PositionY:
        case IR::Attribute::PositionZ:
        case IR::Attribute::PositionW:
            if (!Sirit::ValidId(output_position)) {
                output_position = DefineVariable(*this, TypeArray(F32[4], vertex_count),
                                                 spv::BuiltIn::Position, spv::StorageClass::Output);
            }
            return {output_position,
                    static_cast<u32>(attribute) - static_cast<u32>(IR::Attribute::PositionX), true};
        case IR::Attribute::PointSize:
            if (!Sirit::ValidId(point_size)) {
                point_size = DefineVariable(*this, TypeArray(F32[1], vertex_count),
                                            spv::BuiltIn::PointSize, spv::StorageClass::Output);
            }
            return {point_size, ~0U, true};
        default:
            return {}; // per-primitive values in vertex lines have no vertex output
        }
    };
    for (const u32 line : mesh_info.vertex_lines) {
        mesh_vertex_targets.push_back(target(line, false));
    }
    for (const u32 line : mesh_info.primitive_lines) {
        mesh_primitive_targets.push_back(target(line, true));
    }
}

void EmitContext::DefineOutputs(const IR::Program& program) {
    const Info& info{program.info};
    if (stage == Stage::Task || stage == Stage::Mesh) {
        return; // DefineMesh
    }
    const std::optional<u32> invocations{program.invocations};
    if (runtime_info.convert_depth_mode || info.stores.AnyComponent(IR::Attribute::PositionX) ||
        stage == Stage::VertexB) {
        output_position = DefineOutput(*this, F32[4], invocations, spv::BuiltIn::Position);
        // Games draw a depth pre-pass and then the colour pass with an EQUAL depth test, from
        // different shaders. Metal's fast math may compute the two positions a bit differently,
        // so the colour pass fails the test (Mario Kart World's billboard trees vanish while
        // their depth and shadows stay). Invariant positions keep the two equal (Metal's
        // preserveInvariance). EDEN_NX2_INVARIANT_POSITION=0 turns this off.
        static const bool invariant_position = [] {
            const char* value = std::getenv("EDEN_NX2_INVARIANT_POSITION");
            return value == nullptr || value[0] != '0';
        }();
        if (invariant_position) {
            Decorate(output_position, spv::Decoration::Invariant);
        }
    }
    if (info.stores[IR::Attribute::PointSize] || runtime_info.fixed_state_point_size) {
        if (stage == Stage::Fragment) {
            throw NotImplementedException("Storing PointSize in fragment stage");
        }
        output_point_size = DefineOutput(*this, F32[1], invocations, spv::BuiltIn::PointSize);
    }
    if (info.stores.ClipDistances()) {
        if (stage == Stage::Fragment) {
            throw NotImplementedException("Storing ClipDistance in fragment stage");
        }
        if (profile.max_user_clip_distances > 0) {
            const u32 used{(std::min)(profile.max_user_clip_distances, 8u)};
            const std::array<Id, 8> zero{f32_zero_value, f32_zero_value, f32_zero_value,
                                         f32_zero_value, f32_zero_value, f32_zero_value,
                                         f32_zero_value, f32_zero_value};
            const Id type{TypeArray(F32[1], Const(used))};
            const Id initializer{ConstantComposite(type, std::span(zero).subspan(0, used))};
            clip_distances =
                DefineOutput(*this, type, invocations, spv::BuiltIn::ClipDistance, initializer);
        }
    }
    if (info.stores[IR::Attribute::Layer] &&
        (profile.support_viewport_index_layer_non_geometry || stage == Stage::Geometry)) {
        if (stage == Stage::Fragment) {
            throw NotImplementedException("Storing Layer in fragment stage");
        }
        layer = DefineOutput(*this, U32[1], invocations, spv::BuiltIn::Layer);
    }
    if (info.stores[IR::Attribute::ViewportIndex] &&
        (profile.support_viewport_index_layer_non_geometry || stage == Stage::Geometry)) {
        if (stage == Stage::Fragment) {
            throw NotImplementedException("Storing ViewportIndex in fragment stage");
        }
        viewport_index = DefineOutput(*this, U32[1], invocations, spv::BuiltIn::ViewportIndex);
    }
    if (info.stores[IR::Attribute::ViewportMask] && profile.support_viewport_mask) {
        viewport_mask = DefineOutput(*this, TypeArray(U32[1], Const(1u)), std::nullopt,
                                     spv::BuiltIn::ViewportMaskNV);
    }
    for (size_t index = 0; index < IR::NUM_GENERICS; ++index) {
        if (info.stores.Generic(index)) {
            DefineGenericOutput(*this, index, invocations);
        }
    }
    switch (stage) {
    case Stage::TessellationControl:
        if (info.stores_tess_level_outer) {
            const Id type{TypeArray(F32[1], Const(4U))};
            output_tess_level_outer =
                DefineOutput(*this, type, std::nullopt, spv::BuiltIn::TessLevelOuter);
            Decorate(output_tess_level_outer, spv::Decoration::Patch);
        }
        if (info.stores_tess_level_inner) {
            const Id type{TypeArray(F32[1], Const(2U))};
            output_tess_level_inner =
                DefineOutput(*this, type, std::nullopt, spv::BuiltIn::TessLevelInner);
            Decorate(output_tess_level_inner, spv::Decoration::Patch);
        }
        for (size_t index = 0; index < info.uses_patches.size(); ++index) {
            if (!info.uses_patches[index]) {
                continue;
            }
            const Id id{DefineOutput(*this, F32[4], std::nullopt)};
            Decorate(id, spv::Decoration::Patch);
            Decorate(id, spv::Decoration::Location, static_cast<u32>(index));
            patches[index] = id;
        }
        break;
    case Stage::Fragment:
        for (u32 index = 0; index < 8; ++index) {
            const bool need_dual_source = runtime_info.dual_source_blend && index <= 1;
            if (!need_dual_source && !info.stores_frag_color[index] &&
                !profile.need_declared_frag_colors) {
                continue;
            }
            frag_color[index] = DefineOutput(*this, F32[4], std::nullopt);
            // Correct mapping for dual-source blending
            if (runtime_info.dual_source_blend && index <= 1) {
                Decorate(frag_color[index], spv::Decoration::Location, 0u);
                Decorate(frag_color[index], spv::Decoration::Index, index);
                Name(frag_color[index], index == 0 ? "frag_color0" : "frag_color0_secondary");
            } else {
                Decorate(frag_color[index], spv::Decoration::Location, index);
                Name(frag_color[index], fmt::format("frag_color{}", index));
            }
        }
        if (info.stores_frag_depth) {
            frag_depth = DefineOutput(*this, F32[1], std::nullopt);
            Decorate(frag_depth, spv::Decoration::BuiltIn, spv::BuiltIn::FragDepth);
        }
        if (info.stores_sample_mask) {
            const Id array_type{TypeArray(U32[1], Const(1U))};
            sample_mask = DefineOutput(*this, array_type, std::nullopt);
            Decorate(sample_mask, spv::Decoration::BuiltIn, spv::BuiltIn::SampleMask);
        }
        break;
    default:
        break;
    }
}

} // namespace Shader::Backend::SPIRV
