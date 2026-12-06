// SPDX-FileCopyrightText: Copyright 2021 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include "shader_recompiler/backend/spirv/emit_spirv_instructions.h"
#include "shader_recompiler/backend/spirv/spirv_emit_context.h"

namespace Shader::Backend::SPIRV {
namespace {
void MemoryBarrier(EmitContext& ctx, spv::Scope scope) {
    const auto semantics{
        spv::MemorySemanticsMask::AcquireRelease | spv::MemorySemanticsMask::UniformMemory |
        spv::MemorySemanticsMask::WorkgroupMemory | spv::MemorySemanticsMask::AtomicCounterMemory |
        spv::MemorySemanticsMask::ImageMemory};
    ctx.OpMemoryBarrier(ctx.Const(static_cast<u32>(scope)), ctx.Const(static_cast<u32>(semantics)));
}
} // Anonymous namespace

void EmitBarrier(EmitContext& ctx) {
    const auto execution{spv::Scope::Workgroup};
    const auto memory{spv::Scope::Workgroup};
    auto memory_semantics{spv::MemorySemanticsMask::AcquireRelease |
                          spv::MemorySemanticsMask::WorkgroupMemory};
    // Spilled shared memory lives in a storage buffer: order it too.
    if (ctx.shared_spill || ctx.requires_coherent_global_memory) {
        memory_semantics = memory_semantics | spv::MemorySemanticsMask::UniformMemory;
    }
    if (ctx.requires_coherent_image_memory) {
        memory_semantics = memory_semantics | spv::MemorySemanticsMask::ImageMemory;
    }
    ctx.OpControlBarrier(ctx.Const(static_cast<u32>(execution)),
                         ctx.Const(static_cast<u32>(memory)),
                         ctx.Const(static_cast<u32>(memory_semantics) |
                                   ctx.barrier_extra_semantics));
}

void EmitWorkgroupMemoryBarrier(EmitContext& ctx) {
    MemoryBarrier(ctx, spv::Scope::Workgroup);
}

void EmitDeviceMemoryBarrier(EmitContext& ctx) {
    MemoryBarrier(ctx, spv::Scope::Device);
}

// Orders the invocation's shared memory accesses at subgroup scope, without an execution
// barrier (see SubgroupSharedMemoryBarrier in lower_to_maxwell.h). Spilled shared memory lives in
// a storage buffer.
void EmitSubgroupSharedMemoryBarrier(EmitContext& ctx) {
    auto semantics{spv::MemorySemanticsMask::AcquireRelease |
                   spv::MemorySemanticsMask::WorkgroupMemory};
    if (ctx.shared_spill) {
        semantics = semantics | spv::MemorySemanticsMask::UniformMemory;
    }
    ctx.OpMemoryBarrier(ctx.Const(static_cast<u32>(spv::Scope::Subgroup)),
                        ctx.Const(static_cast<u32>(semantics)));
}

} // namespace Shader::Backend::SPIRV
