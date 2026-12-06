// SPDX-License-Identifier: GPL-2.0-or-later

#include <algorithm>
#include <unordered_map>
#include <vector>

#include "shader_recompiler/frontend/ir/program.h"
#include "shader_recompiler/ir_opt/passes.h"

namespace Shader::Optimization {
namespace {
// Shared memory accesses that may still be unordered, from least to most
enum class Pending : u8 {
    None,
    Atomic,
    Store,
};

// What an instruction does to shared memory ordering
enum class Access : u8 {
    None,
    Order,
    Load,
    Atomic,
    Store,
};

Access Classify(IR::Opcode opcode) {
    switch (opcode) {
    case IR::Opcode::Barrier:
    case IR::Opcode::WorkgroupMemoryBarrier:
    case IR::Opcode::DeviceMemoryBarrier:
    case IR::Opcode::SubgroupSharedMemoryBarrier:
        return Access::Order;
    case IR::Opcode::LoadSharedU8:
    case IR::Opcode::LoadSharedS8:
    case IR::Opcode::LoadSharedU16:
    case IR::Opcode::LoadSharedS16:
    case IR::Opcode::LoadSharedU32:
    case IR::Opcode::LoadSharedU64:
    case IR::Opcode::LoadSharedU128:
        return Access::Load;
    case IR::Opcode::SharedAtomicIAdd32:
    case IR::Opcode::SharedAtomicSMin32:
    case IR::Opcode::SharedAtomicUMin32:
    case IR::Opcode::SharedAtomicSMax32:
    case IR::Opcode::SharedAtomicUMax32:
    case IR::Opcode::SharedAtomicInc32:
    case IR::Opcode::SharedAtomicDec32:
    case IR::Opcode::SharedAtomicAnd32:
    case IR::Opcode::SharedAtomicOr32:
    case IR::Opcode::SharedAtomicXor32:
    case IR::Opcode::SharedAtomicExchange32:
    case IR::Opcode::SharedAtomicCompareExchange32:
    case IR::Opcode::SharedAtomicExchange64:
    case IR::Opcode::SharedAtomicExchange32x2:
        return Access::Atomic;
    case IR::Opcode::WriteSharedU8:
    case IR::Opcode::WriteSharedU16:
    case IR::Opcode::WriteSharedU32:
    case IR::Opcode::WriteSharedU64:
    case IR::Opcode::WriteSharedU128:
        return Access::Store;
    default:
        return Access::None;
    }
}

// Whether an access needs a barrier before it. Atomics read the word they modify, so they wait
// for plain stores; atomics on the same word are already ordered among themselves.
bool NeedsBarrier(Access access, Pending before) {
    return (access == Access::Load && before != Pending::None) ||
           (access == Access::Atomic && before == Pending::Store);
}

// What is pending after an access. It depends on the access alone: a load or an atomic that needs
// a barrier gets one, which orders everything before it.
Pending After(Access access) {
    switch (access) {
    case Access::Atomic:
        return Pending::Atomic;
    case Access::Store:
        return Pending::Store;
    default:
        return Pending::None;
    }
}

struct BlockOrder {
    IR::Block::iterator first; // the first shared access or ordering instruction
    Access first_access{Access::None};
    Pending out{Pending::None};
};
} // Anonymous namespace

// NVIDIA guest code reads words other threads of its warp stored in shared memory with no barrier
// in between (warp-synchronous scans and reductions): the warp runs in step. Vulkan orders such
// accesses only through a barrier. A shared load that a store can reach with no barrier on the way
// gets a subgroup memory barrier before it, and the program runs whole guest warps.
// This is a memory barrier, not an execution barrier: it relies on the host running the subgroup
// in step, as AMD does. The Vulkan memory model does not guarantee it, and NVIDIA hosts, whose
// threads can drift apart within a subgroup, may still read the old value.
void WarpSharedOrderPass(IR::Program& program) {
    if (program.shared_memory_size == 0) {
        return; // no shared memory: nothing to order (every graphics program)
    }
    // One sweep over the instructions: what is pending after an access depends on the access
    // alone, so a barrier after a block's first access is decided here, and a block with an
    // access leaves a fixed state. Only the first access depends on the predecessors.
    const size_t num_blocks{program.blocks.size()};
    std::vector<BlockOrder> orders(num_blocks);
    std::unordered_map<const IR::Block*, size_t> block_index;
    block_index.reserve(num_blocks);
    for (size_t index = 0; index < num_blocks; ++index) {
        IR::Block* const block{program.blocks[index]};
        block_index.emplace(block, index);
        BlockOrder& order{orders[index]};
        Pending pending{Pending::None};
        for (auto it = block->begin(); it != block->end(); ++it) {
            const Access access{Classify(it->GetOpcode())};
            if (access == Access::None) {
                continue;
            }
            if (order.first_access == Access::None) {
                order.first = it;
                order.first_access = access;
            } else if (NeedsBarrier(access, pending)) {
                block->PrependNewInst(it, IR::Opcode::SubgroupSharedMemoryBarrier);
                program.info.orders_warp_shared_memory = true;
            }
            pending = After(access);
        }
        order.out = pending;
    }
    // What reaches each block: blocks without an access pass on what reaches them.
    std::vector<Pending> pending_in(num_blocks, Pending::None);
    const auto in_of = [&](const IR::Block& block) {
        Pending pending{Pending::None};
        for (const IR::Block* const pred : block.ImmPredecessors()) {
            const auto it{block_index.find(pred)};
            if (it != block_index.end()) {
                pending = std::max(pending, orders[it->second].out);
            }
        }
        return pending;
    };
    for (bool changed = true; changed;) {
        changed = false;
        for (size_t index = 0; index < num_blocks; ++index) {
            const Pending in{in_of(*program.blocks[index])};
            pending_in[index] = in;
            BlockOrder& order{orders[index]};
            if (order.first_access == Access::None && order.out != in) {
                order.out = in;
                changed = true;
            }
        }
    }
    for (size_t index = 0; index < num_blocks; ++index) {
        const BlockOrder& order{orders[index]};
        if (order.first_access != Access::None && NeedsBarrier(order.first_access, pending_in[index])) {
            program.blocks[index]->PrependNewInst(order.first, IR::Opcode::SubgroupSharedMemoryBarrier);
            program.info.orders_warp_shared_memory = true;
        }
    }
}

} // namespace Shader::Optimization
