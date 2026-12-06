// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

// Task/mesh output of the provenance recorder (nx2_prov.h): KosmicKrisp has no mesh queries, so
// task and mesh programs selected by EDEN_NX2_PROV_MESH (read once; "1" = every one, or a comma
// list of hex program hashes; needs EDEN_NX2_PROV) are built with Info::mesh_trace, a storage
// buffer after every other descriptor where each workgroup counts what it emitted
// (shader_info.h MESH_TRACE_*). The variant changes the SPIR-V: use a separate pipeline cache.
// While a window is open each traced draw gets its own host-visible slot, read back without
// waiting once its command buffer completed: a "mtd" record at the draw, a "mt" record with the
// counts and the per-workgroup records ("wgr", EDEN_NX2_PROV_MESH_WG) when they arrive, in the
// window or its drain; a "mtlost" record at the file's close counts the slots never read.
// Outside a window the draws share a dummy slot that records nothing.

#include <array>
#include <optional>

#include "common/common_types.h"
#include "video_core/renderer_vulkan/vk_staging_buffer_pool.h"

namespace Vulkan {

class BufferCacheRuntime;
class Scheduler;

namespace ProvMesh {

/// Whether the task or mesh program with this hash gets the trace buffer.
bool TraceShader(u64 hash);

/// The trace buffer (Shader::MESH_TRACE_BYTES at its offset) of the draw being configured with
/// these program hashes, shared by its task and mesh stage.
StagingBufferRef Acquire(BufferCacheRuntime& runtime, const std::array<u64, 6>& hashes);

/// A task/mesh draw of `groups` task workgroups (nullopt: only the GPU knows them) is recorded
/// now; claims the slot of its Acquire (none if its pipeline is not traced).
void OnDraw(const std::array<u64, 6>& hashes, std::optional<u32> groups);

/// Right after each render pass ends: makes the trace writes of its draws host-visible.
void OnRenderPassEnd(Scheduler& scheduler);

} // namespace ProvMesh
} // namespace Vulkan
