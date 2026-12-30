// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2019 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <algorithm>
#include <array>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <thread>
#include <type_traits>
#include <unordered_set>
#include <utility>
#include <vector>
#include <atomic>
#include <bit>
#include <cstring>
#include <string>
#include <unordered_map>
#include <numeric>
#include "common/alignment.h"
#include "common/cityhash.h"
#include "common/nx2_direct_hook.h"
#include "common/nx2_mem_census.h"
#include "common/scope_exit.h"
#include "common/sound_hold.h"
#include "common/fs/fs.h"
#include "common/fs/path_util.h"
#include "common/thread_worker.h"
#include "core/core.h"
#include "shader_recompiler/frontend/ir/program.h"
#include "shader_recompiler/backend/spirv/emit_spirv.h"
#include "shader_recompiler/environment.h"
#include "shader_recompiler/frontend/maxwell/control_flow.h"
#include "shader_recompiler/frontend/maxwell/translate_program.h"
#include "shader_recompiler/ir_opt/passes.h"
#include "shader_recompiler/program_header.h"
#include "video_core/dirty_flags.h"
#include "video_core/draw_prep.h"
#include "video_core/engines/kepler_compute.h"
#include "video_core/engines/maxwell_3d.h"
#include "core/file_sys/romfs.h"
#include "core/file_sys/vfs/vfs.h"
#include "video_core/memory_manager.h"
#include "video_core/renderer_vulkan/nx2_never_loaded_check.h"
#include "video_core/renderer_vulkan/fixed_pipeline_state.h"
#include "video_core/renderer_vulkan/maxwell_to_vk.h"
#include "video_core/renderer_vulkan/nx2_prov_mesh.h"
#include "video_core/renderer_vulkan/pipeline_helper.h"
#include "video_core/renderer_vulkan/pipeline_statistics.h"
#include "video_core/renderer_vulkan/vk_compute_pipeline.h"
#include "video_core/renderer_vulkan/vk_descriptor_pool.h"
#include "video_core/renderer_vulkan/nx2_write_bound_check.h"
#include "video_core/dma_pusher.h"
#include "video_core/renderer_vulkan/vk_pipeline_cache.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"
#include "video_core/renderer_vulkan/vk_shader_reuse.h"
#include "video_core/renderer_vulkan/vk_shader_util.h"
#include "video_core/renderer_vulkan/vk_state_tracker.h"
#include "video_core/renderer_vulkan/vk_update_descriptor.h"
#include "video_core/shader_cache.h"
#include "video_core/shader_precache/shader_precache.h"
#include "video_core/shader_environment.h"
#include "video_core/shader_handle_program.h"
#include "video_core/shader_notify.h"
#include "video_core/vulkan_common/vulkan_device.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"
#include "video_core/gpu_logging/gpu_logging.h"
#include "video_core/nx2_bind_diag.h"
#include "video_core/nx2_direct.h"
#include "video_core/nx2_pipeline_log.h"
#include "shader_recompiler/backend/nvn_storage_descriptor.h"

#ifdef __ANDROID__
#include "../../android/app/src/main/jni/android_settings.h"
#endif
#ifdef __APPLE__
#include <cerrno>
#include <cstdio>
#include <copyfile.h>
#include <dlfcn.h>
#include <mach-o/dyld.h>
#include <sys/clonefile.h>
#include <sys/xattr.h>
#include <unistd.h>
#endif

#include "video_core/renderer_vulkan/nx2_paper_cover.inc"

namespace Vulkan {

namespace {
/// Memory census: live pipelines and their own Shader::Info copies (one per compute pipeline;
/// graphics pipelines share their shaders' infos, ReusableShaders::infos).
void PublishPipelineCensus(size_t graphics, size_t compute) noexcept {
    namespace MC = Common::MemCensus;
    MC::Set(MC::Gauge::GraphicsPipelines, graphics);
    MC::Set(MC::Gauge::ComputePipelines, compute);
    MC::Set(MC::Gauge::PipelineInfoBytes, compute * sizeof(Shader::Info));
}

/// Nx2Diag: a draw dropped because its graphics pipeline's environments could not be built.
void NoteGraphicsPipelineRejected(u64 hash, std::string_view error) {
    VideoCommon::Nx2Diag::NoteKey(
        VideoCommon::Nx2Diag::Counter::GraphicsRejected, hash,
        [&] { return fmt::format("pipe:{:016x}", hash); },
        [&] { return fmt::format("graphics pipeline not built, draw dropped: {}", error); });
}

/// Nx2Diag: a shader whose global accesses the storage pass could not trace to a pointer. With
/// no buffer the backend can route them to, its loads read 0 and its stores are dropped (always
/// counted); routed to a bound buffer at run time, they likely work (EDEN_NX2_DIAG=1 only).
/// stage: the program index, or -1 for compute.
void NoteUntrackedShader(const Shader::Info& info, u64 hash, int stage) {
    if (info.untracked_global_accesses == 0) {
        return;
    }
    const size_t routable = Shader::Backend::RoutableStorageBuffers(info);
    VideoCommon::Nx2Diag::Note(routable == 0 ? VideoCommon::Nx2Diag::Counter::UntrackedShaders
                                             : VideoCommon::Nx2Diag::Counter::UntrackedRouted,
                               [&] {
        return fmt::format("{} shader {:016x}: {} untracked global accesses ({} stores/atomics), "
                           "fallback {}",
                           stage < 0 ? std::string{"compute"} : fmt::format("stage {}", stage),
                           hash, info.untracked_global_accesses, info.untracked_global_stores,
                           routable == 0 ? std::string{"none (loads read 0, stores dropped)"}
                           : info.native_global_bounds
                               ? fmt::format("nearest of {} candidate pointers", routable)
                               : fmt::format("search of {} NVN buffers", routable));
    });
}

using Shader::Backend::SPIRV::EmitSPIRV;
using Shader::Maxwell::ConvertLegacyToGeneric;
using Shader::Maxwell::GenerateGeometryPassthrough;
using Shader::Maxwell::MergeDualVertexPrograms;
using Shader::Maxwell::TranslateProgram;
using VideoCommon::ComputeEnvironment;
using VideoCommon::FileEnvironment;
using VideoCommon::GenericEnvironment;
using VideoCommon::GraphicsEnvironment;

constexpr u32 CACHE_VERSION_SHARED = 45; // 45: as DIRECT 48; 44: as DIRECT 47; 43: as DIRECT 46; 42: round 11 (as CACHE_VERSION_DIRECT 45); 41: forkfix-shader A13 (BFE/F2I/R2P/phi-operand/local-memory fixes, IMAD/USHF/LEA write counts); 40: fix-shader (S1 IR fixes, S2 native lowering coverage); 39: pipeline keys without the D3 table masks (D4); 38: mf-op634 (HSETP2 with a cbuf operand); 37: mf-int6 (mf-ivy lowering fixes, mf-diag2, mf-exits); 36: table holders behind a phi with constant arms (mf-ivy); 35: mf-int5; 34: graphics storage buffers behind table-loaded pointers (mf-int4); 33: mf-int3b; 31: unified write bounds (mf-int2b); 28 mf-veg2, 29 mf-veg-safe, 30 mf-nscrash, 32 mf-veg3
/// Direct guest memory (direct storage buffers, on with the hypervisor) translates storage
/// buffer offsets against host bases (Shader::HostTranslateInfo::storage_host_bases): its own
/// files (vulkan_direct.bin, vulkan_pipelines_direct.bin) and version, so runs with and without
/// it don't invalidate each other's caches. 39: host bases (D2 stage 1; 38 is mf-op634's).
/// 40: D3 address table loads of read-only storage buffers (Shader::HostTranslateInfo::d3_table).
/// 41: D3 masks in the pipeline keys. mf-op634's HSETP2 fix needs no bump here: the programs it
/// changes were rejected before (never in a pipeline cache file; pipelines are translated again
/// at load).
/// 42: D3 address table deleted (D4: no table loads, no D3 masks in the pipeline keys).
/// 43: fix-shader (S1 IR fixes, S2 native lowering changes: the cache stores lowered code).
/// 44: forkfix-shader A13 (BFE fold, F2I saturation, immediate R2P, immediate phi operands,
/// clamped local memory index, lowering write counts for IMAD/USHF/uniform LEA).
/// 45: round 11: the upstream shader ports (bounded native task/mesh outputs f88912be14, shared
/// loads after warp-synchronous stores 42f94b8d7e, loaded pointers competing with a paired cbuf
/// pointer b8d81e2097, untracked 32-bit global atomics 59861d9ef8, MUFU's sign df9d318921), lane
/// G (empty texture descriptor as 2D dbf839e58f, root tables 1-7 be846a2154, 64 storage buffers a
/// stage 482a796a44, passthrough/geometry outputs within device limits 197d16cced) and the mesh
/// program without a task program keyed with SET_MESH_INIT_SHADER as 0 (9351d8970a: a key
/// field changes meaning, so the oldest version below follows).
/// 46: shader arithmetic, native lowering, attribute and storage-image translation fixes.
/// 47: root tables, native high local memory, tessellation and additional native lowering forms.
/// 48: native 64/128-bit stores of RZ at register plus uniform addresses store zeros.
constexpr u32 CACHE_VERSION_DIRECT = 48;
/// The oldest version whose record file a build of the versions above keeps. A record holds
/// the lowered programs, the answers translation got from guest state, and the pipeline key;
/// it is translated again when it loads, so a file survives changes of translation output
/// (IR, SPIR-V): its driver compiles then run at boot instead of in play.
/// Bump the version above for every change of translation output, as before. Raise the
/// number below to that new version (the files are then deleted) when an old record would
/// be read or used wrongly, or be dead weight:
///  - the record or a pipeline key (FixedPipelineState) changes layout, or a key field or
///    what a program hash covers changes meaning;
///  - a value records store is numbered, encoded or derived differently (Shader::Stage,
///    TextureType, ReplaceConstant and TexturePixelFormat values, the last being
///    VideoCore::Surface::PixelFormat's; the constant buffer keys; how a texture's type or
///    format is found; the lowered code's header and address map);
///  - translation starts asking a question whose missing answer is not an error
///    (FileEnvironment::GetReplaceConstBuffer);
///  - the native lowering changes for most programs: their keys are hashes of the lowered
///    code, so the old records could never match again and would only be built at boot.
/// A record translation can no longer rebuild fails alone and its recapture takes its place
/// (LoadDiskResources). An older build deletes a file a newer one has loaded (the header is
/// stamped): it cannot know what the newer records mean. Not handled: builds of several
/// versions taking turns on one file can leave a usable record behind an unusable later one
/// (only the last later record of a key is tried); play then captures the key again.
constexpr u32 CACHE_OLDEST_SHARED = 42;
constexpr u32 CACHE_OLDEST_DIRECT = 45;
// Functions, not namespace-scope constants: the GUI applies nx2_switches.txt in main(), after
// static initialization, and Nx2Direct::Enabled() keeps the first answer for the process.
u32 CacheVersion() {
    return VideoCommon::Nx2Direct::Enabled() ? CACHE_VERSION_DIRECT : CACHE_VERSION_SHARED;
}
u32 OldestCacheVersion() {
    return VideoCommon::Nx2Direct::Enabled() ? CACHE_OLDEST_DIRECT : CACHE_OLDEST_SHARED;
}
const char* CacheSuffix() {
    return VideoCommon::Nx2Direct::Enabled() ? "_direct" : "";
}
constexpr size_t VULKAN_CACHE_FLUSH_PIPELINES = 128;
constexpr size_t VULKAN_CACHE_FLUSH_MIN_SECONDS = 30;
/// A disk load whose driver compiles took this long compiled new pipelines into the driver
/// cache: it saves the cache when they are done. M5 Max, MKW (1.3k pipelines): about 1.5 s with
/// every compile a cache hit, 27 s with cold KK archives.
constexpr long long DISK_BATCH_SNAPSHOT_SECONDS = 5;
constexpr std::array<char, 8> VULKAN_CACHE_MAGIC_NUMBER{'y', 'u', 'z', 'u', 'v', 'k', 'c', 'h'};

template <typename Container>
auto MakeSpan(Container& container) {
    return std::span(container.data(), container.size());
}

Shader::OutputTopology MaxwellToOutputTopology(Maxwell::PrimitiveTopology topology) {
    switch (topology) {
    case Maxwell::PrimitiveTopology::Points:
        return Shader::OutputTopology::PointList;
    case Maxwell::PrimitiveTopology::LineStrip:
        return Shader::OutputTopology::LineStrip;
    default:
        return Shader::OutputTopology::TriangleStrip;
    }
}

Shader::CompareFunction MaxwellToCompareFunction(Maxwell::ComparisonOp comparison) {
    switch (comparison) {
    case Maxwell::ComparisonOp::Never_D3D:
    case Maxwell::ComparisonOp::Never_GL:
        return Shader::CompareFunction::Never;
    case Maxwell::ComparisonOp::Less_D3D:
    case Maxwell::ComparisonOp::Less_GL:
        return Shader::CompareFunction::Less;
    case Maxwell::ComparisonOp::Equal_D3D:
    case Maxwell::ComparisonOp::Equal_GL:
        return Shader::CompareFunction::Equal;
    case Maxwell::ComparisonOp::LessEqual_D3D:
    case Maxwell::ComparisonOp::LessEqual_GL:
        return Shader::CompareFunction::LessThanEqual;
    case Maxwell::ComparisonOp::Greater_D3D:
    case Maxwell::ComparisonOp::Greater_GL:
        return Shader::CompareFunction::Greater;
    case Maxwell::ComparisonOp::NotEqual_D3D:
    case Maxwell::ComparisonOp::NotEqual_GL:
        return Shader::CompareFunction::NotEqual;
    case Maxwell::ComparisonOp::GreaterEqual_D3D:
    case Maxwell::ComparisonOp::GreaterEqual_GL:
        return Shader::CompareFunction::GreaterThanEqual;
    case Maxwell::ComparisonOp::Always_D3D:
    case Maxwell::ComparisonOp::Always_GL:
        return Shader::CompareFunction::Always;
    }
    UNIMPLEMENTED_MSG("Unimplemented comparison op={}", comparison);
    return {};
}

Shader::AttributeType CastAttributeType(const FixedPipelineState::VertexAttribute& attr) {
    if (attr.enabled == 0) {
        return Shader::AttributeType::Disabled;
    }
    switch (attr.Type()) {
    case Maxwell::VertexAttribute::Type::UnusedEnumDoNotUseBecauseItWillGoAway:
        ASSERT_MSG(false, "Invalid vertex attribute type!");
        return Shader::AttributeType::Disabled;
    case Maxwell::VertexAttribute::Type::SNorm:
    case Maxwell::VertexAttribute::Type::UNorm:
    case Maxwell::VertexAttribute::Type::Float:
        return Shader::AttributeType::Float;
    case Maxwell::VertexAttribute::Type::SInt:
        return Shader::AttributeType::SignedInt;
    case Maxwell::VertexAttribute::Type::UInt:
        return Shader::AttributeType::UnsignedInt;
    case Maxwell::VertexAttribute::Type::UScaled:
        return Shader::AttributeType::UnsignedScaled;
    case Maxwell::VertexAttribute::Type::SScaled:
        return Shader::AttributeType::SignedScaled;
    }
    return Shader::AttributeType::Float;
}

Shader::AttributeType AttributeType(const FixedPipelineState& state, size_t index) {
    switch (state.DynamicAttributeType(index)) {
    case 0:
        return Shader::AttributeType::Disabled;
    case 1:
        return Shader::AttributeType::Float;
    case 2:
        return Shader::AttributeType::SignedInt;
    case 3:
        return Shader::AttributeType::UnsignedInt;
    }
    return Shader::AttributeType::Disabled;
}

Shader::InputTopology MaxwellToInputTopology(Maxwell::PrimitiveTopology topology) {
    switch (topology) {
    case Maxwell::PrimitiveTopology::Points:
        return Shader::InputTopology::Points;
    case Maxwell::PrimitiveTopology::Lines:
    case Maxwell::PrimitiveTopology::LineLoop:
    case Maxwell::PrimitiveTopology::LineStrip:
        return Shader::InputTopology::Lines;
    case Maxwell::PrimitiveTopology::Triangles:
    case Maxwell::PrimitiveTopology::TriangleStrip:
    case Maxwell::PrimitiveTopology::TriangleFan:
    case Maxwell::PrimitiveTopology::Quads:
    case Maxwell::PrimitiveTopology::QuadStrip:
    case Maxwell::PrimitiveTopology::Polygon:
    case Maxwell::PrimitiveTopology::Patches:
        return Shader::InputTopology::Triangles;
    case Maxwell::PrimitiveTopology::LinesAdjacency:
    case Maxwell::PrimitiveTopology::LineStripAdjacency:
        return Shader::InputTopology::LinesAdjacency;
    case Maxwell::PrimitiveTopology::TrianglesAdjacency:
    case Maxwell::PrimitiveTopology::TriangleStripAdjacency:
        return Shader::InputTopology::TrianglesAdjacency;
    }
    return {};
}

Shader::TessPrimitive MaxwellToTessPrimitive(u32 raw) {
    switch (static_cast<Maxwell::Tessellation::DomainType>(raw)) {
    case Maxwell::Tessellation::DomainType::Isolines:
        return Shader::TessPrimitive::Isolines;
    case Maxwell::Tessellation::DomainType::Triangles:
        return Shader::TessPrimitive::Triangles;
    case Maxwell::Tessellation::DomainType::Quads:
        return Shader::TessPrimitive::Quads;
    }
    ASSERT(false);
    return Shader::TessPrimitive::Triangles;
}

Shader::TessSpacing MaxwellToTessSpacing(u32 raw) {
    switch (static_cast<Maxwell::Tessellation::Spacing>(raw)) {
    case Maxwell::Tessellation::Spacing::Integer:
        return Shader::TessSpacing::Equal;
    case Maxwell::Tessellation::Spacing::FractionalOdd:
        return Shader::TessSpacing::FractionalOdd;
    case Maxwell::Tessellation::Spacing::FractionalEven:
        return Shader::TessSpacing::FractionalEven;
    }
    ASSERT(false);
    return Shader::TessSpacing::Equal;
}

// The fixed pipeline state of a task/mesh pipeline without what differs between pipelines the
// driver builds alike: the bytes past the key's size, the vertex attribute types (no vertex
// input; MaskMeshAttributes), the blend words past the last bound colour target (not part of
// the create) and the driver version a record was written under. The states a title draws its
// task/mesh pipelines with are few in this form (OoT: 51 states of 394 records are 9).
FixedPipelineState MeshClassState(const FixedPipelineState& state,
                                  const DynamicFeatures& features) {
    FixedPipelineState result{};
    std::memcpy(&result, &state, state.Size());
    result.driver_id = features.driver_id;
    result.driver_version = features.driver_version;
    if (result.dynamic_vertex_input != 0) {
        result.attribute_types = 0;
    }
    size_t num_targets{};
    for (size_t index = 0; index < Maxwell::NumRenderTargets; ++index) {
        if (result.color_formats[index] != 0) {
            num_targets = index + 1;
        }
    }
    for (size_t index = num_targets; index < Maxwell::NumRenderTargets; ++index) {
        result.attachments[index].raw = 0;
    }
    return result;
}

// Identity of a task/mesh pipeline: its programs as its key holds them and its MeshClassState.
u64 MeshPipelineIdentity(const std::array<u64, 6>& unique_hashes,
                         const FixedPipelineState& class_state) {
    return Common::CityHash64WithSeed(reinterpret_cast<const char*>(unique_hashes.data()),
                                      sizeof(unique_hashes), class_state.Hash());
}

// What translation and SPIR-V emission read of a pipeline key, plus the settings they read
// (see vk_shader_reuse.h). MakeRuntimeInfo and the layer passthrough only get this key, so
// nothing they use can be left out of it. A field is only filled when a stage of the pipeline
// reads it: pipelines differing in state their shaders ignore then share the shaders.
ShaderTranslationKey MakeShaderTranslationKey(const GraphicsPipelineCacheKey& pipeline_key,
                                              const Device& device, bool mesh = false) {
    const FixedPipelineState& state{pipeline_key.state};
    const bool has_tessellation_eval{pipeline_key.unique_hashes[3] != 0};
    const bool has_geometry{pipeline_key.unique_hashes[4] != 0};
    const bool has_fragment{pipeline_key.unique_hashes[5] != 0};

    ShaderTranslationKey key{};
    key.unique_hashes = pipeline_key.unique_hashes;
    key.input_topology = MaxwellToInputTopology(state.topology);
    key.passthrough_topology = MaxwellToOutputTopology(state.topology);
    key.convert_depth_mode = state.ndc_minus_one_to_one != 0;
    key.force_early_z = state.early_z != 0;
    key.y_negate = state.y_negate != 0;

    if (state.dynamic_vertex_input) {
        for (size_t index = 0; index < Maxwell::NumVertexAttributes; ++index) {
            key.generic_input_types[index] = AttributeType(state, index);
        }
    } else {
        std::ranges::transform(state.attributes, key.generic_input_types.begin(),
                               &CastAttributeType);
    }
    // A fixed point size is written by the last vertex stage when points are drawn, by a
    // geometry stage that outputs points (a generated passthrough one outputs what is drawn) and
    // by a mesh stage that outputs points (its topology is the program's: any mesh pipeline).
    if (key.input_topology == Shader::InputTopology::Points || has_geometry || mesh) {
        key.point_size = state.point_size;
    }
    if (state.xfb_enabled) {
        if (device.IsExtTransformFeedbackSupported()) {
            key.xfb_enabled = true;
            key.xfb_state = state.xfb_state;
        } else {
            LOG_WARNING(Render_Vulkan, "XFB requested in pipeline key but device lacks VK_EXT_transform_feedback; ignoring XFB decorations");
        }
    }
    if (has_tessellation_eval) {
        key.tess_clockwise = state.tessellation_clockwise != 0;
        key.tess_primitive = MaxwellToTessPrimitive(state.tessellation_primitive.Value());
        key.tess_spacing = MaxwellToTessSpacing(state.tessellation_spacing);
    }
    if (has_fragment) {
        key.alpha_test_func = MaxwellToCompareFunction(
            state.UnpackComparisonOp(state.alpha_test_func.Value()));
        key.alpha_test_reference = state.alpha_test_ref;
        key.dual_source_blend = state.attachment0_dual_source_blend != 0;
        // EDEN_NX2_FRAG_DEPTH_D24=1 (off by default until a frame comparison; upstream
        // 047de9468d): a guest Z24 depth buffer rounds shader-written depth to 24 bits, a host
        // without D24 (Apple GPUs: D32) doesn't, so depths a few ULPs apart (two passes summing
        // a position in different orders) fail an equal test. Rounds FragDepth to the D24 grid.
        static const bool frag_depth_d24 = [] {
            const char* const value = std::getenv("EDEN_NX2_FRAG_DEPTH_D24");
            return value != nullptr && value[0] == '1';
        }();
        if (frag_depth_d24 && state.depth_enabled != 0 && !device.SupportsD24DepthBuffer()) {
            const auto zeta{static_cast<Tegra::DepthFormat>(state.depth_format.Value())};
            key.quantize_frag_depth_d24 = zeta == Tegra::DepthFormat::Z24_UNORM_S8_UINT ||
                                          zeta == Tegra::DepthFormat::X8Z24_UNORM ||
                                          zeta == Tegra::DepthFormat::S8Z24_UNORM ||
                                          zeta == Tegra::DepthFormat::V8Z24_UNORM;
        }
    }

    const auto& resolution{Settings::values.resolution_info};
    key.resolution_up_scale = resolution.up_scale;
    key.resolution_down_shift = resolution.down_shift;
    key.rescaling_active = resolution.active;
    key.renderer_debug = Settings::values.renderer_debug.GetValue();
    key.disable_shader_loop_safety_checks =
        Settings::values.disable_shader_loop_safety_checks.GetValue();
    key.fix_bloom_effects = Settings::values.fix_bloom_effects.GetValue();
    return key;
}

void SetTransformFeedback(Shader::RuntimeInfo& info, const ShaderTranslationKey& key) {
    if (key.xfb_enabled) {
        auto [varyings, count] = VideoCommon::MakeTransformFeedbackVaryings(key.xfb_state);
        info.xfb_varyings = varyings;
        info.xfb_count = count;
    }
}

// Switch 2 geometry shaders may write all 32 generic outputs next to Position and Layer: 133
// components where Vulkan devices allow 128 (maxGeometryOutputComponents). Drops the outputs the
// fragment shader never reads; skipped where that can't be told (legacy, indexed, XFB) and for a
// passthrough shader the host runs natively (upstream d514ee0665).
void PruneUnreadGeometryOutputs(Shader::IR::Program& geometry, const Shader::IR::Program& fragment,
                                const ShaderTranslationKey& key, bool native_passthrough) {
    const Shader::Info& fs{fragment.info};
    Shader::VaryingState& stores{geometry.info.stores};
    if (fragment.stage != Shader::Stage::Fragment || key.xfb_enabled ||
        (geometry.is_geometry_passthrough && native_passthrough) || fs.loads_indexed_attributes ||
        fs.loads.Legacy() || stores.Legacy()) {
        return;
    }
    for (size_t index = 0; index < Shader::IR::NUM_GENERICS; ++index) {
        if (!fs.loads.Generic(index)) {
            for (size_t element = 0; element < 4; ++element) {
                stores.Set(Shader::IR::Attribute::Generic0X + index * 4 + element, false);
            }
        }
    }
}

Shader::RuntimeInfo MakeRuntimeInfo(std::span<const Shader::IR::Program> programs,
                                    const ShaderTranslationKey& key,
                                    const Shader::IR::Program& program,
                                    const Shader::IR::Program* previous_program) {
    Shader::RuntimeInfo info;
    if (previous_program) {
        info.previous_stage_stores = previous_program->info.stores;
        info.previous_stage_legacy_stores_mapping = previous_program->info.legacy_stores_mapping;
        if (previous_program->is_geometry_passthrough) {
            info.previous_stage_stores.mask |= previous_program->info.passthrough.mask;
        }
    } else {
        info.previous_stage_stores.mask.set();
    }
    if (previous_program && previous_program->stage == Shader::Stage::Mesh) {
        for (const u32 line : previous_program->mesh.primitive_lines) {
            const auto attribute{static_cast<Shader::IR::Attribute>(line)};
            if (Shader::IR::IsGeneric(attribute)) {
                info.per_primitive_generics.set(Shader::IR::GenericAttributeIndex(attribute));
            }
        }
    }
    const Shader::Stage stage{program.stage};
    const bool has_geometry{key.unique_hashes[4] != 0 && !programs[4].is_geometry_passthrough};
    const float point_size{std::bit_cast<float>(key.point_size)};
    switch (stage) {
    case Shader::Stage::VertexB:
        if (!has_geometry) {
            if (key.input_topology == Shader::InputTopology::Points) {
                info.fixed_state_point_size = point_size;
            }
            SetTransformFeedback(info, key);
            info.convert_depth_mode = key.convert_depth_mode;
        }
        info.generic_input_types = key.generic_input_types;
        break;
    case Shader::Stage::TessellationEval:
        info.tess_clockwise = key.tess_clockwise;
        info.tess_primitive = key.tess_primitive;
        info.tess_spacing = key.tess_spacing;
        break;
    case Shader::Stage::Mesh:
        info.convert_depth_mode = key.convert_depth_mode;
        // A mesh program that outputs points writes the fixed point size (upstream a10e5f5569).
        if (program.mesh.topology == 0) {
            info.fixed_state_point_size = point_size;
        }
        break;
    case Shader::Stage::Geometry:
        if (program.output_topology == Shader::OutputTopology::PointList) {
            info.fixed_state_point_size = point_size;
        }
        SetTransformFeedback(info, key);
        info.convert_depth_mode = key.convert_depth_mode;
        break;
    case Shader::Stage::Fragment:
        info.alpha_test_func = key.alpha_test_func;
        info.alpha_test_reference = std::bit_cast<float>(key.alpha_test_reference);
        info.dual_source_blend = key.dual_source_blend;
        info.quantize_frag_depth_d24 = key.quantize_frag_depth_d24;
        break;
    default:
        break;
    }
    info.input_topology = key.input_topology;
    info.force_early_z = key.force_early_z;
    info.y_negate = key.y_negate;
    return info;
}

// EDEN_NX2_DUMP_MESH_SPV=<dir>: write the SPIR-V of every stage of task/mesh pipelines as
// <pipeline hash>-<stage>-<program hash>.spv, to develop the driver side offline.
void DumpMeshSpirv(u64 pipeline_hash, u64 shader_hash, Shader::Stage stage,
                   std::span<const u32> code) {
    static const char* const directory{std::getenv("EDEN_NX2_DUMP_MESH_SPV")};
    if (directory == nullptr) {
        return;
    }
    const std::string_view name{stage == Shader::Stage::Task       ? "task"
                                : stage == Shader::Stage::Mesh     ? "mesh"
                                : stage == Shader::Stage::Fragment ? "frag"
                                                                   : "other"};
    const std::filesystem::path folder{directory};
    std::error_code error;
    std::filesystem::create_directories(folder, error);
    const auto path{folder / fmt::format("{:016x}-{}-{:016x}.spv", pipeline_hash, name, shader_hash)};
    if (std::filesystem::exists(path, error)) {
        return;
    }
    std::ofstream file(path, std::ios::binary);
    file.write(reinterpret_cast<const char*>(code.data()),
               static_cast<std::streamsize>(code.size_bytes()));
    LOG_INFO(Render_Vulkan, "Task/mesh SPIR-V dumped to {}", path.string());
}

#ifdef NX2_COH_DIAG
// DIAG builds, EDEN_NX2_DUMP_GS_SPV=<dir>: the SPIR-V of every stage of pipelines with a geometry
// stage, before the driver lowers it, as <pipeline hash>-<stage>-<program hash>.spv.
void DiagDumpGeometrySpirv(u64 pipeline_hash, u64 shader_hash, Shader::Stage stage,
                           std::span<const u32> code) {
    static const char* const directory{std::getenv("EDEN_NX2_DUMP_GS_SPV")};
    if (directory == nullptr) {
        return;
    }
    const std::string_view name{stage == Shader::Stage::Geometry   ? "geom"
                                : stage == Shader::Stage::Fragment ? "frag"
                                : stage == Shader::Stage::VertexB  ? "vert"
                                                                   : "other"};
    const std::filesystem::path folder{directory};
    std::error_code error;
    std::filesystem::create_directories(folder, error);
    const auto path{folder / fmt::format("{:016x}-{}-{:016x}.spv", pipeline_hash, name, shader_hash)};
    if (std::filesystem::exists(path, error)) {
        return;
    }
    std::ofstream file(path, std::ios::binary);
    file.write(reinterpret_cast<const char*>(code.data()),
               static_cast<std::streamsize>(code.size_bytes()));
}
#endif

#ifdef __APPLE__
// A title without its own pipeline file starts from the copy the app bundle ships
// (Contents/Resources/shader-seed/<title id>/<file name>): the disk load translates those
// pipelines at boot and their driver compiles run in the background from there, instead of
// one by one when a scene first draws them (cold OoT: ~750 runtime builds, 26-69 s of
// scheduler waits). Only the emulator's own file: the driver's caches are device-specific.
// A user file with content is never replaced and nothing is written into the bundle.
void SeedPipelineFile(u64 title_id, const std::filesystem::path& filename,
                      u32 oldest_cache_version, u32 cache_version) {
    std::error_code ec;
    const auto user_size = std::filesystem::file_size(filename, ec);
    const bool user_exists = !ec;
    if (user_exists && user_size != 0) {
        LOG_INFO(Render_Vulkan, "shader seed: not used, {} exists", filename.string());
        return;
    }
    const auto seed = Common::FS::GetBundleDirectory() / "Contents/Resources/shader-seed" /
                      fmt::format("{:016x}", title_id) / filename.filename();
    if (!std::filesystem::is_regular_file(seed, ec)) {
        LOG_INFO(Render_Vulkan, "shader seed: no seed at {}", seed.string());
        return;
    }
    // A seed of a version the loader does not keep would be copied only for it to delete.
    if (!VideoCommon::IsPipelineCacheHeader(seed, oldest_cache_version, cache_version)) {
        LOG_INFO(Render_Vulkan,
                 "shader seed: seed version mismatch at {} (header not version {} to {}), cold "
                 "start",
                 seed.string(), oldest_cache_version, cache_version);
        return;
    }
    // Filled beside the user file and published by a rename: the loader or a second instance
    // never sees a partial file.
    const auto temp = filename.parent_path() /
                      fmt::format("{}.seed.{}.tmp", filename.filename().string(), getpid());
    std::filesystem::remove(temp, ec);
    const auto fail = [&](std::string_view what, int error) {
        LOG_WARNING(Render_Vulkan, "shader seed: {} failed: {}", what, std::strerror(error));
        std::filesystem::remove(temp, ec);
    };
    // A clone where the volume can (APFS, same volume as the app), else a data-only copy. The
    // bundle's quarantine flag (a downloaded app) stays off the user's cache file.
    if (clonefile(seed.c_str(), temp.c_str(), CLONE_NOFOLLOW) == 0) {
        removexattr(temp.c_str(), "com.apple.quarantine", XATTR_NOFOLLOW);
    } else if (copyfile(seed.c_str(), temp.c_str(), nullptr, COPYFILE_DATA | COPYFILE_EXCL) != 0) {
        const int error = errno;
        fail(fmt::format("copy from {}", seed.string()), error);
        return;
    }
    // The clone keeps the bundle file's mode; new pipelines are appended to the file.
    std::filesystem::permissions(temp,
                                 std::filesystem::perms::owner_read |
                                     std::filesystem::perms::owner_write,
                                 std::filesystem::perm_options::add, ec);
    if (!user_exists) {
        if (renamex_np(temp.c_str(), filename.c_str(), RENAME_EXCL) != 0) {
            const int error = errno;
            fail(fmt::format("publish to {}", filename.string()), error);
            return;
        }
    } else {
        // An empty file is what a failed earlier write leaves: replaced only while still empty.
        // Another instance writing it between this check and the rename is not covered.
        const auto size_now = std::filesystem::file_size(filename, ec);
        if (ec || size_now != 0) {
            fail(fmt::format("replace of the empty {}", filename.string()),
                 ec ? ec.value() : EEXIST);
            return;
        }
        if (std::rename(temp.c_str(), filename.c_str()) != 0) {
            const int error = errno;
            fail(fmt::format("replace of the empty {}", filename.string()), error);
            return;
        }
    }
    const auto size = std::filesystem::file_size(filename, ec);
    LOG_INFO(Render_Vulkan, "shader seed: copied {} bytes from {}", ec ? 0 : size, seed.string());
}
#endif

size_t GetTotalPipelineWorkers() {
    const size_t max_core_threads =
        std::max<size_t>(static_cast<size_t>(std::thread::hardware_concurrency()), 2ULL) - 1ULL;
#ifdef __ANDROID__
    const int configured = AndroidSettings::values.pipeline_worker_count.GetValue();
    const int clamped = std::clamp(configured, 2, 8);
    const size_t desired = static_cast<size_t>(clamped);
    if (desired == 0) {
        return 1ULL;
    }
    return std::min(max_core_threads, desired);
#else
    return max_core_threads;
#endif
}

// On KosmicKrisp a few more than its compile slots: the work before its gate (NIR, MSL) stays
// bounded on 8/16 GB machines, and compiles a draw waits for still find a worker.
size_t GetPipelineWorkers(const Device& device) {
    const size_t total = GetTotalPipelineWorkers();
    const unsigned kk_slots = KosmicKrispCompileSlots();
    if (device.GetDriverID() != VK_DRIVER_ID_MESA_KOSMICKRISP || kk_slots == 0) {
        return total;
    }
    return std::min(total, std::max<size_t>(size_t{kk_slots} + 3, 4));
}

// Translation threads get half of the pipeline workers' count; driver compilation is queued
// on the pipeline workers.
size_t GetTotalTranslationWorkers() {
    return std::max<size_t>(1, GetTotalPipelineWorkers() / 2);
}

// EDEN_NX2_ASYNC_TRANSLATION (default 1): native (Switch 2) graphics pipelines are translated on
// the translation workers while the GPU thread waits for the result (QueueGraphicsTranslation).
// 0: on the GPU thread. Until 2026-12-04 the setting use_asynchronous_shaders decided this too.
bool AsyncTranslation() {
    static const bool on = [] {
        const char* const value = std::getenv("EDEN_NX2_ASYNC_TRANSLATION");
        return value == nullptr || value[0] != '0';
    }();
    return on;
}

// EDEN_NX2_TEST_BUILD_QOS=default: test boots on a busy machine only. The pipeline and translation
// workers run at the default QoS instead of utility, where a full machine starves them (20 s or
// more for a 1 s build). Not for timing or cold-start measurements. Read per game start.
Common::ThreadPlacement BuildPlacement() {
    const char* const value = std::getenv("EDEN_NX2_TEST_BUILD_QOS");
    return value != nullptr && std::string_view{value} == "default"
               ? Common::ThreadPlacement::Default
               : Common::ThreadPlacement::Background;
}

// Async shader building (setting async_shader_building):
// a native draw whose pipeline is still compiling is dropped when NativeDrawRejects allows it,
// instead of waiting for the build (0.2-1.2 s for a first use on a fresh cache). LOSSY: the object
// is missing until the pipeline is built (pop-in). Set per game start (PipelineCache).
bool skip_unbuilt_draws = false;

// Which unbuilt draws may be dropped. A dropped draw must not change what the game can observe,
// and may only leave a gap that the next frames fill:
// - Effects the game observes wait: memory or image writes and atomics, transform feedback,
//   rasterizer discard, and any target the guest has read back (TargetDrawnRejects).
//   Z-pass counting: a counted draw waits once the guest reported the count since its last
//   reset (`counted_observed`). Before that, the dropped draw makes the epoch carry one phantom
//   sample (SamplesStreamer::AddPhantomSamples): every report of the epoch comes after it, so
//   the difference of two reports (the occlusion test macro) is exact and a single report reads
//   at least 1 (visible), never 0 for the dropped draw.
// - Lasting or global damage waits: no depth test (full-screen, UI, post, atlas and LUT bakes),
//   stencil writes (a mask later draws test: dropping it can add content), a written target under
//   256x256 (LUTs, luminance chains), dual-source blending and a non-identity rt_control map (the
//   target slots are not certain).
// - Only colour draws: a draw without colour writes (depth prepass, shadow map, occlusion box)
//   waits. A dropped prepass exposes draws it normally hides; a shadow atlas is a cache updated
//   in parts, where a dropped refresh stays wrong until the region's next refresh.
// - Every target the draw writes (each colour slot with an enabled mask the fragment shader
//   stores, the depth/stencil target when written) must be rewritten every frame: fully cleared
//   earlier in this frame and written by a draw in the previous frame (`drawn_rejects`, slot or
//   NUM_RT: TextureCache::TargetDrawnRejects, which also rejects whenever the target the draw
//   will bind is not certain). A target made or first drawn this frame, not drawn last frame or
//   not cleared (a once-baked terrain, an atlas or cache updated in parts) keeps its draws.
// EDEN_NX2_ASYNC_SKIP_LEVEL=2 (the default; inexact) also drops, with every other rule kept
// (=1 keeps to the rules above):
// - draws without colour writes: a dropped depth prepass or shadow caster leaves the object (or
//   its shadow) out until the pipeline is built, as a dropped colour draw does. Their depth
//   target must be rewritten every frame like a colour target (above);
// - counted draws after a report of the count and counted draws under a GPU predicate: each
//   adds a phantom sample to the epoch's later reports, so a test over the dropped draw reads
//   visible, also when the real draw would have been hidden or predicated off (the game draws
//   something hidden for a few frames, or shows a flare a wall hides; counts read too high).
// Draw-level rejection reasons (bits 0-11); TextureCache::DrawnReject bits of a colour target
// follow at COLOR_TARGET_SHIFT, those of the depth/stencil target at DEPTH_TARGET_SHIFT. Every
// reason that applies is collected (the census counts first, any and sole reasons).
enum UnbuiltReject : u64 {
    RejectNotAttachmentOnly = 1ULL << 0, ///< storage/image writes (WritesOnlyAttachments false)
    RejectXfb = 1ULL << 1,
    RejectNoColorWrite = 1ULL << 2, ///< no colour write (depth-only, occlusion boxes)
    RejectStencilWrite = 1ULL << 3,
    RejectSmallTarget = 1ULL << 4, ///< a written target under 256x256, or pitch-linear
    RejectNoRaster = 1ULL << 5,
    RejectNoDepthTest = 1ULL << 6, ///< no zeta or depth test off
    RejectDualSource = 1ULL << 7,
    RejectNonIdentityMap = 1ULL << 8,
    RejectCountedObserved = 1ULL << 9, ///< Z-pass counted, a report since the guest's reset
};
constexpr u32 NUM_DRAW_REJECTS = 10;
constexpr u32 COLOR_TARGET_SHIFT = 16;
constexpr u32 DEPTH_TARGET_SHIFT = 32;

// Whether a draw with these registers writes colour slot `index`: an enabled mask, a target, and
// a fragment shader that stores the colour.
bool WritesColorSlot(const Tegra::Engines::Maxwell3D::Regs& regs, u32 stored_colors, u32 index) {
    const auto& mask = regs.color_mask[regs.color_mask_common ? 0 : index];
    return (mask.raw & 0x1111) != 0 && ((stored_colors >> index) & 1) != 0 &&
           regs.rt[index].format != Tegra::RenderTargetFormat::NONE;
}

// The colour slots the pipeline's fragment shader stores.
u32 StoredColors(const GraphicsPipeline& pipeline) {
    const auto infos = pipeline.StageInfos();
    const auto& stores = infos.back().stores_frag_color;
    u32 stored = 0;
    for (u32 index = 0; index < stores.size(); ++index) {
        stored |= u32{stores[index]} << index;
    }
    return stored;
}

// What the draw's programs and pipeline key say, for NativeDrawRejects.
struct ProgramFacts {
    bool only_attachments; ///< no storage or image writes
    bool xfb;
    bool dual_source;
    u32 stored_colors;
};

ProgramFacts FactsOf(const GraphicsPipeline& pipeline) {
    const auto& state = pipeline.CacheKey().state;
    return {pipeline.WritesOnlyAttachments(), state.xfb_enabled != 0,
            state.attachment0_dual_source_blend != 0, StoredColors(pipeline)};
}

// Late translations (PipelineCache::QueueLateTranslation), logged with the unbuilt-skip census.
struct LateCounts {
    std::atomic<u64> queued{};
    std::atomic<u64> dropped{}; ///< draws
    std::atomic<u64> waited{};  ///< a draw that had to be shown waited for one
    std::atomic<u64> adopted{};
    std::atomic<u64> again{}; ///< not usable, translated again on the GPU thread
    std::atomic<u64> full{};  ///< not queued: too many snapshots wait
    std::atomic<u64> image{}; ///< not queued: an image holds newer bytes of what is copied
    std::atomic<u64> wrong{}; ///< DIAG: the facts differ from what the translation says
};
LateCounts late_counts;

// `drawn_rejects(index)`: TextureCache::TargetDrawnRejects for colour slot `index` or NUM_RT.
// `written`: the slots it checked (bit 8: depth/stencil).
template <typename DrawnRejects>
u64 NativeDrawRejects(const Tegra::Engines::Maxwell3D::Regs& regs,
                      const ProgramFacts& facts, DrawnRejects&& drawn_rejects,
                      bool counted_observed, u32& written) {
    using Maxwell = Tegra::Engines::Maxwell3D::Regs;
    u64 rejects = 0;
    const auto reject = [&](bool condition, u64 bit) {
        if (condition) {
            rejects |= bit;
        }
    };
    reject(!facts.only_attachments, RejectNotAttachmentOnly);
    reject(facts.xfb || regs.transform_feedback_enabled != 0, RejectXfb);
    reject(regs.rasterize_enable == 0, RejectNoRaster);
    reject(regs.zeta_enable == 0 || regs.depth_test_enable == 0, RejectNoDepthTest);
    reject(WritesStencil(regs), RejectStencilWrite);
    reject(facts.dual_source, RejectDualSource);
    reject(regs.zpass_pixel_count_enable != 0 && counted_observed, RejectCountedObserved);
    written = 0;
    bool writes_color = false;
    const u32 count = std::min<u32>(regs.rt_control.count, Maxwell::NumRenderTargets);
    for (u32 index = 0; index < count; ++index) {
        reject(regs.rt_control.Map(index) != index, RejectNonIdentityMap);
        if (!WritesColorSlot(regs, facts.stored_colors, index)) {
            continue;
        }
        // A pitch-linear target's width is in bytes; linear targets (CPU-shared) wait anyway.
        reject(regs.rt[index].tile_mode.is_pitch_linear != 0 || regs.rt[index].width < 256 ||
                   regs.rt[index].height < 256,
               RejectSmallTarget);
        rejects |= u64{drawn_rejects(index)} << COLOR_TARGET_SHIFT;
        written |= 1U << index;
        writes_color = true;
    }
    if (WritesDepthStencil(regs)) {
        reject(regs.zeta_size.width < 256 || regs.zeta_size.height < 256, RejectSmallTarget);
        rejects |= u64{drawn_rejects(Maxwell::NumRenderTargets)} << DEPTH_TARGET_SHIFT;
        written |= 1U << Maxwell::NumRenderTargets;
    }
    reject(!writes_color, RejectNoColorWrite);
    return rejects;
}

// Census of the unbuilt-pipeline draw skip's decisions (every evaluated draw): per reason the
// draws it was the first (lowest bit), any, and the sole reason for. Logged every 1024
// evaluations and at shutdown as "unbuilt-skip census".
struct UnbuiltSkipCensus {
    static constexpr u32 BITS = 64;
    std::atomic<u64> evals{};
    std::atomic<u64> indirect{};
    std::atomic<u64> dirty_targets{};
    std::atomic<u64> skippable{};
    std::array<std::atomic<u64>, BITS> first{};
    std::array<std::atomic<u64>, BITS> any{};
    std::array<std::atomic<u64>, BITS> sole{};
};

UnbuiltSkipCensus& GetUnbuiltSkipCensus() {
    static UnbuiltSkipCensus census;
    return census;
}

std::string UnbuiltRejectName(u32 bit) {
    static constexpr std::array<const char*, NUM_DRAW_REJECTS> draw_names{
        "not_attachment_only", "xfb", "no_colour_write", "stencil_write", "small_target",
        "no_raster", "no_depth_test", "dual_source", "non_identity_map", "counted_observed"};
    static constexpr std::array<const char*, 13> target_names{
        "rt_count", "clip_phase", "clip_hit", "no_view", "partial_view", "dirty_clip_shape",
        "dirty_not_found", "dirty_not_exact", "3d_or_level", "guest_read", "no_history_clean",
        "no_history_dirty", "not_cleared"};
    if (bit < NUM_DRAW_REJECTS) {
        return draw_names[bit];
    }
    if (bit >= COLOR_TARGET_SHIFT && bit < COLOR_TARGET_SHIFT + target_names.size()) {
        return fmt::format("colour.{}", target_names[bit - COLOR_TARGET_SHIFT]);
    }
    if (bit >= DEPTH_TARGET_SHIFT && bit < DEPTH_TARGET_SHIFT + target_names.size()) {
        return fmt::format("depth.{}", target_names[bit - DEPTH_TARGET_SHIFT]);
    }
    return fmt::format("bit{}", bit);
}

void LogPairLedger(std::string_view when);

void LogUnbuiltSkipCensus(std::string_view when) {
    auto& census = GetUnbuiltSkipCensus();
    const u64 evals = census.evals.load(std::memory_order_relaxed);
    if (evals == 0) {
        return;
    }
    const auto list = [&](const std::array<std::atomic<u64>, UnbuiltSkipCensus::BITS>& counts) {
        std::string out;
        for (u32 bit = 0; bit < UnbuiltSkipCensus::BITS; ++bit) {
            if (const u64 n = counts[bit].load(std::memory_order_relaxed); n != 0) {
                out += fmt::format(" {}={}", UnbuiltRejectName(bit), n);
            }
        }
        return out.empty() ? std::string{" -"} : out;
    };
    LOG_INFO(Render_Vulkan,
             "unbuilt-skip census ({}): evals={} indirect={} dirty_targets={} skippable={} | "
             "first:{} | any:{} | sole:{} | late translations: queued={} dropped={} waited={} "
             "adopted={} again={} full={} image={} wrong={}",
             when, evals, census.indirect.load(std::memory_order_relaxed),
             census.dirty_targets.load(std::memory_order_relaxed),
             census.skippable.load(std::memory_order_relaxed), list(census.first),
             list(census.any), list(census.sole),
             late_counts.queued.load(std::memory_order_relaxed),
             late_counts.dropped.load(std::memory_order_relaxed),
             late_counts.waited.load(std::memory_order_relaxed),
             late_counts.adopted.load(std::memory_order_relaxed),
             late_counts.again.load(std::memory_order_relaxed),
             late_counts.full.load(std::memory_order_relaxed),
             late_counts.image.load(std::memory_order_relaxed),
             late_counts.wrong.load(std::memory_order_relaxed));
    LogPairLedger(when);
}

// Pair ledger (EDEN_NX2_PAIR_DROP, default 1): async shader building drops an object in every
// pass or in none, as far as its passes can be told. A game that draws a depth pre-pass and then
// colour with an EQUAL depth test (OoT) builds the shared depth-only pipelines early, so a colour
// draw dropped while its pipeline compiles left the object's depth without its colour, and the
// passes after it showed white patches. With the ledger the object's depth-only draw is dropped
// as well: the patch becomes plain pop-in. A depth-only draw is dropped only on complete
// evidence; else it stays (a white patch, as without the ledger).
// - Pairing is per draw, never per shader (one depth program serves many colour pipelines). The
//   mesh key is the draw: index buffer start (vertex stream 0 for an array draw), count, first,
//   base vertex, instance count, base instance, and the depth target's size, format and sample
//   mode. Not its address: the pre-pass and the colour pass use two depth targets of one shape
//   (the game copies one to the other), and shadow maps of another shape stay apart.
// - Only draws the registers describe as a mesh pass (PairableDraw): no task/mesh, indirect or
//   inline-index draw, and none of 6 vertices or fewer (full-screen passes and quads share one
//   key each: a dropped full-screen colour pass must never take a depth copy with it).
// - Colour side: a dropped colour draw enters its mesh, or counts another drop of it in this
//   frame. A mesh also drawn with a built colour pipeline lately (several objects of one mesh
//   with two materials, or a second colour pass) has objects: such a drop also enters each
//   constant buffer address its vertex stage binds (one of them is the object's own, with its
//   transform, and its pre-pass draw binds the same one).
// - Negative evidence: every colour draw of a mesh in the ledger that is drawn (built, kept by a
//   rule, or unbuilt and allowed to wait) marks the mesh and each address it binds kept, also an
//   address without an entry (PairKeptFilter: most of the ~13 addresses a draw binds are shared
//   by every draw, and as entries they filled the table in a cold burst). A forward drop (below)
//   marks nothing.
// - Depth side (ProbePairDrop, before RasterizerVulkan::PrepareDraw's unbuilt decision): a
//   depth-only draw that fills depth as a pre-pass does (IsDepthFill) takes the same decision as
//   an unbuilt draw, with "no colour write" not held against it, when one of two rules allows
//   it. Only frames the mesh's entry saw whole count (a mesh enters at its first dropped colour
//   draw: the draws ahead of it in that frame were not seen):
//   - whole mesh: the frame before had as many depth-only draws of the mesh as dropped colour
//     draws and none drawn, and none is drawn in this frame so far;
//   - by object: an address of the depth draw with colour drops in the last three frames (games
//     keep per-frame copies of such buffers and bind them in turn) and no drawn colour draw
//     binding it in that time. Of several, the one the fewest dropped draws share; when that one
//     has no drop left the draw stays (no other address may stand in for it). Buffers every draw
//     binds (camera, frame) drop out that way.
//   At most as many depth-only drops per mesh and frame as colour draws were dropped in the
//   frame before, and per address as dropped colour draws entered it; a depth drop charges each
//   address of the draw with drops (one dropped colour draw that binds two addresses never pays
//   for two depth drops). Never while the last pipeline dropped under the deciding entry is built.
//   A Z-pass counted draw dropped with its pair is decided at level 2's rules (AsyncSkipLevel).
// - Forward within a frame: once an entry decided a depth drop in this frame, every colour draw
//   belonging to it is dropped as well, also one whose pipeline finished between the passes
//   (its pipeline counts as unbuilt for the decision, whenever the build finishes): by object
//   the colour draws that bind the address, after a whole-mesh drop every colour draw of the
//   mesh. Such a drop counts as a dropped colour draw and marks nothing kept.
// - Invariant (counted as "violations", 0 in every test): a colour draw is drawn although a depth
//   drop went through an entry it belongs to in this frame (another rule held the colour draw).
//   The mesh then takes no depth drop for three frames. A colour draw tested EQUAL without depth
//   writes passes nowhere without its depth: the colour-target rules (history, cleared, read
//   back) are waived for it, and it stamps no target ("waived"). A colour draw tested otherwise
//   without depth writes would draw wrong without its depth: while one of a mesh was dropped in
//   the last frames the mesh takes no depth drop ("refused_unsafe"); one that writes depth draws
//   the object complete when held and is no violation.
// - Every other rule of NativeDrawRejects decides each of these draws unchanged, on the target
//   it writes; the drop goes through the one exit in PrepareDraw.
// A frame is a RasterizerVulkan::TickFrame, as for the texture cache's drawn-target history. A
// mesh lives while a colour draw of it was dropped in the frame before; an address while one was
// dropped or drawn in the last three. An address is good only for the life of its mesh's entry
// (`generation`). GPU thread only. The unbuilt-skip census and the pipeline log see a
// pair-dropped draw of a built pipeline as any draw at the decision (the census under
// "no_colour_write"); the "pair ledger" log line has the counts.
struct PairKey {
    u64 buffer;
    u64 object; ///< 0: the mesh; else a vertex-stage constant buffer address of the draw
    u32 count;
    u32 first;
    u32 base_vertex;
    u32 instances;
    u32 base_instance;
    u32 index_format; ///< + 1; 0: an array draw
    u32 width;
    u32 height;
    u32 format;
    u32 samples;

    bool operator==(const PairKey&) const noexcept = default;
};
static_assert(std::has_unique_object_representations_v<PairKey>);

struct PairEntry {
    PairKey key;
    const GraphicsPipeline* color; ///< the pipeline of the last colour draw dropped under it
    u64 generation; ///< its mesh entry's (a mesh: unique per entering)
    u64 created;    ///< the frame it entered
    u64 frame;      ///< the frame of the counts below
    u64 last_frame; ///< the last frame before `frame` with colour drops (0: none)
    u64 prev_frame; ///< the frame before `frame` the entry saw (0: none), of prev_*
    u64 kept_frame; ///< the last frame a colour draw of it was drawn (0: none)
    u64 full_frame; ///< mesh: the last frame with a violation (0: none)
    u64 unsafe_frame; ///< mesh: the last frame a colour draw of it tested other than EQUAL without
                      ///< depth writes was dropped (0: none)
    u32 color_drops; ///< colour draws dropped unbuilt
    u32 depth_seen;  ///< mesh: its depth-only fill draws
    u32 depth_drops; ///< depth-only draws dropped (a mesh: all of its; an address: charged)
    u32 decided;     ///< of them, decided by this entry (a mesh: by the whole-mesh rule)
    u32 settled;     ///< colour draws dropped because of a drop it decided
    u32 last_drops;  ///< color_drops of last_frame
    u32 prev_drops;  ///< color_drops of prev_frame
    u32 prev_seen;   ///< depth_seen of prev_frame
    bool used;
};

using PairObjects = std::array<u64, Tegra::Engines::Maxwell3D::Regs::MaxConstBuffers>;

struct PairLedger {
    static constexpr size_t SLOTS = 8192; ///< open addressing, at most half full
    static constexpr u32 MAX_LIVE = SLOTS / 2;
    static constexpr u32 MAX_OBJECTS = MAX_LIVE - 1024; ///< the rest is kept for meshes

    std::array<PairEntry, SLOTS> slots;
    u32 live;
    u32 objects; ///< of live: addresses
    u64 frame; ///< 0: never (1 from the PipelineCache; no initializer keeps the ledger in .bss)
    u64 generations;
    // The draw being decided (ProbePairDrop).
    Tegra::Engines::Maxwell3D* engine;
    u32 instances;
    bool indexed;
    bool indirect;
    /// Its mesh's entry when it is dropped with its pair. Set only from ProbePairDrop to the end
    /// of that draw's decision (AsyncSkipLevel reads it: level 2 for that draw alone).
    PairEntry* match;
    PairEntry* match_by;         ///< the entry that decided it (depth), or its colour draw's
    bool match_depth;            ///< as the depth side; else forward
    u32 match_charged;           ///< depth: the addresses of the draw with drops, charged
    std::array<PairEntry*, Tegra::Engines::Maxwell3D::Regs::MaxConstBuffers> charge;
    GraphicsPipeline* suspended; ///< its built pipeline, counting as unbuilt for the decision
    // A colour draw of a mesh in the ledger, until it is dropped (NotePairDrop) or the next
    // draw or frame finds it drawn (SettlePairColor).
    PairEntry* color_mesh;
    PairEntry* color_debt; ///< an entry of it that decided a depth drop in this frame
    bool color_writes_depth; ///< it writes depth: held by a rule, it draws the object complete
    PairObjects color_objects;
    u32 color_object_count;
    // Totals, logged with the unbuilt-skip census.
    u64 entered;
    u64 depth_drops;
    u64 whole_drops;  ///< of depth_drops: by the whole-mesh rule (the rest by object)
    u64 forward_drops;
    u64 kept_marks;   ///< drawn colour draws of meshes in the ledger
    u64 violations;   ///< drawn although a depth drop went through its entry this frame
    u64 waived;       ///< colour draws dropped with their pair only by the EQUAL target waiver
    u64 phantoms;     ///< additive phantom Z-pass samples (pair drops; at skip level 2 all drops)
    u64 phantom_epoch_max; ///< the most of them within one counter epoch
    u64 refused_new;     ///< no frame seen whole with the drops
    u64 refused_built;
    u64 refused_kept;    ///< whole mesh: a colour draw of it drawn, and no usable address
    u64 refused_unequal; ///< whole mesh: depth-only draws and colour drops differ
    u64 refused_count;
    u64 refused_rules;   ///< held by another rule of NativeDrawRejects, of them:
    u64 refused_counted; ///< a Z-pass counted draw (after a report, or under a GPU predicate)
    u64 refused_target;  ///< its target is not rewritten every frame, or was read back
    u64 refused_full;    ///< an entry found no room, of them:
    u64 full_drop;       ///< an address of a dropped colour draw
    u32 peak_live;
    u32 peak_objects;
    u64 refused_blocked; ///< a violation in the mesh lately
    u64 refused_unsafe;  ///< a dropped colour draw of the mesh needs the depth to be right
};
PairLedger pair_ledger{};

// The addresses drawn colour draws bound (marked kept) in this frame and the three before: a Bloom
// filter per frame, keyed by the mesh entry's generation and the address. A false positive only
// keeps a depth-only draw. 4 x 32 KiB; a frame's filter is cleared when that frame first marks.
struct PairKeptFilter {
    static constexpr u32 BITS = 1U << 18;
    std::array<std::array<u64, BITS / 64>, 4> bits;
    std::array<u64, 4> frame; ///< the frame each holds (0: none)
};
PairKeptFilter pair_kept_filter{};

u64 PairKeptHash(u64 generation, u64 address) {
    u64 x = address ^ (generation * 0x9E3779B97F4A7C15ULL);
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

void MarkKeptAddress(u64 generation, u64 address) {
    auto& filter = pair_kept_filter;
    const u64 frame = pair_ledger.frame;
    auto& bits = filter.bits[frame % 4];
    if (filter.frame[frame % 4] != frame) {
        bits.fill(0);
        filter.frame[frame % 4] = frame;
    }
    const u64 hash = PairKeptHash(generation, address);
    const u32 a = static_cast<u32>(hash) % PairKeptFilter::BITS;
    const u32 b = static_cast<u32>(hash >> 32) % PairKeptFilter::BITS;
    bits[a / 64] |= 1ULL << (a % 64);
    bits[b / 64] |= 1ULL << (b % 64);
}

[[gnu::noinline]] bool PairDrop() noexcept {
    static const bool on = [] {
        const char* const value = std::getenv("EDEN_NX2_PAIR_DROP");
        return value == nullptr || value[0] != '0';
    }();
    return on;
}

PairKey MakePairKey(const Tegra::Engines::Maxwell3D& maxwell3d, bool indexed, u32 instances) {
    const auto& regs = maxwell3d.regs;
    const auto& draw = maxwell3d.draw_manager.draw_state;
    PairKey key{};
    if (indexed) {
        key.buffer = draw.index_buffer.StartAddress();
        key.count = draw.index_buffer.count;
        key.first = draw.index_buffer.first;
        key.base_vertex = draw.base_index;
        key.index_format = static_cast<u32>(draw.index_buffer.format) + 1;
    } else {
        key.buffer = regs.vertex_streams[0].Address();
        key.count = draw.vertex_buffer.count;
        key.first = draw.vertex_buffer.first;
    }
    key.instances = instances;
    key.base_instance = draw.base_instance;
    key.width = regs.zeta_size.width;
    key.height = regs.zeta_size.height;
    key.format = static_cast<u32>(regs.zeta.format);
    key.samples = static_cast<u32>(regs.anti_alias_samples_mode);
    return key;
}

// The constant buffers the draw's vertex stage binds, each once. Every enabled slot, also one
// the shader's constant_buffer_mask does not show: OoT's canopy reads its per-object buffer
// so (filtering by the mask left it white, 2026-12-06). A slot the shader does not read keeps an
// earlier draw's binding (noted: such a stale address can stand for another object).
u32 MakePairObjects(const Tegra::Engines::Maxwell3D& maxwell3d, PairObjects& objects) {
    u32 count = 0;
    for (const auto& buffer : maxwell3d.state.shader_stages[0].const_buffers) {
        if (buffer.enabled && buffer.address != 0 &&
            std::find(objects.begin(), objects.begin() + count, buffer.address) ==
                objects.begin() + count) {
            objects[count++] = buffer.address;
        }
    }
    return count;
}

// The entry of `key`, or the free slot it would take.
PairEntry& PairSlot(const PairKey& key) {
    auto& slots = pair_ledger.slots;
    size_t index = Common::CityHash64(reinterpret_cast<const char*>(&key), sizeof(key)) %
                   PairLedger::SLOTS;
    while (slots[index].used && !(slots[index].key == key)) {
        index = (index + 1) % PairLedger::SLOTS;
    }
    return slots[index];
}

// Brings the entry's counts to the ledger's frame.
void RollPair(PairEntry& entry) {
    const u64 frame = pair_ledger.frame;
    if (entry.frame == frame) {
        return;
    }
    if (entry.color_drops != 0) {
        entry.last_frame = entry.frame;
        entry.last_drops = entry.color_drops;
    }
    entry.prev_frame = entry.frame;
    entry.prev_drops = entry.color_drops;
    entry.prev_seen = entry.depth_seen;
    entry.color_drops = 0;
    entry.depth_seen = 0;
    entry.depth_drops = 0;
    entry.decided = 0;
    entry.settled = 0;
    entry.frame = frame;
}

// Whether `frame` (0: never) is one of the last `window` frames before this one, or this one.
bool PairRecent(u64 frame, u64 window) {
    return frame != 0 && pair_ledger.frame - frame <= window;
}

// The colour draws dropped under the entry (rolled) the last time before this frame, 0 when
// that is too long ago: the frame before for a mesh, three for an address.
u32 PairDropsBefore(const PairEntry& entry) {
    return PairRecent(entry.last_frame, entry.key.object == 0 ? 1 : 3) ? entry.last_drops : 0;
}

// A colour draw of the entry was drawn in this frame or the three before.
bool PairKept(const PairEntry& entry) {
    return PairRecent(entry.kept_frame, 3);
}

// A colour draw binding `address` of the mesh entry `generation` was drawn in this frame or the
// three before (or a false positive of the filter).
bool KeptAddress(u64 generation, u64 address) {
    const auto& filter = pair_kept_filter;
    const u64 hash = PairKeptHash(generation, address);
    const u32 a = static_cast<u32>(hash) % PairKeptFilter::BITS;
    const u32 b = static_cast<u32>(hash >> 32) % PairKeptFilter::BITS;
    for (u32 slot = 0; slot < 4; ++slot) {
        const auto& bits = filter.bits[slot];
        if (PairRecent(filter.frame[slot], 3) && ((bits[a / 64] >> (a % 64)) & 1) != 0 &&
            ((bits[b / 64] >> (b % 64)) & 1) != 0) {
            return true;
        }
    }
    return false;
}

// A violation in this frame or the three before.
bool PairBlocked(const PairEntry& mesh) {
    return PairRecent(mesh.full_frame, 3);
}

// A new entry in `slot` (free) for `key`, or null when the table has no room for it.
PairEntry* EnterPair(PairEntry& slot, const PairKey& key, u64 generation) {
    auto& ledger = pair_ledger;
    const bool object = key.object != 0;
    if (ledger.live >= PairLedger::MAX_LIVE ||
        (object && ledger.objects >= PairLedger::MAX_OBJECTS)) {
        ++ledger.refused_full;
        return nullptr;
    }
    slot = PairEntry{.key = key, .generation = generation, .created = ledger.frame,
                     .frame = ledger.frame, .used = true};
    ++ledger.live;
    ledger.objects += object;
    ledger.peak_live = std::max(ledger.peak_live, ledger.live);
    ledger.peak_objects = std::max(ledger.peak_objects, ledger.objects);
    return &slot;
}

// The entry of the address `object` of `mesh` (rolled), entered when `enter`; null when it has
// none. An entry left from an earlier entry of the mesh starts over.
PairEntry* PairAddress(PairEntry& mesh, u64 object, bool enter) {
    PairKey key = mesh.key;
    key.object = object;
    PairEntry& slot = PairSlot(key);
    if (!slot.used) {
        return enter ? EnterPair(slot, key, mesh.generation) : nullptr;
    }
    if (slot.generation != mesh.generation) {
        slot = PairEntry{.key = key, .generation = mesh.generation, .created = pair_ledger.frame,
                         .frame = pair_ledger.frame, .used = true};
    }
    RollPair(slot);
    return &slot;
}

bool WritesAnyColor(const Tegra::Engines::Maxwell3D::Regs& regs,
                    const GraphicsPipeline& pipeline) {
    const u32 count = std::min<u32>(regs.rt_control.count,
                                    Tegra::Engines::Maxwell3D::Regs::NumRenderTargets);
    const u32 stored_colors = StoredColors(pipeline);
    for (u32 index = 0; index < count; ++index) {
        if (WritesColorSlot(regs, stored_colors, index)) {
            return true;
        }
    }
    return false;
}

// Whether the registers describe the draw as one pass of a mesh (the key means the mesh).
bool PairableDraw(const Tegra::Engines::Maxwell3D& maxwell3d, const GraphicsPipeline& pipeline,
                  bool indexed, bool indirect) {
    const auto& draw = maxwell3d.draw_manager.draw_state;
    const u32 count = indexed ? draw.index_buffer.count : draw.vertex_buffer.count;
    return !indirect && maxwell3d.regs.zeta_enable != 0 && !pipeline.IsMeshPipeline() &&
           draw.inline_index_draw_indexes.empty() && count > 6;
}

// A depth-only draw that fills depth as a pre-pass does: tested and written, the rasterized
// depth (a shader that exports depth copies or resolves one), not unconditionally (a clear).
bool IsDepthFill(const Tegra::Engines::Maxwell3D::Regs& regs, const GraphicsPipeline& pipeline) {
    using Op = Tegra::Engines::Maxwell3D::Regs::ComparisonOp;
    return regs.depth_test_enable != 0 && regs.depth_write_enabled != 0 &&
           regs.depth_test_func != Op::Always_D3D && regs.depth_test_func != Op::Always_GL &&
           !pipeline.StageInfos().back().stores_frag_depth;
}

// The unbuilt-draw decision of the probed draw is over (every way out of it comes here before
// the pipeline is looked at again): its pipeline counts as what it is again. True when it was
// suspended and is built.
bool EndPairSuspension() noexcept {
    GraphicsPipeline* const pipeline = std::exchange(pair_ledger.suspended, nullptr);
    return pipeline != nullptr && pipeline->ResumeFromPairDrop();
}

// Counts a dropped colour draw under `entry` (rolled).
void NoteColorDrop(PairEntry& entry, const GraphicsPipeline& pipeline) {
    ++entry.color_drops;
    entry.color = &pipeline;
}

// An entry a colour draw of `mesh` binding `objects` belongs to that decided a depth drop in
// this frame: an address (the one the fewest dropped draws share), else the mesh after a
// whole-mesh drop; null when there is none.
PairEntry* FindPairDebt(PairEntry& mesh, const PairObjects& objects, u32 count) {
    PairEntry* best = nullptr;
    for (u32 index = 0; index < count; ++index) {
        PairEntry* const entry = PairAddress(mesh, objects[index], false);
        if (entry != nullptr && entry->decided != 0 &&
            (best == nullptr || PairDropsBefore(*entry) < PairDropsBefore(*best))) {
            best = entry;
        }
    }
    if (best == nullptr && mesh.decided != 0) {
        best = &mesh;
    }
    return best;
}

// The pending colour draw (pair_ledger.color_mesh) was not dropped: it is drawn. Its mesh and
// every address it binds are marked kept; a drop that went through one of them in this frame is
// a violation, and blocks the mesh.
void SettlePairColor() {
    auto& ledger = pair_ledger;
    PairEntry* const mesh = std::exchange(ledger.color_mesh, nullptr);
    if (mesh == nullptr) {
        return;
    }
    ++ledger.kept_marks;
    RollPair(*mesh);
    bool violation = mesh->decided != 0;
    mesh->kept_frame = ledger.frame;
    for (u32 index = 0; index < ledger.color_object_count; ++index) {
        MarkKeptAddress(mesh->generation, ledger.color_objects[index]);
        if (PairEntry* const entry = PairAddress(*mesh, ledger.color_objects[index], false)) {
            violation |= entry->decided != 0;
            entry->kept_frame = ledger.frame;
        }
    }
    violation &= !ledger.color_writes_depth;
    if (violation) {
        ++ledger.violations;
        mesh->full_frame = ledger.frame;
    }
}

// The address of a depth-only draw of `mesh` that binds `objects` (rolled entries) that may
// decide its drop: of the addresses with colour drops in a frame the mesh's entry saw whole, the
// one the fewest dropped draws share that no colour draw binding it was drawn lately; none when
// every such address is (a weaker alias never stands in, nor when it has no drop left, which the
// caller checks). Fills
// pair_ledger.charge with the addresses of the draw that qualify.
PairEntry* FindPairObject(PairEntry& mesh, const PairObjects& objects, u32 count) {
    auto& ledger = pair_ledger;
    PairEntry* best = nullptr;
    bool best_kept = false;
    ledger.match_charged = 0;
    for (u32 index = 0; index < count; ++index) {
        PairEntry* const entry = PairAddress(mesh, objects[index], false);
        if (entry == nullptr) {
            continue;
        }
        const u32 drops = PairDropsBefore(*entry);
        if (drops == 0 || entry->last_frame <= mesh.created) {
            continue;
        }
        const bool kept = PairKept(*entry) || KeptAddress(mesh.generation, objects[index]);
        if (!kept) {
            ledger.charge[ledger.match_charged++] = entry;
        }
        // Fewest drops first; of equals, one not kept.
        if (best == nullptr || drops < PairDropsBefore(*best) ||
            (drops == PairDropsBefore(*best) && best_kept && !kept)) {
            best = entry;
            best_kept = kept;
        }
    }
    return best_kept ? nullptr : best;
}

// NoteDroppedUnbuiltDraw's part: a depth-only draw dropped with its pair is counted, a dropped
// colour draw enters or refreshes its mesh (and its addresses, when the mesh has objects). True
// when the dropped draw's pipeline is built (was suspended).
// A colour draw that relies on its object's pre-pass depth but does not fail without it: tested
// (other than EQUAL) without writing depth. Drawn without that depth (another rule holds it after
// its depth-only draw went) it writes where it should not; EQUAL writes nothing (the waiver), a
// draw that writes depth draws the object complete.
bool NeedsItsDepth(const Tegra::Engines::Maxwell3D::Regs& regs) {
    using Op = Tegra::Engines::Maxwell3D::Regs::ComparisonOp;
    return regs.depth_test_enable != 0 && regs.depth_write_enabled == 0 &&
           regs.depth_test_func != Op::Equal_D3D && regs.depth_test_func != Op::Equal_GL;
}

bool NotePairDrop(GraphicsPipeline& pipeline) noexcept {
    auto& ledger = pair_ledger;
    const bool built = EndPairSuspension();
    if (PairEntry* const mesh = std::exchange(ledger.match, nullptr)) {
        PairEntry* const by = ledger.match_by;
        if (!ledger.match_depth) {
            // A colour draw of an entry that decided a depth drop: forward when built. Counted
            // below as any dropped colour draw.
            ++by->settled;
            ledger.forward_drops += built;
        } else {
            ++mesh->depth_drops;
            ++by->decided;
            ++ledger.depth_drops;
            if (by == mesh) {
                ++ledger.whole_drops;
            }
            for (u32 index = 0; index < ledger.match_charged; ++index) {
                ++ledger.charge[index]->depth_drops;
            }
            return built;
        }
    }
    if (!PairDrop() || ledger.engine == nullptr ||
        !PairableDraw(*ledger.engine, pipeline, ledger.indexed, ledger.indirect) ||
        !WritesAnyColor(ledger.engine->regs, pipeline)) {
        return built;
    }
    PairEntry* mesh = std::exchange(ledger.color_mesh, nullptr);
    if (mesh == nullptr) {
        // A mesh not in the ledger at the probe.
        const PairKey key = MakePairKey(*ledger.engine, ledger.indexed, ledger.instances);
        PairEntry& slot = PairSlot(key);
        if (slot.used) {
            mesh = &slot;
            RollPair(*mesh);
        } else {
            mesh = EnterPair(slot, key, ++ledger.generations);
            if (mesh == nullptr) {
                return built;
            }
            ++ledger.entered;
        }
        ledger.color_object_count = MakePairObjects(*ledger.engine, ledger.color_objects);
    }
    NoteColorDrop(*mesh, pipeline);
    if (NeedsItsDepth(ledger.engine->regs)) {
        mesh->unsafe_frame = ledger.frame;
    }
    if (!PairKept(*mesh) &&
        (mesh->prev_frame <= mesh->created || mesh->prev_seen == mesh->prev_drops)) {
        // Its addresses only once the whole-mesh rule may not do: the mesh is drawn as well, or
        // a frame its entry saw whole had more depth-only draws than dropped colour draws (most
        // meshes never do).
        return built;
    }
    for (u32 index = 0; index < ledger.color_object_count; ++index) {
        // An address a drawn colour draw bound lately is not entered (most of a draw's addresses
        // are shared by every draw of the mesh). Conservative: a drop in the last frames of such
        // a mark is not counted when the mark expires first (up to three frames later pairing).
        // Entering them instead (only marks of this frame) left part of the canopy white (fs
        // 1709df, B6 vs B5 on 2026-12-06).
        const u64 object = ledger.color_objects[index];
        const bool kept = KeptAddress(mesh->generation, object);
        if (PairEntry* const entry = PairAddress(*mesh, object, !kept)) {
            NoteColorDrop(*entry, pipeline);
        } else {
            ledger.full_drop += !kept;
        }
    }
    return built;
}

void LogPairLedger(std::string_view when) {
    const auto& ledger = pair_ledger;
    if (ledger.entered == 0) {
        return;
    }
    LOG_INFO(Render_Vulkan,
             "pair ledger ({}): entered={} depth_drops={} (whole={}) forward_drops={} "
             "kept_marks={} violations={} waived={} phantoms={} (epoch max {}) refused_new={} refused_built={} refused_kept={} "
             "refused_unequal={} refused_count={} refused_rules={} (counted={} target={}) "
             "refused_full={} (drop={}) refused_blocked={} refused_unsafe={} live={} objects={} "
             "peak={}/{}",
             when, ledger.entered, ledger.depth_drops, ledger.whole_drops, ledger.forward_drops,
             ledger.kept_marks, ledger.violations, ledger.waived, ledger.phantoms,
             ledger.phantom_epoch_max, ledger.refused_new, ledger.refused_built,
             ledger.refused_kept, ledger.refused_unequal, ledger.refused_count,
             ledger.refused_rules, ledger.refused_counted, ledger.refused_target,
             ledger.refused_full, ledger.full_drop, ledger.refused_blocked, ledger.refused_unsafe,
             ledger.live, ledger.objects, ledger.peak_live, ledger.peak_objects);
}

// The fixed state fields of `now` that differ from `before`, decoded by name, as a comma list
// ("none" if no field in both keys differs). With `detail`, also " name:old>new" per field.
// With `count`, only the number of differing fields (the names' count) is stored there and no
// name is built (an empty string is returned).
std::string DiffFixedState(const FixedPipelineState& now, const FixedPipelineState& before,
                           std::string* detail, u32* count = nullptr) {
    // Bytes past Size() are not part of the key (stale from earlier refreshes).
    const size_t size = (std::min)(now.Size(), before.Size());
    const auto in_key = [size](size_t offset, size_t bytes) { return offset + bytes <= size; };
    std::string names;
    u32 differ = 0;
    const auto add = [&](std::string_view name, u64 old_value, u64 new_value) {
        if (old_value == new_value) {
            return;
        }
        ++differ;
        if (count) {
            return;
        }
        if (!names.empty()) {
            names += ',';
        }
        names += name;
        if (detail) {
            *detail += fmt::format(" {}:{:#x}>{:#x}", name, old_value, new_value);
        }
    };
    const auto add_indexed = [&](std::string_view name, size_t index, u64 old_value,
                                 u64 new_value) {
        if (old_value == new_value) {
            return;
        }
        if (count) {
            ++differ;
            return;
        }
        add(fmt::format("{}{}", name, index), old_value, new_value);
    };
#define NX2_FIELD(name, field) add(name, static_cast<u64>(before.field), static_cast<u64>(now.field))
    NX2_FIELD("eds", extended_dynamic_state.Value());
    NX2_FIELD("eds2", extended_dynamic_state_2.Value());
    NX2_FIELD("eds2_logic_op", extended_dynamic_state_2_logic_op.Value());
    NX2_FIELD("eds3_blend", extended_dynamic_state_3_blend.Value());
    NX2_FIELD("eds3_enables", extended_dynamic_state_3_enables.Value());
    NX2_FIELD("dyn_vertex_input", dynamic_vertex_input.Value());
    NX2_FIELD("xfb", xfb_enabled.Value());
    NX2_FIELD("ndc_minus_one_to_one", ndc_minus_one_to_one.Value());
    NX2_FIELD("polygon_mode", polygon_mode.Value());
    NX2_FIELD("tess_primitive", tessellation_primitive.Value());
    NX2_FIELD("tess_spacing", tessellation_spacing.Value());
    NX2_FIELD("tess_clockwise", tessellation_clockwise.Value());
    NX2_FIELD("patch_points", patch_control_points_minus_one.Value());
    NX2_FIELD("color_write_enable_dynamic", color_write_enable_dynamic.Value());
    NX2_FIELD("dual_source_blend", attachment0_dual_source_blend.Value());
    NX2_FIELD("topology", topology.Value());
    NX2_FIELD("msaa", msaa_mode.Value());
    NX2_FIELD("alpha_test_func", alpha_test_func.Value());
    NX2_FIELD("early_z", early_z.Value());
    NX2_FIELD("depth_enabled", depth_enabled.Value());
    NX2_FIELD("depth_format", depth_format.Value());
    NX2_FIELD("y_negate", y_negate.Value());
    NX2_FIELD("provoking_vertex_last", provoking_vertex_last.Value());
    NX2_FIELD("conservative_raster", conservative_raster_enable.Value());
    NX2_FIELD("smooth_lines", smooth_lines.Value());
    NX2_FIELD("alpha_to_coverage", alpha_to_coverage_enabled.Value());
    NX2_FIELD("alpha_to_one", alpha_to_one_enabled.Value());
    NX2_FIELD("app_stage", app_stage.Value());
    for (size_t i = 0; i < now.color_formats.size(); ++i) {
        add_indexed("color_format", i, before.color_formats[i], now.color_formats[i]);
    }
    if (now.driver_id != before.driver_id || now.driver_version != before.driver_version) {
        add("driver", before.driver_version, now.driver_version);
    }
    NX2_FIELD("alpha_test_ref", alpha_test_ref);
    NX2_FIELD("point_size", point_size);
    for (size_t i = 0; i < now.viewport_swizzles.size(); ++i) {
        add_indexed("viewport_swizzle", i, before.viewport_swizzles[i], now.viewport_swizzles[i]);
    }
    for (size_t i = 0; i < 32; ++i) {
        if (now.dynamic_vertex_input) {
            // attribute_types: 2 bits per attribute.
            add_indexed("attr_type", i, before.DynamicAttributeType(i), now.DynamicAttributeType(i));
        } else {
            // enabled_divisors: a bit per vertex binding.
            add_indexed("divisor_enable", i, (before.enabled_divisors >> i) & 1,
                        (now.enabled_divisors >> i) & 1);
        }
    }
    const auto& ds_now = now.dynamic_state;
    const auto& ds_before = before.dynamic_state;
    if (in_key(offsetof(FixedPipelineState, dynamic_state), sizeof(now.dynamic_state))) {
#define NX2_DYN(name, field) add(name, static_cast<u64>(ds_before.field), static_cast<u64>(ds_now.field))
        NX2_DYN("cull_face", cull_face.Value());
        NX2_DYN("cull_enable", cull_enable.Value());
        NX2_DYN("primitive_restart", primitive_restart_enable.Value());
        NX2_DYN("depth_bias_enable", depth_bias_enable.Value());
        NX2_DYN("rasterize_enable", rasterize_enable.Value());
        NX2_DYN("logic_op", logic_op.Value());
        NX2_DYN("logic_op_enable", logic_op_enable.Value());
        NX2_DYN("depth_clamp_disabled", depth_clamp_disabled.Value());
        NX2_DYN("line_stipple_enable", line_stipple_enable.Value());
        add("stencil_front_ops", ds_before.raw2 & 0xfff, ds_now.raw2 & 0xfff);
        add("stencil_back_ops", (ds_before.raw2 >> 12) & 0xfff, (ds_now.raw2 >> 12) & 0xfff);
        NX2_DYN("stencil_enable", stencil_enable.Value());
        NX2_DYN("depth_write", depth_write_enable.Value());
        NX2_DYN("depth_bounds_enable", depth_bounds_enable.Value());
        NX2_DYN("depth_test", depth_test_enable.Value());
        NX2_DYN("front_face", front_face.Value());
        NX2_DYN("depth_func", depth_test_func.Value());
#undef NX2_DYN
    }
    if (in_key(offsetof(FixedPipelineState, attachments), sizeof(now.attachments))) {
        for (size_t i = 0; i < now.attachments.size(); ++i) {
            const u32 a = now.attachments[i].raw;
            const u32 b = before.attachments[i].raw;
            add_indexed("write_mask", i, b & 0xf, a & 0xf);
            add_indexed("blend_enable", i, (b >> 30) & 1, (a >> 30) & 1);
            add_indexed("blend_equation", i, (b >> 4) & 0x3f, (a >> 4) & 0x3f);
            add_indexed("blend_factors", i, (b >> 10) & 0xfffff, (a >> 10) & 0xfffff);
        }
    }
    if (in_key(offsetof(FixedPipelineState, attributes), sizeof(now.attributes))) {
        for (size_t i = 0; i < now.attributes.size(); ++i) {
            const auto& a = now.attributes[i];
            const auto& b = before.attributes[i];
            add_indexed("attr_enable", i, b.enabled.Value(), a.enabled.Value());
            add_indexed("attr_format", i, (b.raw >> 20) & 0x1ff, (a.raw >> 20) & 0x1ff);
            add_indexed("attr_layout", i, (b.raw >> 1) & 0x7ffff, (a.raw >> 1) & 0x7ffff);
        }
    }
    if (in_key(offsetof(FixedPipelineState, binding_divisors), sizeof(now.binding_divisors))) {
        for (size_t i = 0; i < now.binding_divisors.size(); ++i) {
            add_indexed("divisor", i, before.binding_divisors[i], now.binding_divisors[i]);
        }
    }
    if (in_key(offsetof(FixedPipelineState, vertex_strides), sizeof(now.vertex_strides))) {
        for (size_t i = 0; i < now.vertex_strides.size(); ++i) {
            add_indexed("stride", i, before.vertex_strides[i], now.vertex_strides[i]);
        }
    }
    if (in_key(offsetof(FixedPipelineState, xfb_state), sizeof(now.xfb_state)) &&
        std::memcmp(&now.xfb_state, &before.xfb_state, sizeof(now.xfb_state)) != 0) {
        add("xfb_state", 0, 1);
    }
    if (in_key(offsetof(FixedPipelineState, depth_bounds_min), 2 * sizeof(u32))) {
        add("depth_bounds_min", before.depth_bounds_min, now.depth_bounds_min);
        add("depth_bounds_max", before.depth_bounds_max, now.depth_bounds_max);
    }
    if (in_key(offsetof(FixedPipelineState, line_stipple_factor), 2 * sizeof(u32))) {
        add("line_stipple_factor", before.line_stipple_factor, now.line_stipple_factor);
        add("line_stipple_pattern", before.line_stipple_pattern, now.line_stipple_pattern);
    }
#undef NX2_FIELD
    if (count) {
        *count = differ;
        return {};
    }
    return names.empty() ? std::string{"none"} : names;
}

// EDEN_NX2_KEY_CENSUS: a new graphics key against the earlier keys of its shader set.
struct KeyCensusRow {
    u64 shaders{};
    u32 same{};
    u32 near_n{};
    std::string near{"first"};
};

// For a new graphics pipeline: which fixed state fields differ from the latest pipeline with the
// same shaders (DiffFixedState), "first" for shaders no pipeline used before. Empty unless
// EDEN_NX2_PIPELINE_DIFF or EDEN_NX2_PIPELINE_LOG is set. EDEN_NX2_PIPELINE_DIFF=1 also logs
// the fields with their values when `log_diff` (finds state that splits the same draws into
// many pipelines). With `census` (EDEN_NX2_KEY_CENSUS), also the closest of all earlier keys of
// the shader set (fewest differing fields, the latest of equals). Any thread (disk loads run on
// workers).
std::string ReportNewPipelineKey(const GraphicsPipelineCacheKey& key, bool log_diff,
                                 KeyCensusRow* census) {
    static const bool diff_enabled = std::getenv("EDEN_NX2_PIPELINE_DIFF") != nullptr;
    if (!diff_enabled && !VideoCommon::PipelineLog::Enabled()) {
        return {};
    }
    static std::mutex mutex;
    static std::unordered_map<u64, GraphicsPipelineCacheKey> last_by_shaders;
    static std::unordered_map<u64, std::vector<FixedPipelineState>> all_by_shaders;
    static u32 logged{};
    const u64 shaders = Common::CityHash64(reinterpret_cast<const char*>(key.unique_hashes.data()),
                                           sizeof(key.unique_hashes));
    std::scoped_lock lock{mutex};
    if (census) {
        census->shaders = shaders;
        auto& all = all_by_shaders[shaders];
        census->same = static_cast<u32>(all.size());
        // Differing fields counted per earlier key; names built for the closest one only.
        u32 best = ~0U;
        const FixedPipelineState* nearest = nullptr;
        for (auto it = all.rbegin(); it != all.rend() && best != 0; ++it) {
            u32 count;
            DiffFixedState(key.state, *it, nullptr, &count);
            if (count < best) {
                best = count;
                nearest = &*it;
            }
        }
        if (nearest) {
            census->near = DiffFixedState(key.state, *nearest, nullptr);
        }
        census->near_n = best == ~0U ? 0 : best;
        all.push_back(key.state);
    }
    const auto [it, first] = last_by_shaders.try_emplace(shaders, key);
    if (first) {
        return "first";
    }
    const bool log = diff_enabled && log_diff && logged < 400;
    std::string detail;
    std::string names = DiffFixedState(key.state, it->second.state, log ? &detail : nullptr);
    it->second = key;
    if (log) {
        ++logged;
        LOG_INFO(Render_Vulkan, "New pipeline for known shaders {:016x} differs in:{}", shaders,
                 detail.empty() ? std::string{" nothing in the key"} : detail);
    }
    return names;
}

// The compute counterpart: differences from the latest pipeline of the same shader.
std::string ReportNewComputeKey(const ComputePipelineCacheKey& key) {
    if (!VideoCommon::PipelineLog::Enabled()) {
        return {};
    }
    static std::mutex mutex;
    static std::unordered_map<u64, ComputePipelineCacheKey> last_by_shader;
    std::scoped_lock lock{mutex};
    const auto [it, first] = last_by_shader.try_emplace(key.unique_hash, key);
    if (first) {
        return "first";
    }
    std::string names;
    if (key.shared_memory_size != it->second.shared_memory_size) {
        names = "shared_memory_size";
    }
    if (key.workgroup_size != it->second.workgroup_size) {
        names += names.empty() ? "workgroup_size" : ",workgroup_size";
    }
    it->second = key;
    return names.empty() ? std::string{"none"} : names;
}

// "va:<hash>,vb:<hash>,...,fs:<hash>" of the stages in use.
std::string GraphicsStages(const GraphicsPipelineCacheKey& key) {
    static constexpr std::array names{"va", "vb", "tc", "te", "gs", "fs"};
    std::string stages;
    for (size_t index = 0; index < key.unique_hashes.size(); ++index) {
        if (key.unique_hashes[index] != 0) {
            stages += fmt::format("{}{}:{:016x}", stages.empty() ? "" : ",", names[index],
                                  key.unique_hashes[index]);
        }
    }
    return stages;
}

// A requested graphics pipeline build's record (EDEN_NX2_PIPELINE_LOG), null when the log is off.
std::shared_ptr<VideoCommon::PipelineLog::Build> RequestGraphicsBuild(
    const GraphicsPipelineCacheKey& key, const char* phase, bool log_diff) {
    // EDEN_NX2_KEY_CENSUS: before the request, so the search is not in its wall time.
    std::optional<KeyCensusRow> census;
    if (VideoCommon::PipelineLog::KeyCensus()) {
        census.emplace();
    }
    std::string diff{ReportNewPipelineKey(key, log_diff, census ? &*census : nullptr)};
    auto build = VideoCommon::PipelineLog::Request(
        Core::g_nx2_present_count.load(std::memory_order_relaxed), phase);
    if (build) {
        build->hash = key.Hash();
        build->stages = GraphicsStages(key);
        build->diff = std::move(diff);
        if (census) {
            build->census = true;
            build->census_shaders = census->shaders;
            build->census_same = census->same;
            build->census_near_n = census->near_n;
            build->census_near = std::move(census->near);
        }
    }
    return build;
}

std::shared_ptr<VideoCommon::PipelineLog::Build> RequestComputeBuild(
    const ComputePipelineCacheKey& key, const char* phase) {
    std::string diff{ReportNewComputeKey(key)};
    auto build = VideoCommon::PipelineLog::Request(
        Core::g_nx2_present_count.load(std::memory_order_relaxed), phase);
    if (build) {
        build->kind = "compute";
        build->hash = key.Hash();
        build->stages = fmt::format("cs:{:016x}", key.unique_hash);
        build->diff = std::move(diff);
    }
    return build;
}

// The requester is done with a build: `blocked` when it waited for it since the request (the GPU
// thread). Without a pipeline nothing else finishes the record.
void FinishBuildRequest(const std::shared_ptr<VideoCommon::PipelineLog::Build>& build,
                        bool has_pipeline, bool blocked) {
    if (!build) {
        return;
    }
    if (blocked) {
        build->gpu_wait_ns = VideoCommon::PipelineLog::NowNs() - build->request_ns;
        VideoCommon::PipelineLog::AddFrameWait(*build, build->gpu_wait_ns, false);
    }
    if (!has_pipeline) {
        build->failed = true;
        build->stored = false;
        VideoCommon::PipelineLog::Done(build);
    }
    VideoCommon::PipelineLog::Done(build);
}
} // Anonymous namespace

size_t ComputePipelineCacheKey::Hash() const noexcept {
    const u64 hash = Common::CityHash64(reinterpret_cast<const char*>(this), sizeof *this);
    return static_cast<size_t>(hash);
}

bool ComputePipelineCacheKey::operator==(const ComputePipelineCacheKey& rhs) const noexcept {
    return std::memcmp(&rhs, this, sizeof *this) == 0;
}

size_t GraphicsPipelineCacheKey::Hash() const noexcept {
    const u64 hash = Common::CityHash64(reinterpret_cast<const char*>(this), Size());
    return static_cast<size_t>(hash);
}

bool GraphicsPipelineCacheKey::operator==(const GraphicsPipelineCacheKey& rhs) const noexcept {
    return std::memcmp(&rhs, this, Size()) == 0;
}

PipelineCache::PipelineCache(Tegra::MaxwellDeviceMemoryManager& device_memory_,
                             const Device& device_, Scheduler& scheduler_,
                             DescriptorPool& descriptor_pool_,
                             GuestDescriptorQueue& guest_descriptor_queue_,
                             DescriptorBufferRing& descriptor_buffer_ring_,
                             RenderPassCache& render_pass_cache_, BufferCache& buffer_cache_,
                             TextureCache& texture_cache_, VideoCore::ShaderNotify& shader_notify_)
    : VideoCommon::ShaderCache{device_memory_}, device{device_}, scheduler{scheduler_},
      descriptor_pool{descriptor_pool_}, guest_descriptor_queue{guest_descriptor_queue_},
      descriptor_buffer_ring{descriptor_buffer_ring_},
      render_pass_cache{render_pass_cache_}, buffer_cache{buffer_cache_},
      texture_cache{texture_cache_}, shader_notify{shader_notify_},
      use_asynchronous_shaders{Settings::values.use_asynchronous_shaders.GetValue()},
      // KosmicKrisp's own disk cache already holds everything a VkPipelineCache would (its
      // shaders' MSL); loading one keeps a copy of the whole file in memory (about 1 GB for MKW).
      use_vulkan_pipeline_cache{Settings::values.use_vulkan_driver_pipeline_cache.GetValue() &&
                                device_.GetDriverID() != VK_DRIVER_ID_MESA_KOSMICKRISP},
      // Translation threads compile in parallel with the pipeline workers: not on drivers that
      // break with parallel compiles. A switch of their own (AsyncTranslation): the setting
      // use_asynchronous_shaders only decides the Switch 1 draw skip (BuiltPipeline).
      use_async_translation{AsyncTranslation() && !device.HasBrokenParallelShaderCompiling()},
      num_translation_threads{use_async_translation ? GetTotalTranslationWorkers() : 0},
      // The first pipeline worker waits for promoted builds only (with 2 workers or more).
      workers(device.HasBrokenParallelShaderCompiling() ? 1ULL : GetPipelineWorkers(device),
              "VkPipelineBuilder", {}, BuildPlacement(),
              [] { return true; }),
      serialization_thread(1, "VkPipelineSerialization", {},
                           Common::ThreadPlacement::Background),
      translation_workers(num_translation_threads, "VkPipelineTranslator", {},
                          BuildPlacement()) {
    if (BuildPlacement() == Common::ThreadPlacement::Default) {
        LOG_WARNING(Render_Vulkan, "EDEN_NX2_TEST_BUILD_QOS=default: pipeline workers at default "
                                   "QoS, no timing from this run");
    }
    if (!SessionStop::Enabled()) {
        Common::raise_waited_workers.store(false, std::memory_order_relaxed);
        LOG_WARNING(Render_Vulkan, "EDEN_NX2_TEST_QUIT_PLAIN=1: a stop neither ends nor raises builds");
    }
    if (device.GetDriverID() == VK_DRIVER_ID_MESA_KOSMICKRISP && KosmicKrispCompileSlots() != 0) {
        // KosmicKrisp admits compiles through an unordered gate: background compiles (boot loads,
        // builds no draw waits for) stay one below its slots, so a compile a draw waits for
        // (demand queue, stolen) always finds a worker and a KK slot.
        const size_t num_workers = GetPipelineWorkers(device);
        const size_t limit = std::clamp<size_t>(KosmicKrispCompileSlots() - 1, 1,
                                                std::max<size_t>(num_workers - 1, 1));
        if (num_workers > 1) {
            workers.SetBackgroundLimit(limit);
        }
        LOG_INFO(Render_Vulkan,
                 "KosmicKrisp: {} compile slots, {} pipeline workers, {} of them for background",
                 KosmicKrispCompileSlots(), num_workers, num_workers > 1 ? limit : num_workers);
    }
    if (use_async_translation) {
        LOG_INFO(Render_Vulkan, "Native graphics pipelines are translated on {} worker threads",
                 num_translation_threads);
    }
    skip_unbuilt_draws = Settings::values.async_shader_building.GetValue();
    // Its entries point at the last game's pipelines. (In place: it is no stack temporary.)
    std::construct_at(&pair_ledger);
    std::construct_at(&pair_kept_filter);
    pair_ledger.frame = 1;
    LOG_INFO(Render_Vulkan, "Native draws with pipelines still compiling: {}",
             skip_unbuilt_draws ? "skipped when the game cannot observe it (async shader "
                                  "building on; lossy: pop-in)"
                                : "wait for the build (async shader building off)");
    const auto& float_control{device.FloatControlProperties()};
    const VkDriverId driver_id{device.GetDriverID()};
    const VkShaderStageFlags subgroup_stages{device.GetSubgroupSupportedStages()};
    const auto subgroup_stage_bit{[subgroup_stages](VkShaderStageFlags flag, Shader::Stage stage) {
        return (subgroup_stages & flag) != 0 ? (1u << static_cast<u32>(stage)) : 0u;
    }};
    u32 supported_subgroup_stages{
        subgroup_stage_bit(VK_SHADER_STAGE_VERTEX_BIT, Shader::Stage::VertexA) |
        subgroup_stage_bit(VK_SHADER_STAGE_VERTEX_BIT, Shader::Stage::VertexB) |
        subgroup_stage_bit(VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT,
                           Shader::Stage::TessellationControl) |
        subgroup_stage_bit(VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT,
                           Shader::Stage::TessellationEval) |
        subgroup_stage_bit(VK_SHADER_STAGE_GEOMETRY_BIT, Shader::Stage::Geometry) |
        subgroup_stage_bit(VK_SHADER_STAGE_FRAGMENT_BIT, Shader::Stage::Fragment) |
        subgroup_stage_bit(VK_SHADER_STAGE_COMPUTE_BIT, Shader::Stage::Compute) |
        subgroup_stage_bit(VK_SHADER_STAGE_TASK_BIT_EXT, Shader::Stage::Task) |
        subgroup_stage_bit(VK_SHADER_STAGE_MESH_BIT_EXT, Shader::Stage::Mesh)};
    if (driver_id == VK_DRIVER_ID_MESA_TURNIP) {
        supported_subgroup_stages &= ~(1u << static_cast<u32>(Shader::Stage::Geometry));
    }
    profile = Shader::Profile{
        .supported_spirv = device.SupportedSpirvVersion(),
        .unified_descriptor_binding = true,
        .support_descriptor_aliasing = device.IsDescriptorAliasingSupported(),
        .support_int8 = device.IsInt8Supported(),
        .support_uniform_and_storage_buffer_8bit =
            device.IsUniformAndStorageBuffer8BitAccessSupported(),
        .support_storage_buffer_8bit = device.IsStorageBuffer8BitAccessSupported(),
        .support_int16 = device.IsShaderInt16Supported(),
        .support_uniform_and_storage_buffer_16bit =
            device.IsUniformAndStorageBuffer16BitAccessSupported(),
        .support_storage_buffer_16bit = device.IsStorageBuffer16BitAccessSupported(),
        .support_int64 = device.IsShaderInt64Supported(),
        .support_vertex_instance_id = false,
        .support_float_controls = device.IsKhrShaderFloatControlsSupported(),
        .support_separate_denorm_behavior =
            float_control.denormBehaviorIndependence == VK_SHADER_FLOAT_CONTROLS_INDEPENDENCE_ALL,
        .support_separate_rounding_mode =
            float_control.roundingModeIndependence == VK_SHADER_FLOAT_CONTROLS_INDEPENDENCE_ALL,
        .support_fp16_denorm_preserve = float_control.shaderDenormPreserveFloat16 != VK_FALSE,
        .support_fp32_denorm_preserve = float_control.shaderDenormPreserveFloat32 != VK_FALSE,
        .support_fp16_denorm_flush = float_control.shaderDenormFlushToZeroFloat16 != VK_FALSE,
        .support_fp32_denorm_flush = float_control.shaderDenormFlushToZeroFloat32 != VK_FALSE,
        .support_fp16_signed_zero_nan_preserve =
            float_control.shaderSignedZeroInfNanPreserveFloat16 != VK_FALSE,
        .support_fp32_signed_zero_nan_preserve =
            float_control.shaderSignedZeroInfNanPreserveFloat32 != VK_FALSE,
        .support_fp64_signed_zero_nan_preserve =
            float_control.shaderSignedZeroInfNanPreserveFloat64 != VK_FALSE,
        .support_explicit_workgroup_layout = device.IsKhrWorkgroupMemoryExplicitLayoutSupported(),
        .support_workgroup_layout_8bit_access =
            device.IsWorkgroupMemoryExplicitLayout8BitAccessSupported(),
        .support_workgroup_layout_16bit_access =
            device.IsWorkgroupMemoryExplicitLayout16BitAccessSupported(),
        .support_shader_quad_control = device.IsKhrShaderQuadControlSupported(),
        .support_quad_shuffles = device.IsSubgroupFeatureSupported(VK_SUBGROUP_FEATURE_QUAD_BIT),
        .support_vote = device.IsSubgroupFeatureSupported(VK_SUBGROUP_FEATURE_VOTE_BIT),
        .support_shuffle_relative =
            device.IsSubgroupFeatureSupported(VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT),
        .supported_subgroup_stages = supported_subgroup_stages,
        .support_viewport_index_layer_non_geometry =
            device.IsExtShaderViewportIndexLayerSupported(),
        .support_viewport_mask = device.IsNvViewportArray2Supported(),
        .support_typeless_image_loads = device.IsFormatlessImageLoadSupported(),
        .support_demote_to_helper_invocation =
            device.IsExtShaderDemoteToHelperInvocationSupported(),
        .support_int64_atomics = device.IsExtShaderAtomicInt64Supported(),
        .support_shared_int64_atomics = device.IsSharedInt64AtomicsSupported(),
        .support_derivative_control = true,
        .support_geometry_shader_passthrough = device.IsNvGeometryShaderPassthroughSupported(),
        .support_native_ndc = device.IsExtDepthClipControlSupported(),
        .support_scaled_attributes = !device.MustEmulateScaledFormats(),
        .support_multi_viewport = device.SupportsMultiViewport(),
        .support_geometry_streams = device.AreTransformFeedbackGeometryStreamsSupported(),
        .support_sampled_image_array_nonuniform_indexing =
            device.IsSampledImageArrayNonUniformIndexingSupported(),
        .support_storage_image_array_nonuniform_indexing =
            device.IsStorageImageArrayNonUniformIndexingSupported(),
        .support_uniform_texel_buffer_array_nonuniform_indexing =
            device.IsUniformTexelBufferArrayNonUniformIndexingSupported(),
        .support_storage_texel_buffer_array_nonuniform_indexing =
            device.IsStorageTexelBufferArrayNonUniformIndexingSupported(),

        .warp_size_potentially_larger_than_guest = device.IsWarpSizePotentiallyBiggerThanGuest(),

        .lower_left_origin_mode = false,
        .need_declared_frag_colors = false,
        .need_gather_subpixel_offset = driver_id == VK_DRIVER_ID_AMD_PROPRIETARY ||
                                       driver_id == VK_DRIVER_ID_AMD_OPEN_SOURCE ||
                                       driver_id == VK_DRIVER_ID_MESA_RADV ||
                                       driver_id == VK_DRIVER_ID_INTEL_PROPRIETARY_WINDOWS ||
                                       driver_id == VK_DRIVER_ID_INTEL_OPEN_SOURCE_MESA ||
                                       driver_id == VK_DRIVER_ID_QUALCOMM_PROPRIETARY ||
                                       driver_id == VK_DRIVER_ID_MESA_TURNIP,

        .has_broken_spirv_clamp = driver_id == VK_DRIVER_ID_INTEL_PROPRIETARY_WINDOWS,
        .has_broken_spirv_position_input = driver_id == VK_DRIVER_ID_QUALCOMM_PROPRIETARY,
        .has_broken_unsigned_image_offsets = false,
        .has_broken_signed_operations = false,
        .has_broken_fp16_float_controls = driver_id == VK_DRIVER_ID_NVIDIA_PROPRIETARY,
        .has_broken_fp32_denorm_flush = driver_id == VK_DRIVER_ID_QUALCOMM_PROPRIETARY,
        .ignore_nan_fp_comparisons = false,
        .has_broken_spirv_subgroup_mask_vector_extract_dynamic =
            driver_id == VK_DRIVER_ID_QUALCOMM_PROPRIETARY &&
            device.GetDriverVersion() < VK_MAKE_VERSION(512, 672, 0),
        .has_broken_spirv_subgroup_shuffle = driver_id == VK_DRIVER_ID_QUALCOMM_PROPRIETARY,
        .max_subgroup_size = device.GetMaxSubgroupSize(),
        .has_broken_robust =
            device.IsNvidia() && device.GetNvidiaArch() <= NvidiaArchitecture::Arch_Pascal,
        .min_ssbo_alignment = device.GetStorageBufferAlignment(),
        .max_user_clip_distances = device.GetMaxUserClipDistances()
    };

    host_info = Shader::HostTranslateInfo{
        .min_ssbo_alignment = device.GetStorageBufferAlignment(),
        .max_per_stage_descriptor_sampled_images = device.GetMaxPerStageDescriptorSampledImages(),
        .max_per_stage_resources = device.GetMaxPerStageResources(),
        .max_per_stage_descriptor_storage_buffers = device.GetMaxPerStageDescriptorStorageBuffers(),
        .max_per_stage_descriptor_samplers = device.GetMaxPerStageDescriptorSamplers(),
        .max_descriptor_set_samplers = device.GetMaxDescriptorSetSamplers(),
        .max_descriptor_set_uniform_buffers = device.GetMaxDescriptorSetUniformBuffers(),
        .max_descriptor_set_uniform_buffers_dynamic = device.GetMaxDescriptorSetUniformBuffersDynamic(),
        .max_descriptor_set_storage_buffers = device.GetMaxDescriptorSetStorageBuffers(),
        .max_descriptor_set_storage_buffers_dynamic = device.GetMaxDescriptorSetStorageBuffersDynamic(),
        .max_descriptor_set_sampled_images = device.GetMaxDescriptorSetSampledImages(),
        .max_descriptor_set_storage_images = device.GetMaxDescriptorSetStorageImages(),
        .max_descriptor_set_input_attachements = device.GetMaxDescriptorSetInputAttachments(),
        .support_narrow_storage = profile.support_descriptor_aliasing && profile.support_int8 && profile.support_storage_buffer_8bit &&
                                  profile.support_int16 && profile.support_storage_buffer_16bit,
        .support_float64 = device.IsFloat64Supported(),
        .support_float16 = device.IsFloat16Supported(),
        .support_int64 = device.IsShaderInt64Supported(),
        .needs_demote_reorder = driver_id == VK_DRIVER_ID_AMD_PROPRIETARY ||
                                driver_id == VK_DRIVER_ID_AMD_OPEN_SOURCE ||
                                driver_id == VK_DRIVER_ID_SAMSUNG_PROPRIETARY,
        .support_snorm_render_buffer = true,
        .support_viewport_index_layer = device.IsExtShaderViewportIndexLayerSupported(),
        .support_viewport_mask = device.IsNvViewportArray2Supported(),
        .support_geometry_shader_passthrough = device.IsNvGeometryShaderPassthroughSupported(),
        .support_conditional_barrier = device.SupportsConditionalBarriers(),
        .single_lane_geometry_subgroups = !profile.SupportsSubgroupStage(Shader::Stage::Geometry),
        // The arrays are indexed per invocation, which needs nonuniform indexing to be defined.
        .support_handle_table_arrays = device.IsSampledImageArrayNonUniformIndexingSupported(),
    };
    host_info.keep_write_reach = true; // the book asks what a dispatch writes
    host_info.ApplyDescriptorLimitPolicy();
    LOG_INFO(Render_Vulkan, "light tables: {}",
             host_info.support_handle_table_arrays
                 ? "on (fragment handle tables bind descriptor arrays)"
                 : "off (no nonuniform sampled image array indexing)");
    // Both change the SPIR-V of compute shaders with float atomics: the driver pipeline cache
    // gets its own file when atomic_subgroup is in effect (vulkan_pipelines{,_direct}_asg.bin);
    // vulkan{,_direct}.bin holds guest programs, shared.
    profile.atomic_subgroup =
        device.IsSubgroupFeatureSupported(VK_SUBGROUP_FEATURE_BASIC_BIT) &&
        device.IsSubgroupFeatureSupported(VK_SUBGROUP_FEATURE_VOTE_BIT) &&
        device.IsSubgroupFeatureSupported(VK_SUBGROUP_FEATURE_BALLOT_BIT) &&
        device.IsSubgroupFeatureSupported(VK_SUBGROUP_FEATURE_SHUFFLE_BIT) &&
        profile.SupportsSubgroupStage(Shader::Stage::Compute) &&
        !profile.has_broken_spirv_subgroup_shuffle;
    LOG_INFO(Render_Vulkan, "atomic subgroup: {}",
             profile.atomic_subgroup ? "on"
                                     : "off (no subgroup vote/ballot/shuffle in compute, or "
                                       "a subgroup driver quirk)");
    profile.native_f32_add = device.IsShaderBufferFloat32AtomicAddSupported() &&
                             profile.support_descriptor_aliasing;
    LOG_INFO(Render_Vulkan, "native float atomic add: {}",
             profile.native_f32_add
                 ? "storage f32 add sites outside the atomic subgroup path"
                 : "off (no shaderBufferFloat32AtomicAdd or descriptor aliasing)");
    profile.route_loop = device.IsShaderStorageBufferArrayNonUniformIndexingSupported();
    LOG_INFO(Render_Vulkan, "route loop: {}",
             profile.route_loop ? "on" : "off (no shaderStorageBufferArrayNonUniformIndexing)");
    if (VideoCommon::Nx2Direct::Enabled()) {
        // Storage buffer offsets against host bases, in push constant words after the
        // rescaling and render area ones.
        const u32 push_bytes = static_cast<u32>(
            (std::min)(device.GetMaxPushConstantsSize(), VkDeviceSize{256}));
        host_info.storage_host_bases = true;
        profile.storage_base_slots =
            push_bytes > Shader::Backend::SPIRV::STORAGE_BASES_OFFSET
                ? (std::min)((push_bytes - Shader::Backend::SPIRV::STORAGE_BASES_OFFSET) / 4,
                             Shader::Backend::SPIRV::MAX_STORAGE_BASES)
                : 0;
        LOG_INFO(Render_Vulkan, "nx2direct: storage buffer host bases, {} push constant words",
                 profile.storage_base_slots);
    }

    if (device.GetMaxVertexInputAttributes() < Maxwell::NumVertexAttributes) {
        LOG_WARNING(Render_Vulkan, "maxVertexInputAttributes is too low: {} < {}",
                    device.GetMaxVertexInputAttributes(), Maxwell::NumVertexAttributes);
    }
    if (device.GetMaxVertexInputBindings() < Maxwell::NumVertexArrays) {
        LOG_WARNING(Render_Vulkan, "maxVertexInputBindings is too low: {} < {}",
                    device.GetMaxVertexInputBindings(), Maxwell::NumVertexArrays);
    }

    LOG_INFO(Render_Vulkan, "DynamicState setting value: {}", u32(Settings::values.dyna_state.GetValue()));

    dynamic_features = {};
    dynamic_features.driver_id = device.GetDriverID();
    dynamic_features.driver_version = device.GetDriverVersion();

    // User granularity enforced in vulkan_device.cpp switch statement:
    //   Level 0: Core Dynamic States only
    //   Level 1: Core + EDS1
    //   Level 2: Core + EDS1 + EDS2 (accumulative)
    //   Level 3: Core + EDS1 + EDS2 + EDS3 (accumulative)
    // Here we only verify if extensions were successfully loaded by the device

    dynamic_features.has_extended_dynamic_state =
        device.IsExtExtendedDynamicStateSupported();

    dynamic_features.has_extended_dynamic_state_2 =
        device.IsExtExtendedDynamicState2Supported();
    dynamic_features.has_extended_dynamic_state_2_logic_op =
        device.IsExtExtendedDynamicState2ExtrasSupported();
    dynamic_features.has_extended_dynamic_state_2_patch_control_points = false;

    dynamic_features.has_extended_dynamic_state_3_blend =
        device.IsExtExtendedDynamicState3BlendingSupported();
    dynamic_features.has_extended_dynamic_state_3_enables =
        device.IsExtExtendedDynamicState3EnablesSupported();
    dynamic_features.has_color_write_enable =
        device.IsExtColorWriteEnableSupported();
    dynamic_features.has_dynamic_state3_depth_clamp_enable =
        dynamic_features.has_extended_dynamic_state_3_enables &&
        device.SupportsDynamicState3DepthClampEnable();
    dynamic_features.has_dynamic_state3_logic_op_enable =
        dynamic_features.has_extended_dynamic_state_3_enables &&
        device.SupportsDynamicState3LogicOpEnable();
    dynamic_features.has_dynamic_state3_line_stipple_enable =
        dynamic_features.has_extended_dynamic_state_3_enables &&
        device.SupportsDynamicState3LineStippleEnable();

    // VIDS: Independent toggle (not affected by dyna_state levels)
    dynamic_features.has_dynamic_vertex_input =
        device.IsExtVertexInputDynamicStateSupported() &&
        Settings::values.vertex_input_dynamic_state.GetValue();

    dynamic_features.has_provoking_vertex = device.IsExtProvokingVertexSupported();
    dynamic_features.has_provoking_vertex_first_mode =
        device.SupportsProvokingVertexFirstMode();
    dynamic_features.has_provoking_vertex_last_mode =
        device.SupportsProvokingVertexLastMode();
    dynamic_features.has_provoking_vertex_tf_preserve =
        device.SupportsTransformFeedbackProvokingVertexPreservation();
}

// KosmicKrisp: no merge of its stored pipeline archives starts from here on.
static void StopArchiveMerge() {
#ifdef __APPLE__
    for (u32 i = 0, n = _dyld_image_count(); i < n; ++i) {
        const char* const name = _dyld_get_image_name(i);
        if (name == nullptr || std::strstr(name, "libvulkan_kosmickrisp") == nullptr) {
            continue;
        }
        if (void* const handle = dlopen(name, RTLD_LAZY | RTLD_NOLOAD)) {
            if (const auto stop{
                    reinterpret_cast<void (*)()>(dlsym(handle, "kk_stop_compaction"))}) {
                stop();
            }
            dlclose(handle);
        }
        return;
    }
#endif
}

void PipelineCache::StopBuilds() {
    session_stop.Set();
    StopArchiveMerge();
    if (SessionStop::Enabled()) {
        workers.RaiseWorkers();
        translation_workers.RaiseWorkers();
        serialization_thread.RaiseWorkers();
    }
}

PipelineCache::~PipelineCache() {
    using Clock = std::chrono::steady_clock;
    auto ms{[last = Clock::now()]() mutable {
        const auto now{Clock::now()};
        return std::chrono::duration_cast<std::chrono::milliseconds>(now - std::exchange(last, now))
            .count();
    }};
    LogUnbuiltSkipCensus("final");
    // Queued driver cache snapshots skip their work: the final one below covers them.
    shutting_down.store(true, std::memory_order_release);
    // The final snapshot after the compiles running now: the scheduler thread's (stolen; the GPU
    // thread is done, and the scheduler outlives the rasterizer), then the translation workers
    // (they queue compiles) and the pipeline workers, each finishing its current job and dropping
    // the queued ones.
    scheduler.WaitWorker();
    const auto scheduler_ms{ms()};
    std::stop_source stop;
    stop.request_stop();
    translation_workers.WaitForRequests(stop.get_token());
    const auto translation_ms{ms()};
    workers.WaitForRequests(stop.get_token());
    const auto build_ms{ms()};
    // Every record queued: the next start builds from them what was not finished here.
    serialization_thread.WaitForRequests();
    LOG_INFO(Render_Vulkan,
             "Pipeline cache closed: scheduler {} ms, translations {} ms, builds {} ms, records {} ms",
             scheduler_ms, translation_ms, build_ms, ms());
    if (disk_statistics) {
        disk_statistics->Report();
    }
    if (use_vulkan_pipeline_cache && !vulkan_pipeline_cache_filename.empty()) {
        SerializeVulkanPipelineCache(vulkan_pipeline_cache_filename, vulkan_pipeline_cache,
                                     CacheVersion());
    }
}

GraphicsPipeline* PipelineCache::CurrentGraphicsPipeline(LateDraw* late) {
    if (!RefreshStages(graphics_key.unique_hashes)) {
        current_pipeline = nullptr;
        return nullptr;
    }
    // Refresh rewrites the attribute types only when the vertex input changed: it gets the
    // unmasked ones back, so that a vertex draw after a mesh draw does not inherit the mask.
    graphics_key.state.attribute_types = vertex_attribute_types;
    graphics_key.state.Refresh(*maxwell3d, dynamic_features);
    vertex_attribute_types = graphics_key.state.attribute_types;
    MaskMeshAttributes(graphics_key.state);

    if (current_pipeline) {
        GraphicsPipeline* const next{current_pipeline->Next(graphics_key)};
        if (next) {
            current_pipeline = next;
            return BuiltPipeline(current_pipeline);
        }
    }
    return CurrentGraphicsPipelineSlowPath(late);
}

bool PipelineCache::DrawLeavesNothing() {
    const auto& regs{maxwell3d->regs};
    return regs.rasterize_enable == 0 && regs.transform_feedback_enabled != 0 &&
           !device.IsExtTransformFeedbackSupported() &&
           RefreshStages(graphics_key.unique_hashes) && StagesStoreFree();
}

[[gnu::noinline]] void PipelineCache::MaskMeshAttributes(
    FixedPipelineState& state) const noexcept {
    if (dynamic_features.has_dynamic_vertex_input &&
        maxwell3d->GetNativeMacroEngine().native_turing && maxwell3d->regs.IsMeshEnabled()) {
        state.attribute_types = 0;
    }
}

std::optional<PipelineCache::PrepStageInfos> PipelineCache::FindPrepStageInfos() {
    using Counter = VideoCommon::Nx2Perf::Counter;
    GraphicsPipelineCacheKey key{graphics_key};
    std::array<std::shared_ptr<const ShaderInfo>, Maxwell::MaxShaderProgram> programs;
    const u64 mapping_gen{gpu_memory->MappingGeneration()};
    const auto with_deps = [&](PrepStageInfos stages) {
        stages.deps = PrepDeps(programs);
        stages.mapping_gen = mapping_gen;
        return stages;
    };
    if (!LookupStages(key.unique_hashes, &programs)) {
        // A program no draw made yet: its info as a draw would make it (once per program).
        if (!PrepMakeStages() || !LookupStages(key.unique_hashes, &programs)) {
            return std::nullopt;
        }
    }
    {
        // Refresh clears the dirty flags it consumes; this copy must leave them for the real key
        // (CurrentGraphicsPipeline), or the next draw keeps stale state (blending is static
        // pipeline state on KK).
        auto& flags{maxwell3d->dirty.flags};
        const bool vertex_input{flags[Dirty::VertexInput]};
        const bool viewport_swizzles{flags[Dirty::ViewportSwizzles]};
        const bool blending{flags[Dirty::Blending]};
        key.state.attribute_types = vertex_attribute_types;
        key.state.Refresh(*maxwell3d, dynamic_features);
        MaskMeshAttributes(key.state);
        if (vertex_input || viewport_swizzles || blending) {
            flags[Dirty::VertexInput] = vertex_input;
            flags[Dirty::ViewportSwizzles] = viewport_swizzles;
            flags[Dirty::Blending] = blending;
        }
    }
    if (const auto it{graphics_cache.find(key)}; it != graphics_cache.end() && it->second) {
        // The key's own pipeline: its infos were set when it was made (the build only compiles),
        // and every draw with the key uses them.
        return with_deps({it->second->StageInfos(), it->second->ConfiguredStages()});
    }
    if (std::ranges::all_of(programs, [](const auto& program) {
            return program == nullptr || program->store_free;
        })) {
        // No program can write memory (a proof on its code, whatever the environments): no
        // slots. The dropped draw rebinds nothing, so no stage is claimed replaced and the
        // stale bindings of earlier draws stay in the prediction (TFB on: the publish and the
        // front make it a wildcard).
        return with_deps({{}, 0, 0});
    }
    // A translation for a dropped draw would fit that draw's environments, while its signature
    // would stand for every later draw of the programs: the set stays unknown.
    return std::nullopt;
}

// EDEN_NX2_COMPUTE_LOOKAHEAD=1 (measurement only): how early a compute kernel could be known
// before its pipeline is requested. The guest writes a kernel's QMD (the pipeline key: code
// address, shared size, block size) into memory of its own choice and names it in a command
// list, so the submit of that list is the first moment the emulator can find it; the thread
// that parses command lists reads it next; the dispatch runs, and the pipeline is requested,
// where the rasterizer is (with the draw prep worker: the back thread, later). Lines (stderr),
// all times CLOCK_MONOTONIC_RAW ns as in the pipeline log:
//   complook front p=<guest present> ns=<now> code=<kernel code address> qmd=<QMD address, 0:
//     not among the reads kept> read_ns=<when that QMD was read> qmd_submit_ns=<when the guest
//     had submitted the command list taken last at that read> cur_submit_ns=<the same, now>
//     (KeplerCompute::LookaheadNoteDispatch: the first dispatch of each code address, parser)
//   complook new p= ns= hash=<kernel> code=<kernel code address>
//     (here: a new compute pipeline, where the dispatch runs)
// Joined by code address, and with the pipeline log (req_ns, sw0, sw1) by kernel hash, by
// an offline script. Out of line and noexcept:
// CurrentComputePipeline keeps its control flow.
[[gnu::noinline]] void PipelineCache::ComputeLookaheadNew(const ShaderInfo* shader) noexcept {
    const unsigned long long now = Tegra::ComputeLookaheadNowNs();
    if (now == 0) {
        return;
    }
    const GPUVAddr code = kepler_compute->regs.code_loc.Address() +
                          kepler_compute->launch_description.program_start;
    std::fprintf(stderr, "complook new p=%llu ns=%llu hash=%016llx code=%llx\n",
                 static_cast<unsigned long long>(
                     Core::g_nx2_present_count.load(std::memory_order_relaxed)),
                 now, static_cast<unsigned long long>(shader->unique_hash),
                 static_cast<unsigned long long>(code));
}

namespace {
// No overlap with a decoded QMD. Legacy native records can only serve layout-free programs.
constexpr u64 UnknownLocalLayout = ~u64{};

u64 RecordLayout(const VideoCommon::FileEnvironment& env) {
    const auto high = env.LocalMemoryHighSize();
    return high ? (u64{*high} << 32) | env.LocalMemorySize() : UnknownLocalLayout;
}
} // namespace

bool PipelineCache::ComputeEntry::Contains(u64 layout) const {
    if (pipeline) {
        return true;
    }
    const auto it = layouts.find(layout);
    return it != layouts.end() && it->second.pipeline;
}

void PipelineCache::ComputeEntry::Install(std::unique_ptr<ComputePipeline> built) {
    if (built->local_layout) {
        layouts[*built->local_layout].pipeline = std::move(built);
    } else {
        pipeline = std::move(built);
    }
}

ComputePipeline* PipelineCache::CurrentComputePipeline() {

    const ShaderInfo* const shader{ComputeShader()};
    if (!shader) {
        return nullptr;
    }
    const auto& qmd{kepler_compute->launch_description};
    const ComputePipelineCacheKey key{
        .unique_hash = shader->unique_hash,
        .shared_memory_size = qmd.shared_alloc,
        .workgroup_size{qmd.block_dim_x, qmd.block_dim_y, qmd.block_dim_z},
    };
    const auto [pair, is_new]{compute_cache.try_emplace(key)};
    auto& entry{pair->second};
    if (ComputePipeline* const current = entry.pipeline.get()) {
        if (current->check_dispatch.load(std::memory_order_relaxed)) [[unlikely]] {
            return RebuildIfUnboundSlotFilled(key, shader, entry, entry.pipeline);
        }
        return current;
    }
    if (is_new) {
        ComputeLookaheadNew(shader);
    }
    return LookupComputeLayout(key, shader, entry);
}

ComputePipeline* PipelineCache::LookupComputeLayout(const ComputePipelineCacheKey& key,
                                                     const ShaderInfo* shader, ComputeEntry& entry) {
    const auto& qmd = kepler_compute->launch_description;
    const u32 total = qmd.local_pos_alloc + qmd.local_crs_alloc;
    const u32 high = kepler_compute->IsNativeMode() ? qmd.local_crs_alloc.Value() : 0;
    const u64 layout = (u64{high} << 32) | total;
    const auto it = entry.layouts.find(layout);
    if (it != entry.layouts.end()) {
        auto& slot = it->second;
        if (ComputePipeline* const current = slot.pipeline.get()) {
            if (current->check_dispatch.load(std::memory_order_relaxed)) [[unlikely]] {
                return RebuildIfUnboundSlotFilled(key, shader, entry, slot.pipeline);
            }
            return current;
        }
        // Refused live translations are retried only after the offending register changes.
        if (!slot.refused_bound_buffer ||
            !VideoCommon::RetryComputeHandleBankRefusal(*slot.refused_bound_buffer,
                                                        kepler_compute->regs.tex_cb_index,
                                                        slot.handle_bank_retries)) {
            return nullptr;
        }
        ++slot.handle_bank_retries;
        slot.refused_bound_buffer.reset();
    }
    const auto build_log{RequestComputeBuild(key, "run")};
    std::optional<u32> refused;
    auto built = CreateComputePipeline(key, shader, build_log, {}, &refused);
    FinishBuildRequest(build_log, built != nullptr, true);
    auto* const result = built.get();
    if (!built) {
        entry.layouts[layout].refused_bound_buffer = refused;
    } else {
        if (!built->local_layout && it != entry.layouts.end()) {
            entry.layouts.erase(it);
        }
        entry.Install(std::move(built));
    }
    return result;
}

namespace {
constexpr u32 MaxComputeRebuilds = 4;

// A cache load builds a key's first record; one with unbound slots is rebuilt at its first
// dispatch that fills one (once a session), the later records stay for a first that fails.
// (Upstream orders a key's records before building them; our load streams the first one into a
// worker.)

/// "c4[0xd0]", with "[0x18]" after it for a pointer-table entry.
std::string FormatPointerSlot(const Shader::StoragePointerSlot& slot) {
    std::string text = fmt::format("c{}[{:#x}]", slot.index, slot.offset);
    if (slot.indirect) {
        text += fmt::format("[{:#x}]", *slot.indirect);
    }
    return text;
}
} // Anonymous namespace

ComputePipeline* PipelineCache::RebuildIfUnboundSlotFilled(const ComputePipelineCacheKey& key,
                                                           const ShaderInfo* shader,
                                                           ComputeEntry& entry,
                                                           std::unique_ptr<ComputePipeline>& slot) {
    while (!retired_compute_pipelines.empty() &&
           scheduler.IsFree(retired_compute_pipelines.front().first) &&
           retired_compute_pipelines.front().second->BuildOver()) {
        retired_compute_pipelines.pop_front();
    }
    ComputePipeline* const current = slot.get();
    if (current->from_record && current->BuildFailed() && !current->pending_rebuild) {
        // The boot load does not wait for driver jobs. A failed record must not poison live use.
        const auto layout = current->local_layout;
        retired_compute_pipelines.emplace_back(scheduler.CurrentTick(), std::move(slot));
        if (layout) {
            entry.layouts.erase(*layout);
        }
        return LookupComputeLayout(key, shader, entry);
    }
    if (current->pending_rebuild) {
        ComputePipeline& pending = *current->pending_rebuild;
        if (!pending.BuildOver()) {
            return current;
        }
        if (pending.BuildFailed()) {
            // Keep the working pipeline when the rebuild's driver compile failed.
            LOG_WARNING(Render_Vulkan, "Keeping compute shader {:016x}: its rebuild failed to "
                        "compile", key.unique_hash);
            retired_compute_pipelines.emplace_back(scheduler.CurrentTick(),
                                                   std::move(current->pending_rebuild));
            current->pointer_rebuilds = MaxComputeRebuilds;
            return current;
        }
        auto rebuilt = std::move(current->pending_rebuild);
        rebuilt->pointer_rebuilds = current->pointer_rebuilds + 1;
        retired_compute_pipelines.emplace_back(scheduler.CurrentTick(), std::move(slot));
        if (&slot == &entry.pipeline && rebuilt->local_layout) {
            // A shared translation's rebuild was captured for A. B can observe its completion,
            // but must look up B, not consume A or keep using the superseded shared translation.
            if (entry.Contains(*rebuilt->local_layout)) {
                // An exact variant can predate the shared one. Keep its in-flight work alive.
                retired_compute_pipelines.emplace_back(scheduler.CurrentTick(), std::move(rebuilt));
            } else {
                entry.Install(std::move(rebuilt));
            }
            return LookupComputeLayout(key, shader, entry);
        }
        slot = std::move(rebuilt);
        return slot.get();
    }
    if (current->pointer_rebuilds >= MaxComputeRebuilds) {
        return current;
    }
    const auto& qmd{kepler_compute->launch_description};
    const auto mapped = [this](GPUVAddr address) {
        return address != 0 && gpu_memory->IsWithinGPUAddressRange(address) &&
               gpu_memory->IsFullyMappedRange(address, 1);
    };
    // The slots are sorted with a table's entries after their slot: each slot is read once.
    const Shader::StoragePointerSlot* filled = nullptr;
    GPUVAddr filled_address{};
    u64 read_key = ~u64{0};
    GPUVAddr read_value{};
    bool read_ok{};
    for (const Shader::StoragePointerSlot& unbound : current->unbound_pointer_slots) {
        const u64 slot_key = (u64{unbound.index} << 32) | unbound.offset;
        if (slot_key != read_key) {
            read_key = slot_key;
            read_ok = false;
            const u32 index = unbound.index;
            const u32 offset = unbound.offset;
            if (index >= qmd.const_buffer_config.size() ||
                ((qmd.const_buffer_enable_mask >> index) & 1) == 0) {
                continue;
            }
            const auto& cbuf{qmd.const_buffer_config[index]};
            if (offset + sizeof(u64) > cbuf.size) {
                continue; // the translator reads past the bound size as zero, too
            }
            const GPUVAddr word{cbuf.Address() + offset};
            if (!gpu_memory->IsFullyMappedRange(word, sizeof(u64))) {
                continue;
            }
            read_value = gpu_memory->Read<u64>(word);
            read_ok = true;
        }
        if (!read_ok) {
            continue;
        }
        GPUVAddr address = read_value;
        if (unbound.indirect) {
            // A pointer-table entry: read through the table as the translation read it
            // (IsCbufIndirectStorageBufferPointer).
            const u32 indirect = *unbound.indirect;
            if (!mapped(address) ||
                !gpu_memory->IsFullyMappedRange(address + indirect, sizeof(u64))) {
                continue;
            }
            address = gpu_memory->Read<u64>(address + indirect);
        }
        if (mapped(address)) {
            filled = &unbound;
            filled_address = address;
            break;
        }
    }
    if (!filled) {
        return current;
    }
    ++compute_slot_rebuilds;
    LOG_INFO(Render_Vulkan,
             "Compute rebuilt: slot filled after capture: {:016x} {} was unbound at translation "
             "and now points to {:#x}; rebuild {} of {}, {} this session",
             key.unique_hash, FormatPointerSlot(*filled), filled_address,
             current->pointer_rebuilds + 1, MaxComputeRebuilds, compute_slot_rebuilds);
    // The translation dropped accesses through a pointer that was unbound back then (null,
    // unmapped, or a pointer-table entry). Which slots the game fills depends on the area and the
    // moment, so the new one keeps binding every pointer this one binds, null now or not (a null
    // pointer binds nothing).
    const auto build_log{RequestComputeBuild(key, "rebuild")};
    auto rebuilt{CreateComputePipeline(key, shader, build_log, current->mapped_pointers)};
    FinishBuildRequest(build_log, rebuilt != nullptr, true);
    if (!rebuilt) {
        // Keep the working translation when the new one can't be built (a narrow access that now
        // stays global across two buffers, say), and stop retrying.
        LOG_WARNING(Render_Vulkan, "Keeping compute shader {:016x}: its rebuild failed",
                    key.unique_hash);
        current->pointer_rebuilds = MaxComputeRebuilds;
        return current;
    }
    // The driver compiles it on a worker; this one keeps running until it is built.
    current->pending_rebuild = std::move(rebuilt);
    return current;
}

// Set while this thread translates a graphics record at boot with light tables:
// CreateGraphicsPipeline drops one that binds a pointer word its capture saw unmapped
// (Shader::Info::binds_unmapped_pointer_word: graphics translations aren't rebuilt when the pointer
// fills) before it constructs the pipeline, and sets the flag. The game's next draw of it captures
// it again.
static thread_local bool* t_dropped_unmapped_pointer_word{};

void PipelineCache::LoadDiskResources(u64 title_id, std::stop_token stop_loading,
                                      const VideoCore::DiskResourceLoadCallback& callback) {
    if (title_id == 0 || stop_loading.stop_requested()) {
        return;
    }
    // A stop while loading ends the emulation: the load waits only for the jobs that run.
    const std::stop_callback stop_compiles{stop_loading, [this] { StopBuilds(); }};
    const auto shader_dir{Common::FS::GetEdenPath(Common::FS::EdenPath::ShaderDir)};
    const auto base_dir{shader_dir / fmt::format("{:016x}", title_id)};
    const auto driver_cache_filename{
        base_dir / fmt::format(
                       "vulkan_pipelines{}{}{}{}.bin", CacheSuffix(),
                       profile.atomic_subgroup ? "_asg" : "",
                       // Shader::Profile::route_loop changes the SPIR-V of shaders with
                       // runtime-routed global accesses and their storage buffer layout.
                       profile.route_loop ? "_rl" : "",
                       // Light tables change the SPIR-V of handle table shaders.
                       host_info.support_handle_table_arrays ? "_lt" : "")};
    // Another title's driver cache replaces vulkan_pipeline_cache below; the same title keeps it
    // (and the earlier load's compiles keep running).
    const bool swap_driver_cache =
        use_vulkan_pipeline_cache && vulkan_pipeline_cache_filename != driver_cache_filename;
    if (!pipeline_cache_filename.empty()) {
        if (swap_driver_cache) {
            // The earlier load's driver compiles use the old cache: the ones the scheduler thread
            // stole (the GPU thread is idle now; their queue entries no-op at once, so the
            // pipeline workers' drain does not cover them), then the workers'.
            scheduler.WaitWorker();
            // A stop ends the wait once the running compiles are done (as the destructor's).
            workers.WaitForRequests(stop_loading);
        }
        serialization_thread.WaitForRequests();
        // Not open when no record was new since the last close: closing then fails, and nobody
        // catches it here. Nor a last write that fails.
        pipeline_cache_file.exceptions(std::ios::goodbit);
        pipeline_cache_file.close();
        if (stop_loading.stop_requested()) {
            return; // The old driver cache stays, and is saved at shutdown.
        }
        if (swap_driver_cache && !vulkan_pipeline_cache_filename.empty()) {
            SerializeVulkanPipelineCache(vulkan_pipeline_cache_filename, vulkan_pipeline_cache,
                                         CacheVersion());
        }
    }

    if (!Common::FS::CreateDir(shader_dir) || !Common::FS::CreateDir(base_dir)) {
        LOG_ERROR(Common_Filesystem, "Failed to create pipeline cache directories");
        return;
    }
    pipeline_cache_filename = base_dir / fmt::format("vulkan{}.bin", CacheSuffix());
    if (host_info.support_handle_table_arrays) {
        // Light tables: their own guest record file. A record captured with them doesn't hold
        // the constant buffer and texture reads the earlier search makes without them (handle
        // programs read none), so a boot without them would reject it; the file without them
        // never receives one. It starts as a copy of that file (whose records translate with
        // them: those reads are a superset).
        const auto shared_filename{pipeline_cache_filename};
        pipeline_cache_filename = base_dir / fmt::format("vulkan{}_lt.bin", CacheSuffix());
        std::error_code ec;
        if (!std::filesystem::exists(pipeline_cache_filename, ec) &&
            std::filesystem::exists(shared_filename, ec)) {
            const auto temp{base_dir / fmt::format("vulkan{}_lt.bin.copy.tmp", CacheSuffix())};
            std::filesystem::copy_file(shared_filename, temp,
                                       std::filesystem::copy_options::overwrite_existing, ec);
            if (!ec) {
                std::filesystem::rename(temp, pipeline_cache_filename, ec);
            }
            LOG_INFO(Render_Vulkan, "light tables: guest records {} from {}{}",
                     pipeline_cache_filename.filename().string(),
                     shared_filename.filename().string(), ec ? " failed: " + ec.message() : "");
            if (ec) {
                std::filesystem::remove(temp, ec);
            }
        }
    }

    if (swap_driver_cache) {
        vulkan_pipeline_cache_filename = driver_cache_filename;
        vulkan_pipeline_cache =
            LoadVulkanPipelineCache(vulkan_pipeline_cache_filename, CacheVersion());
        // The flush intervals scale with the cache size (the file's, until the next snapshot),
        // and count from the load, as they did from the snapshot the blocking load ended with.
        std::error_code ec;
        const auto file_size = std::filesystem::file_size(vulkan_pipeline_cache_filename, ec);
        last_cache_size.store(ec ? 0 : static_cast<size_t>(file_size), std::memory_order_relaxed);
        last_snapshot_ns.store(VideoCommon::PipelineLog::NowNs(), std::memory_order_relaxed);
    }

    // The boot waits only for the translations (demand priority on the pipeline workers); the
    // driver compiles stay queued at background priority while the game runs. A draw that needs
    // a pipeline still compiling promotes or steals its compile (PipelineBuildJob).
    struct {
        std::mutex mutex;
        std::condition_variable translated;
        size_t total{};
        size_t built{};
        /// Keys with a later record (later_graphics, later_compute): handled after the queued
        /// ones, part of the progress the callback gets.
        size_t later{};
        bool has_loaded{};
    } state;
    // A key twice in the file would destroy the second pipeline with its compile still queued.
    std::unordered_set<GraphicsPipelineCacheKey> graphics_keys;
    // The last later record of a key, and the keys whose first record gave no pipeline: it
    // was dropped as frozen with a null pointer (light tables, t_dropped_unmapped_pointer_word)
    // or translation could not rebuild it (a record of an older version). Such a key loads its
    // later record (the recapture play appended) once the others are translated; without that
    // the first record would fail at every boot and play would capture the key again each time.
    std::unordered_map<GraphicsPipelineCacheKey, std::vector<FileEnvironment>> later_graphics;
    std::vector<GraphicsPipelineCacheKey> dropped_graphics;
    std::unordered_set<ComputePipelineCacheKey> compute_keys;
    std::unordered_map<ComputePipelineCacheKey, std::unordered_map<u64, FileEnvironment>> later_compute;
    // The fixed pipeline states (MeshClassState) the task/mesh records were built with and how
    // many records have each: the states the game draws task/mesh pipelines with.
    MeshStateCounts mesh_states;
    const auto load_begin = std::chrono::steady_clock::now();
    // Driver compiles of this load still running, plus one held until the translations are done.
    // The last one out saves the driver pipeline cache they filled (else only a later runtime
    // flush or the exit would, and a crash loses the warm-up).
    const auto compiles_left = std::make_shared<std::atomic<size_t>>(1);
    // Also every VULKAN_CACHE_FLUSH_PIPELINES compiles while a long warm-up runs, as often as the
    // runtime flush at most (on the thread that finished a compile).
    const auto compiles_done = std::make_shared<std::atomic<size_t>>(0);
    const auto compile_done = [this, compiles_left, compiles_done, load_begin] {
        const bool last = compiles_left->fetch_sub(1, std::memory_order_acq_rel) == 1;
        const bool periodic =
            (compiles_done->fetch_add(1, std::memory_order_relaxed) + 1) %
                VULKAN_CACHE_FLUSH_PIPELINES == 0;
        if (periodic && !last) {
            RequestDriverCacheSnapshot(false);
        }
        // The final snapshot only after compiles that missed the driver cache (a warm boot's
        // batch of hits ends in about a second; else the periodic flush or the exit saves it).
        if (last && std::chrono::steady_clock::now() - load_begin >=
                        std::chrono::seconds{DISK_BATCH_SNAPSHOT_SECONDS}) {
            RequestDriverCacheSnapshot(true);
        }
    };

    if (device.IsKhrPipelineExecutablePropertiesEnabled() && !disk_statistics) {
        disk_statistics = std::make_unique<PipelineStatistics>(device);
    }
    const auto load_compute{[&](std::ifstream& file, FileEnvironment env) {
        ComputePipelineCacheKey key;
        file.read(reinterpret_cast<char*>(&key), sizeof(key));
        if (!compute_keys.insert(key).second) {
            later_compute[key].insert_or_assign(RecordLayout(env), std::move(env));
            return;
        }

        workers.QueueWork([this, key, env_ = std::move(env), &state, &callback,
                           compiles_left, compile_done, stop_loading]() mutable {
            // A pipeline from an earlier load keeps its place (nothing else writes the cache now).
            std::unique_lock lock{state.mutex};
            // Skipped after stop_loading, still counted.
            const auto prior = compute_cache.find(key);
            const bool known = stop_loading.stop_requested() ||
                               (prior != compute_cache.end() && prior->second.Contains(RecordLayout(env_)));
            lock.unlock();
            std::unique_ptr<ComputePipeline> pipeline;
            if (!known) {
                ShaderPools pools;
                const auto build_log{RequestComputeBuild(key, "boot")};
                if (build_log) {
                    build_log->src = "disk";
                    build_log->thread = "worker";
                    build_log->stored = true;
                }
                // The driver compile is queued at background priority.
                pipeline = CreateComputePipeline(pools, key, env_, disk_statistics.get(), true,
                                                 build_log);
                FinishBuildRequest(build_log, pipeline != nullptr, false);
                if (pipeline) {
                    compiles_left->fetch_add(1, std::memory_order_relaxed);
                    pipeline->OnBuilt(compile_done);
                }
            }
            lock.lock();
            if (pipeline) {
                pipeline->from_record = true;
                compute_cache[key].Install(std::move(pipeline));
                PublishPipelineCensus(graphics_cache.size(), compute_cache.size());
            }
            ++state.built;
            if (state.has_loaded) {
                callback(VideoCore::LoadCallbackStage::Build, state.built,
                         state.total + state.later);
            }
            state.translated.notify_all();
        }, Common::QueuePriority::Demand);
        ++state.total;
    }};
    const auto load_graphics{[&](std::ifstream& file, std::vector<FileEnvironment> envs) {
        GraphicsPipelineCacheKey key;
        file.read(reinterpret_cast<char*>(&key), sizeof(key));
        // Records from before mesh keys dropped their attribute types (MaskMeshAttributes).
        if (key.state.dynamic_vertex_input != 0 &&
            std::ranges::any_of(envs, [](const FileEnvironment& env) {
                return env.ShaderStage() == Shader::Stage::Task ||
                       env.ShaderStage() == Shader::Stage::Mesh;
            })) {
            key.state.attribute_types = 0;
        }
        if (graphics_keys.contains(key)) {
            later_graphics.insert_or_assign(key, std::move(envs));
            return;
        }

        if ((key.state.extended_dynamic_state != 0) !=
                dynamic_features.has_extended_dynamic_state ||
            (key.state.extended_dynamic_state_2 != 0) !=
                dynamic_features.has_extended_dynamic_state_2 ||
            (key.state.extended_dynamic_state_2_logic_op != 0) !=
                dynamic_features.has_extended_dynamic_state_2_logic_op ||
            (key.state.extended_dynamic_state_3_blend != 0) !=
                dynamic_features.has_extended_dynamic_state_3_blend ||
            (key.state.extended_dynamic_state_3_enables != 0) !=
                dynamic_features.has_extended_dynamic_state_3_enables ||
            (key.state.color_write_enable_dynamic != 0) !=
                dynamic_features.has_color_write_enable ||
            (key.state.dynamic_vertex_input != 0) !=
                dynamic_features.has_dynamic_vertex_input) {
            return;
        }

        const bool key_requests_provoking_last = key.state.provoking_vertex_last != 0;
        if (key_requests_provoking_last && !dynamic_features.has_provoking_vertex_last_mode) {
            return;
        }

        const bool key_uses_transform_feedback = key.state.xfb_enabled != 0;
        if (key_uses_transform_feedback && key_requests_provoking_last &&
            !dynamic_features.has_provoking_vertex_tf_preserve) {
            return;
        }

        graphics_keys.insert(key);
        if (std::ranges::any_of(envs, [](const FileEnvironment& env) {
                return env.ShaderStage() == Shader::Stage::Mesh;
            })) {
            ++mesh_states[MeshClassState(key.state, dynamic_features)];
        }
        workers.QueueWork([this, key, envs_ = std::move(envs), &state, &callback,
                           &dropped_graphics, compiles_left, compile_done,
                           stop_loading]() mutable {
            std::unique_lock lock{state.mutex};
            // Skipped after stop_loading, still counted.
            const bool known = stop_loading.stop_requested() || graphics_cache.contains(key);
            lock.unlock();
            std::unique_ptr<GraphicsPipeline> pipeline;
            if (!known) {
                ShaderPools pools;
                // A record holds up to Maxwell's 6 programs (VertexA and the 5 stages), as many
                // as LoadPipelines accepts.
                boost::container::static_vector<Shader::Environment*, Maxwell::MaxShaderProgram>
                    env_ptrs;
                for (auto& env : envs_) {
                    env_ptrs.push_back(&env);
                }
                const auto build_log{RequestGraphicsBuild(key, "boot", false)};
                if (build_log) {
                    build_log->src = "disk";
                    build_log->thread = "worker";
                    build_log->stored = true;
                }
                // The driver compile is queued at background priority.
                bool dropped{};
                if (host_info.support_handle_table_arrays) {
                    t_dropped_unmapped_pointer_word = &dropped;
                }
                pipeline = CreateGraphicsPipeline(pools, key, MakeSpan(env_ptrs),
                                                  disk_statistics.get(), true, true, build_log);
                t_dropped_unmapped_pointer_word = nullptr;
                FinishBuildRequest(build_log, pipeline != nullptr, false);
                if (dropped) {
                    LOG_INFO(Render_Vulkan,
                             "Pipeline record {:016x} binds a pointer as a texture handle; "
                             "capturing it again",
                             key.Hash());
                }
                if (dropped || !pipeline) {
                    std::scoped_lock dropped_lock{state.mutex};
                    dropped_graphics.push_back(key);
                }
                if (pipeline) {
                    compiles_left->fetch_add(1, std::memory_order_relaxed);
                    pipeline->OnBuilt(compile_done);
                }
            }

            lock.lock();
            if (pipeline) {
                graphics_cache.emplace(key, std::move(pipeline));
                PublishPipelineCensus(graphics_cache.size(), compute_cache.size());
            }
            ++state.built;
            if (state.has_loaded) {
                callback(VideoCore::LoadCallbackStage::Build, state.built,
                         state.total + state.later);
            }
            state.translated.notify_all();
        }, Common::QueuePriority::Demand);
        ++state.total;
    }};
#ifdef __APPLE__
    SeedPipelineFile(title_id, pipeline_cache_filename, OldestCacheVersion(), CacheVersion());
#endif
    bool unusable_file_left{};
    VideoCommon::LoadPipelines(stop_loading, pipeline_cache_filename, OldestCacheVersion(),
                               CacheVersion(), load_compute, load_graphics, &unusable_file_left);
    if (unusable_file_left) {
        // Nothing is recorded in this session: records would be appended under its header.
        pipeline_cache_filename.clear();
    }

    LOG_INFO(Render_Vulkan, "Total Pipeline Count: {}", state.total);

    std::unique_lock lock{state.mutex};
    state.later = later_graphics.size();
    for (const auto& [key, layouts] : later_compute) {
        state.later += layouts.size();
    }
    const size_t progress_total{state.total + state.later};
    callback(VideoCore::LoadCallbackStage::Build, 0, progress_total);
    state.has_loaded = true;
    // Also after stop_loading: the queued translations use `state` and `callback` (they skip
    // their work then).
    state.translated.wait(lock, [&state] { return state.built == state.total; });
    lock.unlock();
    // The later records count in the progress: one step for each that is built here, the
    // rest (their first record loaded) at the end.
    size_t later_built{};
    const auto later_progress{[&] {
        callback(VideoCore::LoadCallbackStage::Build, state.total + ++later_built, progress_total);
    }};
    for (auto& [key, layouts] : later_compute) {
        for (auto& [layout, env] : layouts) {
            const auto prior = compute_cache.find(key);
            if (stop_loading.stop_requested() ||
                (prior != compute_cache.end() && prior->second.Contains(layout))) {
                continue;
            }
            ShaderPools pools;
            auto pipeline{CreateComputePipeline(pools, key, env, disk_statistics.get(), true,
                                                nullptr)};
            later_progress();
            if (!pipeline) {
                continue;
            }
            compiles_left->fetch_add(1, std::memory_order_relaxed);
            pipeline->OnBuilt(compile_done);
            pipeline->from_record = true;
            compute_cache[key].Install(std::move(pipeline));
            PublishPipelineCensus(graphics_cache.size(), compute_cache.size());
        }
    }
    for (const GraphicsPipelineCacheKey& key : dropped_graphics) {
        // A record appended after the first one gave no pipeline (its recapture): load that one.
        const auto later{later_graphics.find(key)};
        if (later == later_graphics.end() || stop_loading.stop_requested()) {
            continue;
        }
        ShaderPools pools;
        boost::container::static_vector<Shader::Environment*, Maxwell::MaxShaderProgram> env_ptrs;
        for (auto& env : later->second) {
            env_ptrs.push_back(&env);
        }
        bool dropped{};
        if (host_info.support_handle_table_arrays) {
            t_dropped_unmapped_pointer_word = &dropped;
        }
        auto pipeline{CreateGraphicsPipeline(pools, key, MakeSpan(env_ptrs),
                                             disk_statistics.get(), true, true, nullptr)};
        t_dropped_unmapped_pointer_word = nullptr;
        later_progress();
        if (!pipeline) {
            continue;
        }
        compiles_left->fetch_add(1, std::memory_order_relaxed);
        pipeline->OnBuilt(compile_done);
        lock.lock();
        graphics_cache.emplace(key, std::move(pipeline));
        PublishPipelineCensus(graphics_cache.size(), compute_cache.size());
        lock.unlock();
    }
    // Always: the first report (0 of the total) may have come after every build was done.
    callback(VideoCore::LoadCallbackStage::Build, progress_total, progress_total);
    compile_done();
    LOG_INFO(Render_Vulkan,
             "Disk pipelines translated in {} ms; their driver compiles continue in the background",
             std::chrono::duration_cast<std::chrono::milliseconds>(
                 std::chrono::steady_clock::now() - load_begin)
                 .count());
    RunPrecache(title_id, stop_loading, callback, mesh_states, *compiles_left);
}

namespace {
// The task/mesh part of the precache builds every variation of the game files once per fixed
// pipeline state, so the states are few: those that at least one in MinMeshStateShare of the
// title's task/mesh records were drawn with, MaxMeshStates at most.
constexpr u64 MinMeshStateShare = 50;
constexpr size_t MaxMeshStates = 4;
// A variation with a stage of more SPIR-V than this is not handed to the driver. Of OoT's 1293
// translated variations 1287 have stages of up to 124,000 words (the largest stage of all
// recorded OoT and MKW task/mesh pipelines has 79,000) and six have a mesh stage of 350,000 to
// 492,000. On two of those six (one mesh program of 2,529 blocks and 17,431 phis, with and
// without a task program) Metal's compiler works for 2.7 minutes and aborts, at each of its
// retries and again in the driver's fallback: 20 minutes for one pipeline, in which every other
// compile in flight fails with it and the step can be neither skipped nor stopped.
constexpr u32 MaxWarmUpSpirvWords = 160'000;
// A start that builds learned states adds this much time at most: variations not reached by
// then wait for the next start. The first state of a title takes about this long on its own
// (OoT: 45 to 80 s), each further one in the same start a quarter of it.
constexpr std::chrono::seconds MeshLearnedStatesBudget{60};

/// The state of a title's first start, which has no record to learn from: one RGBA16F colour
/// target and a Z32F depth buffer, no blending, 1x, the rest as native task/mesh draws set it
/// (the same in every recorded OoT and MKW task/mesh pipeline). The task and mesh libraries the
/// driver builds do not depend on the render targets: with formats the game never uses, the
/// warm-ups still took 60 % of the waits and 80 % of the white frames out of a cold OoT scene.
/// What the shaders do see of the state is a guess here like everything else (depth range -1
/// to 1, no alpha test, no early Z, upper-left origin, last provoking vertex): a title that
/// draws otherwise gets nothing from this state and waits for its learned ones.
FixedPipelineState GenericMeshState(const DynamicFeatures& features) {
    FixedPipelineState state{};
    state.driver_id = features.driver_id;
    state.driver_version = features.driver_version;
    state.extended_dynamic_state.Assign(features.has_extended_dynamic_state ? 1 : 0);
    state.extended_dynamic_state_2.Assign(features.has_extended_dynamic_state_2 ? 1 : 0);
    state.extended_dynamic_state_2_logic_op.Assign(
        features.has_extended_dynamic_state_2_logic_op ? 1 : 0);
    state.extended_dynamic_state_3_blend.Assign(features.has_extended_dynamic_state_3_blend ? 1
                                                                                             : 0);
    state.extended_dynamic_state_3_enables.Assign(
        features.has_extended_dynamic_state_3_enables ? 1 : 0);
    state.color_write_enable_dynamic.Assign(features.has_color_write_enable ? 1 : 0);
    state.dynamic_vertex_input.Assign(features.has_dynamic_vertex_input ? 1 : 0);
    state.ndc_minus_one_to_one.Assign(1);
    state.polygon_mode.Assign(FixedPipelineState::PackPolygonMode(Maxwell::PolygonMode::Fill));
    state.patch_control_points_minus_one.Assign(31);
    state.topology.Assign(Maxwell::PrimitiveTopology::Points);
    state.alpha_test_func.Assign(
        FixedPipelineState::PackComparisonOp(Maxwell::ComparisonOp::Always_GL));
    state.depth_enabled.Assign(1);
    state.depth_format.Assign(static_cast<u32>(Tegra::DepthFormat::Z32_FLOAT));
    state.provoking_vertex_last.Assign(
        features.has_provoking_vertex && features.has_provoking_vertex_last_mode ? 1 : 0);
    state.color_formats[0] = static_cast<u8>(Tegra::RenderTargetFormat::R16G16B16A16_FLOAT);
    state.point_size = std::bit_cast<u32>(1.0f);
    // Each viewport's swizzle: +x, +y, +z, +w.
    state.viewport_swizzles.fill(0x6420);
    state.attachments[0].raw = 0xf;
    return state;
}

// The states a title was seen to draw task/mesh pipelines with, kept beside its records but
// not with them: a cache version bump drops the records, and without the list every update of
// the emulator would put a title back to its first start. Entries are FixedPipelineState
// images with their record counts; one that is not of this device's kind is dropped on reading.
// The magic's number goes up with every change of FixedPipelineState's layout or encoding (its
// size alone does not tell).
constexpr std::array<char, 8> MeshStateListMagic{'n', 'x', '2', 'm', 's', 't', '0', '1'};
constexpr u32 MaxMeshStateListEntries = 64;

bool IsStateOfDevice(const FixedPipelineState& state, const DynamicFeatures& features) {
    return (state.extended_dynamic_state != 0) == features.has_extended_dynamic_state &&
           (state.extended_dynamic_state_2 != 0) == features.has_extended_dynamic_state_2 &&
           (state.extended_dynamic_state_2_logic_op != 0) ==
               features.has_extended_dynamic_state_2_logic_op &&
           (state.extended_dynamic_state_3_blend != 0) ==
               features.has_extended_dynamic_state_3_blend &&
           (state.extended_dynamic_state_3_enables != 0) ==
               features.has_extended_dynamic_state_3_enables &&
           (state.color_write_enable_dynamic != 0) == features.has_color_write_enable &&
           (state.dynamic_vertex_input != 0) == features.has_dynamic_vertex_input &&
           state.xfb_enabled == 0;
}

/// Adds the list file's states to `states`.
void ReadMeshStateList(const std::filesystem::path& path, const DynamicFeatures& features,
                       std::unordered_map<FixedPipelineState, u32>& states) {
    std::ifstream file{path, std::ios::binary};
    std::array<char, 8> magic{};
    u32 state_size{}, count{};
    file.read(magic.data(), magic.size())
        .read(reinterpret_cast<char*>(&state_size), sizeof(state_size))
        .read(reinterpret_cast<char*>(&count), sizeof(count));
    if (!file || magic != MeshStateListMagic || state_size != sizeof(FixedPipelineState) ||
        count > MaxMeshStateListEntries) {
        return;
    }
    for (u32 index = 0; index < count; ++index) {
        FixedPipelineState state;
        u32 records{};
        file.read(reinterpret_cast<char*>(&state), sizeof(state))
            .read(reinterpret_cast<char*>(&records), sizeof(records));
        if (!file) {
            return;
        }
        if (IsStateOfDevice(state, features)) {
            u32& known{states[MeshClassState(state, features)]};
            known = (std::max)(known, records);
        }
    }
}

void WriteMeshStateList(const std::filesystem::path& path,
                        const std::unordered_map<FixedPipelineState, u32>& states) {
    std::vector<std::pair<FixedPipelineState, u32>> entries(states.begin(), states.end());
    std::ranges::sort(entries, [](const auto& a, const auto& b) {
        return a.second != b.second ? a.second > b.second : a.first.Hash() < b.first.Hash();
    });
    entries.resize((std::min<size_t>)(entries.size(), MaxMeshStateListEntries));
    auto temp{path};
    temp += ".tmp";
    {
        std::ofstream file{temp, std::ios::binary | std::ios::trunc};
        const u32 state_size{sizeof(FixedPipelineState)};
        const u32 count{static_cast<u32>(entries.size())};
        file.write(MeshStateListMagic.data(), MeshStateListMagic.size())
            .write(reinterpret_cast<const char*>(&state_size), sizeof(state_size))
            .write(reinterpret_cast<const char*>(&count), sizeof(count));
        for (const auto& [state, records] : entries) {
            file.write(reinterpret_cast<const char*>(&state), sizeof(state))
                .write(reinterpret_cast<const char*>(&records), sizeof(records));
        }
        file.close();
        if (!file) {
            std::error_code ec;
            std::filesystem::remove(temp, ec);
            return;
        }
    }
    std::error_code ec;
    std::filesystem::rename(temp, path, ec);
}

/// Identity of a state in the precache marker: the state and everything else the SPIR-V of its
/// pipelines depends on that the marker does not carry already (the settings translation reads,
/// which the translation key of a task/mesh pipeline with this state holds; the root tables).
u64 MeshStateIdentity(const FixedPipelineState& state, const Device& device) {
    GraphicsPipelineCacheKey key{};
    key.state = state;
    key.unique_hashes[1] = 1;
    key.unique_hashes[5] = 1;
    const std::array<u64, 3> words{
        state.Hash(), ShaderTranslationKeyHash{}(MakeShaderTranslationKey(key, device, true)),
        Tegra::Nx2RootTables::on ? 1ULL : 0ULL};
    return Common::CityHash64(reinterpret_cast<const char*>(words.data()), sizeof(words));
}

/// EDEN_NX2_PRECACHE_MESH=<n>: the task/mesh part builds up to n states at a start; 0 switches
/// it off. On since KosmicKrisp 0226sb: the driver keeps the AIR spans Metal's compiler service
/// died of inline, retries the compiles in flight next to a lost service, gives a compile up
/// after a deadline and no longer writes its archive after one (0223sb crashed there).
size_t MeshStatesPerStart() {
    static const size_t per_start = [] {
        const char* const value{std::getenv("EDEN_NX2_PRECACHE_MESH")};
        return value != nullptr ? std::strtoull(value, nullptr, 10) : MaxMeshStates;
    }();
    return per_start;
}

/// The states this start builds the task/mesh variations with. Of the learned ones (`learned`:
/// states with their record counts), most records first, those the marker does not hold
/// complete; `generic` is set when there is none to learn from yet and the state is
/// GenericMeshState. `whole`: the states are built to the end whatever it takes (the generic
/// one, the test hook's), not within MeshLearnedStatesBudget.
std::vector<FixedPipelineState> ChooseMeshStates(
    const std::unordered_map<FixedPipelineState, u32>& learned,
    const VideoCommon::ShaderPrecache::Marker& marker, const DynamicFeatures& features,
    const Device& device, bool& generic, bool& whole) {
    generic = false;
    whole = std::getenv("EDEN_NX2_PRECACHE_MESH_STATES") != nullptr;
    const size_t per_start{MeshStatesPerStart()};
    const auto is_complete{[&](const FixedPipelineState& state) {
        const u64 identity{MeshStateIdentity(state, device)};
        return std::ranges::any_of(marker.mesh, [identity](const auto& done) {
            return done.state == identity && done.complete;
        });
    }};
    std::vector<std::pair<FixedPipelineState, u64>> ranked;
    // EDEN_NX2_PRECACHE_MESH_STATES=<file> (test only): the states of this file
    // (FixedPipelineState images of this device's kind, in the file's order) instead of the
    // learned ones and the generic one, to measure a start that knows them.
    const char* const test_path{std::getenv("EDEN_NX2_PRECACHE_MESH_STATES")};
    if (test_path != nullptr) {
        std::ifstream file{test_path, std::ios::binary};
        FixedPipelineState state;
        while (file.read(reinterpret_cast<char*>(&state), sizeof(state))) {
            if (!IsStateOfDevice(state, features)) {
                LOG_WARNING(Render_Vulkan, "Shader precache: a state of {} is not this device's",
                            test_path);
                continue;
            }
            ranked.emplace_back(MeshClassState(state, features), MinMeshStateShare);
        }
    } else {
        for (const auto& [state, records] : learned) {
            ranked.emplace_back(state, records);
        }
        std::ranges::sort(ranked, [](const auto& a, const auto& b) {
            return a.second != b.second ? a.second > b.second : a.first.Hash() < b.first.Hash();
        });
    }
    std::vector<FixedPipelineState> states;
    if (per_start == 0) {
        return states;
    }
    if (ranked.empty()) {
        if (test_path == nullptr) {
            const FixedPipelineState state{GenericMeshState(features)};
            if (!is_complete(state)) {
                generic = whole = true;
                states.push_back(state);
            }
        }
        return states;
    }
    u64 total{};
    for (const auto& [state, records] : ranked) {
        total += records;
    }
    for (size_t rank = 0; rank < ranked.size() && rank < MaxMeshStates; ++rank) {
        const auto& [state, records] = ranked[rank];
        if (states.size() >= per_start || records * MinMeshStateShare < total) {
            break;
        }
        if (!is_complete(state)) {
            states.push_back(state);
        }
    }
    return states;
}
} // Anonymous namespace

/// The precache step's progress over its compute and task/mesh parts. The lists a part's jobs
/// fill are guarded by `mutex` too.
struct PipelineCache::PrecacheProgress {
    const VideoCore::DiskResourceLoadCallback& callback;
    size_t total{};
    /// EDEN_NX2_PRECACHE_SKIP_AFTER=<n> (test): the skip request after n programs or pipelines,
    /// as a frontend's skip button would make it.
    size_t skip_after{};
    std::mutex mutex;
    std::condition_variable done_cv;
    size_t done{};

    /// A program or pipeline is over (under `mutex`).
    void Step() {
        ++done;
        if (skip_after != 0 && done == skip_after) {
            VideoCommon::ShaderPrecache::RequestSkip();
        }
        callback(VideoCore::LoadCallbackStage::Precache, done, total);
        done_cv.notify_all();
    }
};

void PipelineCache::RunPrecache(u64 title_id, std::stop_token stop_loading,
                                const VideoCore::DiskResourceLoadCallback& callback,
                                const MeshStateCounts& recorded_mesh_states,
                                const std::atomic<size_t>& load_compiles_left) {
    namespace Precache = VideoCommon::ShaderPrecache;
    Precache::BeginStep();
    if (!Precache::Enabled() || pipeline_cache_filename.empty()) {
        return;
    }
    const Precache::GameFiles game_files{Precache::OpenGameFiles()};
    const FileSys::VirtualFile& romfs{game_files.romfs};
    if (!romfs) {
        LOG_INFO(Render_Vulkan, "Shader precache: no game files");
        return;
    }
    // The files are those of the process started at boot: another title the guest launches
    // later is not that one (no step, no marker).
    if (game_files.program_id != title_id) {
        LOG_INFO(Render_Vulkan, "Shader precache: title {:016x} is not the booted one {:016x}",
                 title_id, game_files.program_id);
        return;
    }
    const auto begin{std::chrono::steady_clock::now()};
    const auto seconds{[begin] {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
    }};
    // What the built programs depend on: the game files (with their mods), the driver whose
    // cache keeps them (MESA_KK_NONCE gives a test run an empty one), the profile settings
    // that change SPIR-V apart from the device (as the Vulkan pipeline file name carries them,
    // plus the write bound check) and the version of translation's output.
    const std::array<u64, 3> game_words{title_id, romfs->GetSize(), game_files.mods};
    const char* const nonce{std::getenv("MESA_KK_NONCE")};
    // Also the settings translation and emission read for every program (upstream 84c5720916):
    // the resolution scale, the loop safety checks, the bloom fix, the debug renderer.
    const auto& resolution{Settings::values.resolution_info};
    const std::string driver_text{fmt::format(
        "{:08x}{:08x}{}{}|{:x}{:d}{:d}{:d}{:x}{:x}{:d}|{:x}{:x}{:d}{:d}{:d}{:d}",
        device.GetDriverVersion(), static_cast<u32>(device.GetDriverID()),
        std::string_view{reinterpret_cast<const char*>(device.GetPipelineCacheUUID().data()),
                         VK_UUID_SIZE},
        nonce != nullptr ? nonce : "", profile.supported_spirv, profile.atomic_subgroup,
        profile.route_loop, profile.native_f32_add, profile.storage_base_slots,
        profile.max_subgroup_size, WriteBoundCheck::Variant(), resolution.up_scale,
        resolution.down_shift, resolution.active,
        Settings::values.disable_shader_loop_safety_checks.GetValue(),
        Settings::values.fix_bloom_effects.GetValue(),
        Settings::values.renderer_debug.GetValue())};
    Precache::Marker marker{
        .game = Common::CityHash64(reinterpret_cast<const char*>(game_words.data()),
                                   sizeof(game_words)),
        .driver = Common::CityHash64(driver_text.data(), driver_text.size()),
        .cache_version = CacheVersion(),
    };
    const auto marker_path{pipeline_cache_filename.parent_path() /
                           fmt::format("precache{}.marker", CacheSuffix())};
    // What needs no build: the title's own records, built by the load above (by pipeline key),
    // and what an interrupted step built or saw fail (by program identity: lowered code, workgroup,
    // shared and local memory size; one program can come with several of these).
    std::unordered_set<u64> cached;
    std::unordered_set<u64> tried;
    if (auto old{Precache::ReadMarker(marker_path)}; old && old->Matches(marker)) {
        marker = std::move(*old);
        tried.insert(marker.built.begin(), marker.built.end());
        tried.insert(marker.failed.begin(), marker.failed.end());
    }
    const bool compute_done{marker.complete};
    // The states learned: those of this load's records, which the title's list then keeps for
    // a start without records (after a cache version bump). The records come first: counts
    // of an older version of the game or emulator must not outrank what it draws now.
    // Without VK_EXT_mesh_shader no task/mesh pipeline is created.
    std::unordered_map<FixedPipelineState, u32> learned_mesh_states;
    std::vector<FixedPipelineState> mesh_states;
    bool generic_mesh_state{};
    bool whole_mesh_states{};
    if (MeshStatesPerStart() != 0 && device.IsExtMeshShaderSupported()) {
        const auto list_path{pipeline_cache_filename.parent_path() /
                             fmt::format("mesh_states{}.bin", CacheSuffix())};
        std::unordered_map<FixedPipelineState, u32> listed;
        ReadMeshStateList(list_path, dynamic_features, listed);
        if (recorded_mesh_states.empty()) {
            learned_mesh_states = std::move(listed);
        } else {
            learned_mesh_states = recorded_mesh_states;
            if (learned_mesh_states != listed) {
                WriteMeshStateList(list_path, learned_mesh_states);
            }
        }
        mesh_states = ChooseMeshStates(learned_mesh_states, marker, dynamic_features, device,
                                       generic_mesh_state, whole_mesh_states);
    }
    if (compute_done && mesh_states.empty()) {
        LOG_INFO(Render_Vulkan, "Shader precache: done before for these game files");
        return;
    }
    for (const auto& [key, entry] : compute_cache) {
        if (entry.pipeline && !entry.pipeline->BuildFailed()) {
            cached.insert(key.Hash()); // Only a shared translation serves an unknown split.
        }
    }

    Precache::Result result{.ran = true};
    const auto files{Precache::ListShaderFiles(game_files)};
    u32 read_errors{};
    const Precache::GamePrograms programs{
        Precache::ExtractPrograms(files, stop_loading, read_errors)};
    // A skip or stop during the reading leaves the program lists short: never complete then.
    const bool list_cut{stop_loading.stop_requested() || Precache::SkipRequested()};
    const size_t compute_count{compute_done ? 0 : programs.compute.size()};
    result.files = static_cast<u32>(files.size());
    result.programs =
        static_cast<u32>(compute_count + mesh_states.size() * programs.mesh.size());
    LOG_INFO(Render_Vulkan,
             "Shader precache: {} compute programs and {} task/mesh variations of {} programs "
             "in {} shader files ({} unread parts), {:.1f} s",
             programs.compute.size(), programs.mesh.size(), programs.graphics.size(),
             files.size(), read_errors, seconds());

    const char* const skip_text{std::getenv("EDEN_NX2_PRECACHE_SKIP_AFTER")};
    PrecacheProgress progress{
        .callback = callback,
        .total = result.programs,
        .skip_after = skip_text != nullptr ? std::strtoull(skip_text, nullptr, 10) : 0,
    };
    if (result.programs != 0) {
        callback(VideoCore::LoadCallbackStage::Precache, 0, progress.total);
    }
    struct {
        size_t finished{};
        std::vector<u64> built;
        std::vector<u64> failed;
        Precache::Result counts;
    } state;
    for (size_t index = 0; index < compute_count; ++index) {
        const Precache::ComputeProgram& program{programs.compute[index]};
        workers.QueueWork(
            [this, &program, &cached, &tried, &state, &progress, stop_loading] {
                enum class Outcome { Left, Known, Built, MissingLayout, Failed } outcome{Outcome::Left};
                u64 hash{};
                if (!stop_loading.stop_requested() && !Precache::SkipRequested()) {
                    // A program the game never ran, with guessed answers: whatever throws
                    // (translation, the driver) only fails this program.
                    try {
                        const auto lowered{VideoCommon::LowerNativeComputeFile(program.code)};
                        if (!lowered) {
                            outcome = Outcome::Failed;
                        } else {
                            const ComputePipelineCacheKey key{
                                .unique_hash = VideoCommon::NativeProgramHash(*lowered),
                                .shared_memory_size = program.shared_memory_size,
                                .workgroup_size = program.workgroup_size,
                            };
                            const std::array<u64, 3> words{key.Hash(), program.local_memory_size,
                                                           UnknownLocalLayout};
                            hash = Common::CityHash64(reinterpret_cast<const char*>(words.data()),
                                                      sizeof(words));
                            if (cached.contains(words[0]) || tried.contains(hash)) {
                                outcome = Outcome::Known;
                            } else {
                                Precache::GuessEnvironment env{lowered, program};
                                ShaderPools pools;
                                // Without a worker the driver compile runs here, before the
                                // pipeline is destroyed again; as a warm-up, KosmicKrisp keeps
                                // it out of its pipeline archive.
                                compute_pipeline_warm_up = true;
                                SCOPE_EXIT {
                                    compute_pipeline_warm_up = false;
                                };
                                bool missing_layout{};
                                const auto pipeline{CreateComputePipeline(pools, key, env, nullptr,
                                                                          false, nullptr, &missing_layout)};
                                outcome = missing_layout ? Outcome::MissingLayout
                                          : pipeline && pipeline->IsBuiltAndBound()
                                              ? Outcome::Built
                                              : Outcome::Failed;
                            }
                        }
                    } catch (...) {
                        outcome = Outcome::Failed;
                    }
                    // Dropped by the stop (StopBuilds), not failed: tried again.
                    if (outcome == Outcome::Failed && stop_loading.stop_requested()) {
                        outcome = Outcome::Left;
                    }
                }
                std::scoped_lock lock{progress.mutex};
                switch (outcome) {
                case Outcome::Left:
                    ++state.counts.left;
                    break;
                case Outcome::Known:
                    ++state.counts.known;
                    break;
                case Outcome::Built:
                    ++state.counts.built;
                    state.built.push_back(hash);
                    break;
                case Outcome::MissingLayout:
                    ++state.counts.missing_layout;
                    break;
                case Outcome::Failed:
                    ++state.counts.failed;
                    if (hash != 0) {
                        state.failed.push_back(hash);
                    }
                    break;
                }
                ++state.finished;
                progress.Step();
            },
            Common::QueuePriority::Demand);
    }
    {
        std::unique_lock lock{progress.mutex};
        progress.done_cv.wait(lock, [&] { return state.finished == compute_count; });
    }
    result.missing_layout = state.counts.missing_layout;
    result.known = state.counts.known;
    result.built = state.counts.built;
    result.failed = state.counts.failed;
    result.left = state.counts.left;
    if (!compute_done) {
        marker.complete = result.left == 0 && !list_cut;
        marker.built.insert(marker.built.end(), state.built.begin(), state.built.end());
        marker.failed.insert(marker.failed.end(), state.failed.begin(), state.failed.end());
        LOG_INFO(Render_Vulkan,
                 "Shader precache: {} compute programs, {} built, {} known, {} failed, {} left, "
                 "{} need a live local layout, {:.1f} s",
                 compute_count, result.built, result.known, result.failed, result.left,
                 result.missing_layout, seconds());
    }
    // The load's driver compiles first: a guessed pipeline can take Metal's compiler service
    // down (PrecacheMeshState), and every compile in flight fails with it. A record's pipeline
    // that failed so would stay without its draws for the session.
    while (!mesh_states.empty() && load_compiles_left.load(std::memory_order_relaxed) != 0 &&
           !stop_loading.stop_requested() && !Precache::SkipRequested()) {
        std::this_thread::sleep_for(std::chrono::milliseconds{20});
    }
    // The task/mesh pipelines the load built from the records (MeshPipelineIdentity): not built
    // again. A record that gave no pipeline is not among them.
    std::unordered_set<u64> built_records;
    if (!mesh_states.empty()) {
        for (const auto& [key, pipeline] : graphics_cache) {
            if (pipeline && pipeline->IsMeshPipeline() && pipeline->IsBuilt() &&
                !pipeline->BuildFailed()) {
                built_records.insert(MeshPipelineIdentity(
                    key.unique_hashes, MeshClassState(key.state, dynamic_features)));
            }
        }
    }
    // Learned states are built until their time is up (the generic one of a first start as a
    // whole: nothing built yet could stand in for it).
    const std::optional<std::chrono::steady_clock::time_point> mesh_deadline{
        whole_mesh_states ? std::nullopt
                          : std::optional{std::chrono::steady_clock::now() +
                                          MeshLearnedStatesBudget}};
    bool mesh_complete{true};
    for (const FixedPipelineState& mesh_state : mesh_states) {
        const u64 identity{MeshStateIdentity(mesh_state, device)};
        std::unordered_set<u64> failed_elsewhere;
        for (const Precache::Marker::MeshState& other : marker.mesh) {
            if (other.state != identity) {
                failed_elsewhere.insert(other.failed.begin(), other.failed.end());
            }
        }
        auto tried_state{std::ranges::find(marker.mesh, identity, &Precache::Marker::MeshState::state)};
        if (tried_state == marker.mesh.end()) {
            marker.mesh.push_back({.state = identity});
            tried_state = marker.mesh.end() - 1;
        }
        const u32 left_before{result.left};
        const auto learned{learned_mesh_states.find(mesh_state)};
        LOG_INFO(Render_Vulkan,
                 "Shader precache: task/mesh state {:016x} ({}, {} records): raw {:08x} {:08x}, "
                 "colour formats {:02x}, blend {:08x}, dynamic {:08x} {:08x}",
                 mesh_state.Hash(), generic_mesh_state ? "generic" : "learned",
                 learned != learned_mesh_states.end() ? learned->second : 0, mesh_state.raw1,
                 mesh_state.raw2, fmt::join(mesh_state.color_formats, " "),
                 mesh_state.attachments[0].raw, mesh_state.dynamic_state.raw1,
                 mesh_state.dynamic_state.raw2);
        PrecacheMeshState(programs, mesh_state, built_records, failed_elsewhere, *tried_state,
                          progress, stop_loading, mesh_deadline, result);
        tried_state->complete = result.left == left_before && !list_cut;
        mesh_complete &= tried_state->complete;
    }
    result.complete = marker.complete && mesh_complete;
    result.seconds = seconds();
    if (!Precache::WriteMarker(marker_path, marker)) {
        LOG_WARNING(Render_Vulkan, "Shader precache: the marker could not be written");
    }
    LOG_INFO(Render_Vulkan,
             "Shader precache: {} programs, {} built, {} known, {} failed, {} need a live local "
             "layout, {} left ({}), {:.1f} s",
             result.programs, result.built, result.known, result.failed, result.missing_layout,
             result.left,
             result.complete ? "complete" : Precache::SkipRequested() ? "skipped" : "stopped",
             result.seconds);
}

void PipelineCache::PrecacheMeshState(const VideoCommon::ShaderPrecache::GamePrograms& programs,
                                      const FixedPipelineState& mesh_state,
                                      const std::unordered_set<u64>& built_records,
                                      const std::unordered_set<u64>& failed_elsewhere,
                                      VideoCommon::ShaderPrecache::Marker::MeshState& tried,
                                      PrecacheProgress& progress, std::stop_token stop_loading,
                                      std::optional<std::chrono::steady_clock::time_point> deadline,
                                      VideoCommon::ShaderPrecache::Result& result) {
    namespace Precache = VideoCommon::ShaderPrecache;
    using Clock = std::chrono::steady_clock;
    const auto begin{Clock::now()};
    // A program is in many variations: lowered by the first that needs it.
    struct LoweredProgram {
        std::once_flag once;
        std::shared_ptr<const VideoCommon::LoweredNativeCode> code; ///< Null: not lowered
        u64 hash{};
    };
    std::vector<LoweredProgram> lowered(programs.graphics.size());
    const auto lower{[&](u32 index) -> const LoweredProgram& {
        LoweredProgram& program{lowered[index]};
        std::call_once(program.once, [&] {
            try {
                // The instructions end where the constant block begins.
                const Precache::GraphicsProgram& source{programs.graphics[index]};
                const std::span<const u8> code{source.code};
                program.code = VideoCommon::LowerNativeGraphicsFile(
                    source.constants_begin != 0 && source.constants_begin < code.size()
                        ? code.first(source.constants_begin)
                        : code);
                if (program.code) {
                    program.hash = VideoCommon::NativeProgramHash(*program.code);
                }
            } catch (...) {
                program.code = nullptr;
            }
        });
        return program;
    }};
    std::unordered_set<u64> built_before{tried.built.begin(), tried.built.end()};
    std::unordered_set<u64> failed_before{tried.failed.begin(), tried.failed.end()};
    // FailedDriver: the driver did not build it. A compile that takes Metal's compiler service
    // down (MaxWarmUpSpirvWords keeps the known kind away) fails the compiles in flight with
    // it. Which ones were only in flight cannot be told in this process: a second try fails at
    // once, alone too (tried). All count as failed.
    enum class Outcome { Left, Known, Built, FailedBefore, FailedProgram, TooLarge, FailedDriver };
    struct {
        size_t finished{};
        std::vector<u64> built;
        std::vector<u64> failed;
        std::array<u32, 7> counts{};
        Clock::duration translation{};
        Clock::duration driver{};
    } state;
    // Runs on a pipeline worker. Programs the game may never draw with this state, with guessed
    // answers: whatever throws (translation, the driver) only fails this pipeline.
    const auto build{[&](const Precache::MeshVariation& variation, Clock::duration& translation,
                         Clock::duration& driver) -> Outcome {
        if (stop_loading.stop_requested() || Precache::SkipRequested() ||
            (deadline && Clock::now() >= *deadline)) {
            return Outcome::Left;
        }
        if (built_before.contains(variation.identity)) {
            return Outcome::Known;
        }
        if (failed_before.contains(variation.identity)) {
            return Outcome::FailedBefore;
        }
        try {
            const bool has_task{variation.task != Precache::MeshVariation::None};
            const LoweredProgram* const task{has_task ? &lower(variation.task) : nullptr};
            const LoweredProgram& mesh{lower(variation.mesh)};
            const LoweredProgram& fragment{lower(variation.fragment)};
            if ((has_task && !task->code) || !mesh.code || !fragment.code) {
                return Outcome::FailedProgram;
            }
            const Precache::GraphicsProgram* const task_program{
                has_task ? &programs.graphics[variation.task] : nullptr};
            const std::array<u32, 3> registers{
                Precache::MeshRegisters(task_program, programs.graphics[variation.mesh])};
            // As the shader cache keys a task/mesh pipeline: the task program in the vertex slot
            // and its mesh program in the tessellation slot, a mesh program without one in the
            // vertex slot, each combined with the mesh state.
            const u64 state_hash{
                VideoCommon::HashMeshState({registers[0], registers[1], registers[2]})};
            GraphicsPipelineCacheKey key{};
            key.state = mesh_state;
            key.unique_hashes[1] = (has_task ? task->hash : mesh.hash) ^ state_hash;
            key.unique_hashes[3] = has_task ? mesh.hash ^ state_hash : 0;
            key.unique_hashes[5] = fragment.hash;
            if (built_records.contains(MeshPipelineIdentity(key.unique_hashes, mesh_state))) {
                return Outcome::Known;
            }
            boost::container::static_vector<Precache::GuessEnvironment, 3> envs;
            if (has_task) {
                envs.emplace_back(task->code, *task_program, Shader::Stage::Task, registers);
            }
            envs.emplace_back(mesh.code, programs.graphics[variation.mesh], Shader::Stage::Mesh,
                              registers);
            envs.emplace_back(fragment.code, programs.graphics[variation.fragment],
                              Shader::Stage::Fragment, registers);
            boost::container::static_vector<Shader::Environment*, 3> env_ptrs;
            for (auto& env : envs) {
                env_ptrs.push_back(&env);
            }
            ShaderPools pools;
            const auto translate_begin{Clock::now()};
            const std::shared_ptr<const ReusableShaders> shaders{
                BuildGraphicsShaders(pools, MakeShaderTranslationKey(key, device, true),
                                     MakeSpan(env_ptrs), key.Hash())};
            const auto driver_begin{Clock::now()};
            translation = driver_begin - translate_begin;
            if (!shaders) {
                return Outcome::FailedProgram;
            }
            if (std::ranges::max(shaders->spirv_words) > MaxWarmUpSpirvWords) {
                return Outcome::TooLarge;
            }
            // Without a worker the driver compile runs here, before the pipeline is destroyed
            // again; as a warm-up, KosmicKrisp keeps it out of its pipeline archive.
            graphics_pipeline_warm_up = true;
            SCOPE_EXIT {
                graphics_pipeline_warm_up = false;
            };
            const GraphicsPipeline pipeline{session_stop,
                                            scheduler,
                                            buffer_cache,
                                            texture_cache,
                                            vulkan_pipeline_cache,
                                            nullptr,
                                            device,
                                            descriptor_pool,
                                            guest_descriptor_queue,
                                            descriptor_buffer_ring,
                                            nullptr,
                                            nullptr,
                                            render_pass_cache,
                                            key,
                                            shaders->modules,
                                            shaders->infos};
            driver = Clock::now() - driver_begin;
            if (pipeline.IsBuilt() && !pipeline.BuildFailed()) {
                return Outcome::Built;
            }
            if (stop_loading.stop_requested()) {
                // Dropped by the stop (StopBuilds), not failed: tried again.
                return Outcome::Left;
            }
            LOG_WARNING(Render_Vulkan,
                        "Shader precache: the driver does not build task/mesh pipeline "
                        "vb:{:016x},te:{:016x},fs:{:016x} with state {:016x}",
                        key.unique_hashes[1], key.unique_hashes[3], key.unique_hashes[5],
                        mesh_state.Hash());
            return Outcome::FailedDriver;
        } catch (...) {
            return Outcome::FailedProgram;
        }
    }};
    for (const Precache::MeshVariation& variation : programs.mesh) {
        // Failed with another state: its programs do with every state (and one that takes the
        // compiler service down would do so again).
        if (failed_elsewhere.contains(variation.identity) &&
            failed_before.insert(variation.identity).second) {
            tried.failed.push_back(variation.identity);
        }
    }
    for (const Precache::MeshVariation& variation : programs.mesh) {
        workers.QueueWork(
            [&variation, &build, &state, &progress] {
                Clock::duration translation{};
                Clock::duration driver{};
                const Outcome outcome{build(variation, translation, driver)};
                std::scoped_lock lock{progress.mutex};
                state.translation += translation;
                state.driver += driver;
                ++state.counts[static_cast<size_t>(outcome)];
                if (outcome == Outcome::Built) {
                    state.built.push_back(variation.identity);
                } else if (outcome == Outcome::FailedProgram || outcome == Outcome::TooLarge ||
                           outcome == Outcome::FailedDriver) {
                    state.failed.push_back(variation.identity);
                }
                ++state.finished;
                progress.Step();
            },
            Common::QueuePriority::Demand);
    }
    {
        std::unique_lock lock{progress.mutex};
        progress.done_cv.wait(lock, [&] { return state.finished == programs.mesh.size(); });
    }
    const auto count{[&](Outcome outcome) { return state.counts[static_cast<size_t>(outcome)]; }};
    const u32 failed{count(Outcome::FailedBefore) + count(Outcome::FailedProgram) +
                     count(Outcome::TooLarge) + count(Outcome::FailedDriver)};
    result.known += count(Outcome::Known);
    result.built += count(Outcome::Built);
    result.failed += failed;
    result.left += count(Outcome::Left);
    tried.built.insert(tried.built.end(), state.built.begin(), state.built.end());
    tried.failed.insert(tried.failed.end(), state.failed.begin(), state.failed.end());
    const auto as_seconds{[](Clock::duration duration) {
        return std::chrono::duration<double>(duration).count();
    }};
    LOG_INFO(Render_Vulkan,
             "Shader precache: task/mesh state {:016x}: {} variations, {} built, {} known, {} "
             "failed ({} before, {} not translated, {} too large, {} in the driver), {} left, "
             "{:.1f} s (summed over the workers: translation {:.1f} s, driver {:.1f} s)",
             mesh_state.Hash(), programs.mesh.size(), count(Outcome::Built),
             count(Outcome::Known), failed,
             count(Outcome::FailedBefore), count(Outcome::FailedProgram),
             count(Outcome::TooLarge), count(Outcome::FailedDriver), count(Outcome::Left),
             as_seconds(Clock::now() - begin), as_seconds(state.translation),
             as_seconds(state.driver));
}

void PipelineCache::QueueVulkanPipelineCacheFlush() {
    if (++pipelines_since_flush < VULKAN_CACHE_FLUSH_PIPELINES) {
        return;
    }
    if (RequestDriverCacheSnapshot(false)) {
        pipelines_since_flush = 0;
    }
}

bool PipelineCache::RequestDriverCacheSnapshot(bool final) {
    if (!use_vulkan_pipeline_cache || vulkan_pipeline_cache_filename.empty()) {
        return false;
    }
    // A second per MiB written, at least the minimum, since the last snapshot (or load).
    const auto too_soon = [this] {
        const u64 interval_ns =
            std::max<u64>(VULKAN_CACHE_FLUSH_MIN_SECONDS,
                          last_cache_size.load(std::memory_order_relaxed) / (1024 * 1024)) *
            1'000'000'000ULL;
        return VideoCommon::PipelineLog::NowNs() -
                   last_snapshot_ns.load(std::memory_order_relaxed) <
               interval_ns;
    };
    if (final) {
        // Taken by the snapshot that starts next (one running now may miss this request).
        snapshot_dirty.store(true, std::memory_order_seq_cst);
    } else if (too_soon()) {
        return false;
    }
    if (flush_in_flight.exchange(true, std::memory_order_seq_cst)) {
        return false;
    }
    // The handoff below is sequentially consistent: a final request either sees the flag clear
    // and starts its own snapshot, or this loop sees its dirty flag and runs once more.
    serialization_thread.QueueWork([this, too_soon] {
        do {
            if (shutting_down.load(std::memory_order_acquire)) {
                // The destructor's own snapshot covers this one.
                flush_in_flight.exchange(false, std::memory_order_seq_cst);
                return;
            }
            // This snapshot covers every request made until now. A periodic request checks the
            // interval again here: another snapshot may have run since it was admitted.
            const bool forced = snapshot_dirty.exchange(false, std::memory_order_seq_cst);
            if (forced || !too_soon()) {
                last_snapshot_ns.store(VideoCommon::PipelineLog::NowNs(),
                                       std::memory_order_relaxed);
                SerializeVulkanPipelineCache(vulkan_pipeline_cache_filename,
                                             vulkan_pipeline_cache, CacheVersion());
                // The file's size: asking the driver would take its cache lock once more.
                std::error_code ec;
                const auto size = std::filesystem::file_size(vulkan_pipeline_cache_filename, ec);
                if (!ec) {
                    last_cache_size.store(static_cast<size_t>(size), std::memory_order_relaxed);
                }
            }
            flush_in_flight.exchange(false, std::memory_order_seq_cst);
            // A final request that came while this one ran, unless another snapshot took over.
        } while (snapshot_dirty.load(std::memory_order_seq_cst) &&
                 !flush_in_flight.exchange(true, std::memory_order_seq_cst));
    });
    return true;
}

GraphicsPipeline* PipelineCache::CurrentGraphicsPipelineSlowPath(LateDraw* late) {
    if (current_pipeline) {
        VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::PipeTransitionMiss);
    }
    auto it{graphics_cache.find(graphics_key)};
    if (it == graphics_cache.end()) {
        // A failure that repeats is permanent until programs are removed: then try again.
        constexpr u32 MaxGraphicsBuildFailures = 3;
        if (graphics_build_failures_removals != stage_removals_seen) {
            graphics_build_failures_removals = stage_removals_seen;
            graphics_build_failures.clear();
        }
        if (const auto failed = graphics_build_failures.find(graphics_key);
            failed != graphics_build_failures.end() && failed->second >= MaxGraphicsBuildFailures) {
            NoteGraphicsPipelineRejected(graphics_key.Hash(), "");
            current_pipeline = nullptr;
            return nullptr;
        }
        auto translating = late_translations.find(graphics_key);
        const bool found = translating != late_translations.end();
        if (late != nullptr &&
            (found ? !translating->second->done.load(std::memory_order_acquire) &&
                         MayDropUntranslated(*late)
                   : MayDropUntranslated(*late) && QueueLateTranslation())) {
            late->dropped = true;
            late_counts.dropped.fetch_add(1, std::memory_order_relaxed);
            const auto& log = late_translations.find(graphics_key)->second->build_log;
            if (log) {
                log->skippable.store(1, std::memory_order_relaxed);
                VideoCommon::PipelineLog::NoteUnbuiltDraw(
                    *log, true, Core::g_nx2_present_count.load(std::memory_order_relaxed));
            }
            return nullptr;
        }
        // The GPU thread blocks here until the pipeline is translated (gpu_wait_us).
        const u64 begin_ns = found ? VideoCommon::PipelineLog::NowNs() : 0;
        const auto build_log{found ? translating->second->build_log
                                   : RequestGraphicsBuild(graphics_key, "run", true)};
        if (build_log) {
            build_log->stored = !pipeline_cache_filename.empty();
        }
        std::unique_ptr<GraphicsPipeline> built;
        try {
            if (found) {
                built = AdoptLateTranslation(*translating->second);
                late_translations.erase(translating);
            }
            if (!built) {
                built = BuildNewGraphicsPipeline(build_log);
            }
        } catch (const Shader::Exception& error) {
            // The environments could not be built from the stages (a program changed under
            // them): drop this draw, look the stages up again and build at the next draw.
            ++graphics_build_failures[graphics_key];
            NoteGraphicsPipelineRejected(graphics_key.Hash(), error.what());
            if (graphics_build_failures_logged.insert(graphics_key).second) {
                LOG_WARNING(Render_Vulkan,
                            "Graphics pipeline {:016x} not built, retried at the next draw (its "
                            "draws are dropped after {} failures in a row): {}",
                            graphics_key.Hash(), MaxGraphicsBuildFailures, error.what());
            }
            FinishBuildRequest(build_log, false, true);
            // Not shaders_removed: that one clears the failure counts.
            maxwell3d->dirty.flags[VideoCommon::Dirty::Shaders] = true;
            current_pipeline = nullptr;
            return nullptr;
        }
        it = graphics_cache.emplace(graphics_key, std::move(built)).first;
        PublishPipelineCensus(graphics_cache.size(), compute_cache.size());
        if (build_log && found) {
            // Not the time its draws were dropped: QueueLateTranslation noted its own.
            const u64 wait_ns = VideoCommon::PipelineLog::NowNs() - begin_ns;
            build_log->gpu_wait_ns += wait_ns;
            VideoCommon::PipelineLog::AddFrameWait(*build_log, wait_ns, false);
        }
        FinishBuildRequest(build_log, it->second != nullptr, !found);
    }
    auto& pipeline{it->second};
    if (!pipeline) {
        return nullptr;
    }
    if (current_pipeline) {
        current_pipeline->AddTransition(pipeline.get());
    }
    current_pipeline = pipeline.get();
    return BuiltPipeline(current_pipeline);
}

GraphicsPipeline* PipelineCache::BuiltPipeline(GraphicsPipeline* pipeline) const noexcept {
    if (pipeline->IsBuilt()) {
        return pipeline;
    }
    // Before any return: a dropped draw also needs the pipeline soon (a native pipeline under
    // BuildAdmission has nothing to promote here: GraphicsPipeline::LeaveMetBuildBackground).
    pipeline->PromoteBuild();
    if (maxwell3d->GetNativeMacroEngine().native_turing) {
        // The unbuilt-pipeline draw skip decides in RasterizerVulkan::PrepareDraw
        // (CanSkipUnbuiltNativeDraw).
        return pipeline;
    }
    if (!use_asynchronous_shaders) {
        return pipeline;
    }
    return CanSkipDraw() ? nullptr : pipeline;
}

bool PipelineCache::CanSkipDraw() const noexcept {
    // If something is using depth, we can assume that games are not rendering anything which
    // will be used one time.
    if (maxwell3d->regs.zeta_enable) {
        return true;
    }
    // If games are using a small index count, we can assume these are full screen quads.
    // Usually these shaders are only used once for building textures so we can assume they
    // can't be built async
    const auto& draw_state = maxwell3d->draw_manager.draw_state;
    if (draw_state.index_buffer.count <= 6 || draw_state.vertex_buffer.count <= 6) {
        return false;
    }
    return true;
}

std::unique_ptr<GraphicsPipeline> PipelineCache::BuildNewGraphicsPipeline(
    const std::shared_ptr<VideoCommon::PipelineLog::Build>& build_log) {
    const Common::SoundHold::BuildWait build_wait; // for the translation, here or on a worker
    if (scheduler.ToldOpen()) {
        scheduler.HandOverFence(); // no request is answered before it is built
    }
    if (CanTranslateAsynchronously()) {
        // With an earlier pipeline's shaders only the driver compile is left, and it goes to the
        // pipeline workers: no translation worker is needed.
        if (std::unique_ptr<GraphicsPipeline> pipeline{
                CreateGraphicsPipelineFromReusedShaders(build_log)}) {
            return pipeline;
        }
        if (std::optional<std::future<TranslatedGraphicsPipeline>> translated{
                QueueGraphicsTranslation(build_log)}) {
            return AdoptTranslatedGraphicsPipeline(*translated);
        }
    }
    if (build_log) {
        build_log->src = "new";
    }
    return CreateGraphicsPipeline(build_log);
}

std::unique_ptr<GraphicsPipeline> PipelineCache::CreateGraphicsPipeline(
    ShaderPools& pools, const GraphicsPipelineCacheKey& key,
    std::span<Shader::Environment* const> envs, PipelineStatistics* statistics,
    bool build_in_parallel, bool allow_translation,
    std::shared_ptr<VideoCommon::PipelineLog::Build> build_log) try {
    auto hash = key.Hash();
    LOG_DEBUG(Render_Vulkan, "{:#016x}", hash);
    const bool mesh = std::ranges::any_of(envs, [](const Shader::Environment* env) {
        return env->ShaderStage() == Shader::Stage::Mesh;
    });
    const ShaderTranslationKey translation_key{MakeShaderTranslationKey(key, device, mesh)};
    std::shared_ptr<const ReusableShaders> shaders{FindReusableShaders(translation_key, envs, hash)};
    if (!shaders && !allow_translation) {
        return nullptr;
    }
    if (!shaders) {
        const u64 emit_begin_ns = build_log ? VideoCommon::PipelineLog::NowNs() : 0;
        // Also when translation throws.
        SCOPE_EXIT {
            if (build_log && build_log->emit_ns == 0) {
                build_log->emit_ns = VideoCommon::PipelineLog::NowNs() - emit_begin_ns;
            }
        };
        shaders = BuildGraphicsShaders(pools, translation_key, envs, hash);
        if (build_log) {
            build_log->emit_ns = VideoCommon::PipelineLog::NowNs() - emit_begin_ns;
        }
        if (!shaders) {
            return nullptr;
        }
        shader_reuse.Add(translation_key, shaders);
    }
    if (t_dropped_unmapped_pointer_word != nullptr &&
        std::ranges::any_of(shaders->InfoPointers(), [](const Shader::Info* info) {
            return info != nullptr && info->binds_unmapped_pointer_word;
        })) {
        // Before the pipeline exists: a constructed one marks its shaders building.
        *t_dropped_unmapped_pointer_word = true;
        return nullptr;
    }
    return MakeGraphicsPipeline(key, *shaders, statistics, build_in_parallel,
                                std::move(build_log));

} catch (const Shader::Exception& exception) {
    if (std::ranges::any_of(envs, [](const Shader::Environment* env) {
            return env->ShaderStage() == Shader::Stage::Task ||
                   env->ShaderStage() == Shader::Stage::Mesh;
        })) {
        // New ground: task/mesh programs were never translated before.
        LOG_ERROR(Render_Vulkan, "Task/mesh pipeline {:#016x} rejected: {}", key.Hash(),
                  exception.what());
    } else {
        LOG_ERROR(Render_Vulkan, "{}", exception.what());
    }
    auto hash = key.Hash();
    size_t env_index{0};
    for (size_t index = 0; index < Maxwell::MaxShaderProgram; ++index) {
        if (key.unique_hashes[index] == 0) {
            continue;
        }
        Shader::Environment& env{*envs[env_index]};
        ++env_index;

        // The CFG throws again for the stage that failed its flow analysis, and a throw out of this
        // handler would end the process; that stage is still the one worth dumping.
        try {
            const u32 cfg_offset{static_cast<u32>(env.StartAddress() + sizeof(Shader::ProgramHeader))};
            Shader::Maxwell::Flow::CFG cfg(env, pools.flow_block, cfg_offset, index == 0);
        } catch (const Shader::Exception&) {
        }
        env.Dump(hash, key.unique_hashes[index]);
    }
    return nullptr;
}

std::unique_ptr<GraphicsPipeline> PipelineCache::MakeGraphicsPipeline(
    const GraphicsPipelineCacheKey& key, const ReusableShaders& shaders,
    PipelineStatistics* statistics, bool build_in_parallel,
    std::shared_ptr<VideoCommon::PipelineLog::Build> build_log) {
    Common::ThreadWorker* const thread_worker{build_in_parallel ? &workers : nullptr};
    VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::PipelineBuilds);
    auto pipeline = std::make_unique<GraphicsPipeline>(
        session_stop, scheduler, buffer_cache, texture_cache, vulkan_pipeline_cache, &shader_notify, device,
        descriptor_pool, guest_descriptor_queue, descriptor_buffer_ring, thread_worker, statistics,
        render_pass_cache, key, shaders.modules, shaders.infos, std::move(build_log));
    // BuildAdmission: async shader building may drop the native draws that meet this pipeline
    // unbuilt, so meeting it promotes nothing (boot loads come before the engine: as before).
    if (BuildAdmission() && maxwell3d != nullptr &&
        maxwell3d->GetNativeMacroEngine().native_turing) {
        pipeline->LeaveMetBuildBackground();
    }
    return pipeline;
}

std::shared_ptr<const ReusableShaders> PipelineCache::FindReusableShaders(
    const ShaderTranslationKey& key, std::span<Shader::Environment* const> envs,
    u64 pipeline_hash) const {
    const ShaderReuseCache::Lookup found{shader_reuse.Find(key, envs)};
    if (found.shaders && Settings::values.dump_guest_shaders) {
        // What BuildGraphicsShaders dumps for a pipeline it translates.
        size_t env_index{0};
        for (size_t index = 0; index < Maxwell::MaxShaderProgram; ++index) {
            if (key.unique_hashes[index] != 0) {
                envs[env_index++]->Dump(pipeline_hash, key.unique_hashes[index]);
            }
        }
    }
    return found.shaders;
}

// Without environments a mesh pipeline's key lacks its point size: such pipelines take the
// translating path, which finds their reusable shaders by the full key.
bool PipelineCache::HasReusableShaders(const GraphicsPipelineCacheKey& key) const {
    return shader_reuse.Contains(MakeShaderTranslationKey(key, device));
}

// Translation (Maxwell code to IR) and SPIR-V emission of a graphics pipeline's programs. Reads
// nothing of the pipeline key but `key`, so the shaders fit every pipeline with that key and
// environments that answer the same (vk_shader_reuse.h). Null for programs with known issues.
std::shared_ptr<ReusableShaders> PipelineCache::BuildGraphicsShaders(
    ShaderPools& pools, const ShaderTranslationKey& key,
    std::span<Shader::Environment* const> pipeline_envs, u64 pipeline_hash) {
    // Translation asks the environments through recorders: their answers tell which later
    // pipelines these shaders fit.
    boost::container::static_vector<RecordingEnvironment, Maxwell::MaxShaderProgram> recorders;
    boost::container::static_vector<Shader::Environment*, Maxwell::MaxShaderProgram> envs;
    for (Shader::Environment* const env : pipeline_envs) {
        envs.push_back(&recorders.emplace_back(*env));
    }

    size_t env_index{0};
    std::array<Shader::IR::Program, Maxwell::MaxShaderProgram> programs;
    const bool uses_vertex_a{key.unique_hashes[0] != 0};
    const bool uses_vertex_b{key.unique_hashes[1] != 0};

    // Layer passthrough generation for devices without VK_EXT_shader_viewport_index_layer
    Shader::IR::Program* layer_source_program{};

    for (size_t index = 0; index < Maxwell::MaxShaderProgram; ++index) {
        const bool is_emulated_stage = layer_source_program != nullptr &&
                                       index == static_cast<u32>(Maxwell::ShaderType::Geometry);
        if (key.unique_hashes[index] == 0 && is_emulated_stage) {
            programs[index] = GenerateGeometryPassthrough(pools.inst, pools.block, host_info,
                                                          *layer_source_program,
                                                          key.passthrough_topology);
            continue;
        }
        if (key.unique_hashes[index] == 0) {
            continue;
        }
        Shader::Environment& env{*envs[env_index]};
        ++env_index;

        const u32 cfg_offset{static_cast<u32>(env.StartAddress() + sizeof(Shader::ProgramHeader))};
        Shader::Maxwell::Flow::CFG cfg(env, pools.flow_block, cfg_offset, index == 0);
        if (!uses_vertex_a || index != 1) {
            // Normal path
            programs[index] = TranslateProgram(pools.inst, pools.block, env, cfg, host_info);
        } else {
            // VertexB path when VertexA is present.
            auto& program_va{programs[0]};
            auto program_vb{TranslateProgram(pools.inst, pools.block, env, cfg, host_info)};
            programs[index] = MergeDualVertexPrograms(program_va, program_vb, env, host_info);
        }
        if (programs[index].stage == Shader::Stage::Task ||
            programs[index].stage == Shader::Stage::Mesh) {
            programs[index].info.mesh_trace = ProvMesh::TraceShader(key.unique_hashes[index]);
        }
        if (programs[index].info.untracked_global_writes != 0) {
            LOG_WARNING(Render_Vulkan, "Stage {} shader {:016x}: {} global stores/atomics through "
                        "untracked pointers", index, key.unique_hashes[index],
                        programs[index].info.untracked_global_writes);
        }
        NoteUntrackedShader(programs[index].info, key.unique_hashes[index],
                            static_cast<int>(index));

        if (device.GetDriverID() != VK_DRIVER_ID_NVIDIA_PROPRIETARY && Shader::Optimization::HasBrokenPattern(programs[index])) {
            LOG_WARNING(Render_Vulkan, "0x{:016x}: Skipping shader with known issues", key.unique_hashes[index]);
            return nullptr;
        }

        if (Settings::values.dump_guest_shaders) {
            env.Dump(pipeline_hash, key.unique_hashes[index]);
        }

        if (programs[index].info.requires_layer_emulation) {
            layer_source_program = &programs[index];
        }
    }
    if (host_info.support_handle_table_arrays) {
        // The descriptor set limits count every stage: fit the texture arrays of all together.
        std::array<Shader::IR::Program*, Maxwell::MaxShaderProgram> stages{};
        size_t num_stages{};
        for (size_t index = uses_vertex_a && uses_vertex_b ? 1 : 0;
             index < Maxwell::MaxShaderProgram; ++index) {
            const bool is_emulated_stage = layer_source_program != nullptr &&
                                           index == static_cast<u32>(Maxwell::ShaderType::Geometry);
            if (key.unique_hashes[index] != 0 || is_emulated_stage) {
                stages[num_stages++] = &programs[index];
            }
        }
        Shader::Optimization::LimitPipelineSampledTextureArrays(
            std::span{stages.data(), num_stages}, host_info);
    }
    // Each stage stays within the per-stage limit on its own (StorageBufferLimit); together they
    // share one descriptor set (upstream 6645721f2c).
    if (const u32 set_limit = host_info.max_descriptor_set_storage_buffers; set_limit != 0) {
        size_t storage_buffers{};
        for (size_t index = uses_vertex_a && uses_vertex_b ? 1 : 0;
             index < Maxwell::MaxShaderProgram; ++index) {
            if (key.unique_hashes[index] != 0) {
                storage_buffers +=
                    Shader::NumDescriptors(programs[index].info.storage_buffers_descriptors);
            }
        }
        if (storage_buffers > set_limit) {
            throw Shader::NotImplementedException(
                "Binding {} storage buffers to a pipeline whose descriptor set binds {}",
                storage_buffers, set_limit);
        }
    }
    std::array<const Shader::Info*, Maxwell::MaxShaderStage> infos{};
    std::array<u32, Maxwell::MaxShaderStage> spirv_words{};
    auto modules{std::make_shared<GraphicsShaderModules>()};
    const bool mesh_pipeline{programs[1].stage == Shader::Stage::Task ||
                             programs[1].stage == Shader::Stage::Mesh};

    const Shader::IR::Program* previous_stage{};
    Shader::Backend::Bindings binding;
    for (size_t index = uses_vertex_a && uses_vertex_b ? 1 : 0; index < Maxwell::MaxShaderProgram;
         ++index) {
        const bool is_emulated_stage = layer_source_program != nullptr &&
                                       index == static_cast<u32>(Maxwell::ShaderType::Geometry);
        if (key.unique_hashes[index] == 0 && !is_emulated_stage) {
            continue;
        }
        UNIMPLEMENTED_IF(index == 0);

        Shader::IR::Program& program{programs[index]};
        const size_t stage_index{index - 1};
        infos[stage_index] = &program.info;
        if (program.stage == Shader::Stage::VertexB) {
            program.info.paper_triangle = PaperCover::Triangle(program);
            program.info.paper_position_known = PaperCover::Position(program) || PaperCover::Signed(program);
            if (!program.info.paper_position_known) PaperCover::Matrix(program);
        }
        if (program.stage == Shader::Stage::Fragment) program.info.paper_fragment = PaperCover::Fragment(program);

        if (program.is_geometry_passthrough && previous_stage != nullptr &&
            !host_info.support_geometry_shader_passthrough) {
            // Emulated passthrough: only the previous stage's outputs can pass through (upstream
            // 310cf974eb; all 32 generics pass AMD's 128 output components). The previous stage's
            // legacy outputs are generics by now, so the ones they were mapped to are kept.
            Shader::Maxwell::TrimGeometryPassthrough(program, previous_stage->info.stores);
        }
        const auto runtime_info{MakeRuntimeInfo(programs, key, program, previous_stage)};
        ConvertLegacyToGeneric(program, runtime_info);
        if (index == static_cast<size_t>(Maxwell::ShaderType::Geometry)) {
            PruneUnreadGeometryOutputs(program,
                                       programs[static_cast<size_t>(Maxwell::ShaderType::Pixel)],
                                       key, host_info.support_geometry_shader_passthrough);
        }
        const std::vector<u32> code{EmitSPIRV(profile, runtime_info, program, binding)};
        if (mesh_pipeline) {
            DumpMeshSpirv(pipeline_hash, key.unique_hashes[index], program.stage, code);
        }
#ifdef NX2_COH_DIAG
        static constexpr std::array<const char*, Maxwell::MaxShaderStage> StageNames{"vertex", "control", "evaluation", "geometry", "fragment"};
        NeverLoadedCheck::Look(code, program.info, key.unique_hashes[index], StageNames[stage_index]);
        if (key.unique_hashes[static_cast<size_t>(Maxwell::ShaderType::Geometry)] != 0) {
            DiagDumpGeometrySpirv(pipeline_hash, key.unique_hashes[index], program.stage, code);
        }
#endif
        device.SaveShader(code);
        (*modules)[stage_index] = BuildShader(device, code);
        spirv_words[stage_index] = static_cast<u32>(code.size());

        // Text log + .spv dump. Text log is gated by gpu_log_level != Off; .spv dump
        // is independent and gated only by gpu_log_shader_dumps.
        const bool should_log = GPU::Logging::IsActive();
        const bool should_dump = Settings::values.gpu_log_shader_dumps.GetValue();
        if (should_log || should_dump) {
            static constexpr std::array stage_names{"vertex", "tess_control", "tess_eval", "geometry", "fragment"};
            const std::string shader_name = fmt::format("shader_{:016x}_{}", key.unique_hashes[index], stage_names[stage_index]);
            if (should_log) {
                const std::string shader_info = fmt::format("SPIR-V size: {} bytes, hash: {:016x}",
                    code.size() * sizeof(u32), key.unique_hashes[index]);
                GPU::Logging::GPULogger::GetInstance().LogShaderCompilation(shader_name, shader_info);
            }
            if (should_dump) {
                GPU::Logging::DumpSpirvShader(key.unique_hashes[index],
                                              std::span<const u32>(code.data(), code.size()));
            }
        }

        if (device.HasDebuggingToolAttached()) {
            const std::string name{fmt::format("Shader {:016x}", key.unique_hashes[index])};
            (*modules)[stage_index].SetObjectNameEXT(name.c_str());
        }
        previous_stage = &program;
    }

    auto shaders{std::make_shared<ReusableShaders>()};
    shaders->modules = std::move(modules);
    shaders->spirv_words = spirv_words;
    auto stage_infos{std::make_shared<ReusableShaders::StageInfos>()};
    // (Only stages with a module, as the pipelines took them: InfoPointers.)
    for (size_t stage = 0; stage < infos.size(); ++stage) {
        if (infos[stage] && (*shaders->modules)[stage]) {
            (*stage_infos)[stage] = *infos[stage];
        }
    }
    shaders->infos = std::move(stage_infos);
    for (RecordingEnvironment& recorder : recorders) {
        shaders->reads.push_back(recorder.TakeReads());
    }
    return shaders;
}

namespace {
// Pipelines built on the GPU thread at run time (shader translation; the driver compile is on
// workers): every one over 2 ms is logged, and the total every 10 s, to tell how much of the
// stutter on new content is translation.
void ReportRuntimePipeline(const char* kind, std::chrono::steady_clock::time_point begin) {
    static std::chrono::steady_clock::duration total{};
    static u32 count{}, logged{};
    static auto window = std::chrono::steady_clock::now();
    const auto now = std::chrono::steady_clock::now();
    const auto elapsed = now - begin;
    total += elapsed;
    ++count;
    const auto ms = [](auto d) { return std::chrono::duration<double, std::milli>(d).count(); };
    if (elapsed > std::chrono::milliseconds{2} && logged < 400) {
        ++logged;
        LOG_INFO(Render_Vulkan, "{} pipeline built on the GPU thread in {:.1f} ms", kind, ms(elapsed));
    }
    if (now - window > std::chrono::seconds{10}) {
        LOG_INFO(Render_Vulkan, "Runtime pipelines in the last 10 s: {} built, {:.1f} ms on the GPU thread",
                 count, ms(total));
        total = {};
        count = 0;
        window = now;
    }
}

// Graphics pipelines translated on worker threads: what they still cost the GPU thread
// (environments and snapshots, waiting) and the workers, logged every 10 s.
// Used on the GPU thread only.
class TranslationReport {
public:
    using Duration = std::chrono::steady_clock::duration;

    void Queued(Duration preparation, size_t snapshot_bytes) {
        ++queued;
        preparation_time += preparation;
        copied_bytes += snapshot_bytes;
        LogEvery10Seconds();
    }

    void NotDetached() {
        ++not_detached;
        LogEvery10Seconds();
    }

    void Waited(Duration wait) {
        wait_time += wait;
        LogEvery10Seconds();
    }

    void Adopted(Duration build) {
        ++adopted;
        build_time += build;
        LogEvery10Seconds();
    }

private:
    void LogEvery10Seconds() {
        const auto now = std::chrono::steady_clock::now();
        if (now - window < std::chrono::seconds{10}) {
            return;
        }
        const auto ms = [](Duration d) { return std::chrono::duration<double, std::milli>(d).count(); };
        LOG_INFO(Render_Vulkan,
                 "Graphics pipelines translated on workers in the last 10 s: {} queued ({} KiB "
                 "of state copied), {} adopted ({:.1f} ms on workers), {} built on the GPU "
                 "thread (texture pool not contiguous); GPU thread: {:.1f} ms preparing, {:.1f} "
                 "ms waiting",
                 queued, copied_bytes / 1024, adopted, ms(build_time),
                 not_detached, ms(preparation_time), ms(wait_time));
        // Start a new window.
        *this = TranslationReport{};
    }

    u32 queued{};
    u32 not_detached{};
    u32 adopted{};
    size_t copied_bytes{};
    Duration preparation_time{};
    Duration wait_time{};
    Duration build_time{};
    std::chrono::steady_clock::time_point window{std::chrono::steady_clock::now()};
};

TranslationReport& GetTranslationReport() {
    static TranslationReport report;
    return report;
}
} // Anonymous namespace

bool SkipsUnbuiltDraws() {
    return skip_unbuilt_draws;
}

// EDEN_NX2_BUILD_ADMISSION (default 1): the builds a draw or dispatch waits for come first.
// - A native draw that async shader building drops leaves its pipeline's build at background
//   priority (0: every unbuilt pipeline a draw meets is promoted, so in a burst the waited builds
//   queue behind them), until its draws were dropped for a second
//   (GraphicsPipeline::NoteDroppedDraw).
// - A compute pipeline a dispatch waits for goes ahead of the queued graphics builds.
// Holding the background builds back while waited ones run was tried and dropped: on a cold OoT
// scene entry it did not shorten the waits (10.6 s against 9.4 s) and kept dropped objects
// missing four times as long (median).
// Never inlined: its callers keep the control flow their PGO profiles match.
[[gnu::noinline]] bool BuildAdmission() noexcept {
    static const bool on = [] {
        const char* const value = std::getenv("EDEN_NX2_BUILD_ADMISSION");
        return value == nullptr || value[0] != '0';
    }();
    return on;
}

// The depth test passes nowhere once the object's own depth-only draw is gone: EQUAL, and no
// depth writes (the draw cannot lay the depth it tests against).
bool PassesNowhere(const Tegra::Engines::Maxwell3D::Regs& regs) {
    using Op = Tegra::Engines::Maxwell3D::Regs::ComparisonOp;
    return regs.depth_test_enable != 0 && regs.depth_write_enabled == 0 &&
           (regs.depth_test_func == Op::Equal_D3D || regs.depth_test_func == Op::Equal_GL);
}

#ifdef NX2_COH_DIAG
// EDEN_NX2_PIPELINE_LOG=1: one line per draw that waits for its pipeline, to choose how far the
// rules "drawn in the frame before" and "fully cleared in this frame" may be widened (compare
// clears with clip and sc0 only at res=1: the clears are in scaled rows):
//   unbuiltkeep p=<present> hash=<pipeline> rej=<as pipebuild> org=<window origin: 0 = as the
//     clears below, else sc0 counts rows from the bottom> res=<resolution factor>
//     clip=<x,y,WxH> sc0=<x,y,WxH>|-
//     t<slot>=img:,va:,WxH,fmt:,gap:<frames since the target was drawn before this one, -1: never>,
//     addr1:/shape1:<other images at its address / of its shape drawn in the frame before>,
//     clr:<x,y,WxHxLayers + c|d|s, joined with +: this frame's clears of it>   (t8: depth)
void LogKeptDraw(const Tegra::Engines::Maxwell3D::Regs& regs, const GraphicsPipeline& pipeline,
                 TextureCache& texture_cache, u64 rejects, u32 written) {
    constexpr u32 unknown = TextureCache::DrawnRtCount | TextureCache::DrawnNoView |
                            TextureCache::DrawnDirtyNotFound | TextureCache::Drawn3DLevel;
    const auto& clip = regs.surface_clip;
    const auto& scissor = regs.scissor_test[0];
    std::string line = fmt::format(
        "unbuiltkeep p={} hash={:016x} rej={:x} org={} res={} clip={},{},{}x{} sc0={}",
        Core::g_nx2_present_count.load(std::memory_order_relaxed), pipeline.CacheKey().Hash(),
        rejects, static_cast<u32>(regs.window_origin.mode.Value()),
        Settings::values.resolution_info.up_factor, clip.x, clip.y, clip.width, clip.height,
        scissor.enable == 0
            ? std::string{"-"}
            : fmt::format("{},{},{}x{}", scissor.min_x, scissor.min_y,
                          scissor.max_x - scissor.min_x, scissor.max_y - scissor.min_y));
    for (u32 bits = written; bits != 0; bits &= bits - 1) {
        const u32 slot = static_cast<u32>(std::countr_zero(bits));
        const bool depth = slot == Tegra::Engines::Maxwell3D::Regs::NumRenderTargets;
        // (The colour reasons are those of every colour target together.)
        if (((rejects >> (depth ? DEPTH_TARGET_SHIFT : COLOR_TARGET_SHIFT)) & unknown) != 0) {
            line += fmt::format(" t{}=?", slot);
        } else {
            line += ' ' + texture_cache.DiagKeptTarget(slot);
        }
    }
    line += '\n';
    std::fwrite(line.data(), 1, line.size(), stderr);
}
#endif

// The reasons a draw with these facts waits at this skip level (0: none), counted in the census.
u64 CountedDrawRejects(const Tegra::Engines::Maxwell3D::Regs& regs, const ProgramFacts& facts,
                       TextureCache& texture_cache, bool indirect, bool dirty_targets,
                       bool counted_observed, u32& written) {
    u64 rejects = NativeDrawRejects(
        regs, facts, [&texture_cache](u32 index) { return texture_cache.TargetDrawnRejects(index); },
        counted_observed, written);
    auto& census = GetUnbuiltSkipCensus();
    census.indirect.fetch_add(indirect ? 1 : 0, std::memory_order_relaxed);
    census.dirty_targets.fetch_add(dirty_targets ? 1 : 0, std::memory_order_relaxed);
    if (rejects == 0) {
        census.skippable.fetch_add(1, std::memory_order_relaxed);
    } else {
        census.first[std::countr_zero(rejects)].fetch_add(1, std::memory_order_relaxed);
        for (u64 bits = rejects; bits != 0; bits &= bits - 1) {
            census.any[std::countr_zero(bits)].fetch_add(1, std::memory_order_relaxed);
        }
        if (std::popcount(rejects) == 1) {
            census.sole[std::countr_zero(rejects)].fetch_add(1, std::memory_order_relaxed);
        }
    }
    if (census.evals.fetch_add(1, std::memory_order_relaxed) % 1024 == 1023) {
        LogUnbuiltSkipCensus("running");
    }
    // The reasons the draw waits for at this level (the census counted all).
    if (AsyncSkipLevel() >= 2) {
        rejects &= ~(u64{RejectNoColorWrite} | RejectCountedObserved);
    }
    return rejects;
}

bool CanSkipUnbuiltNativeDraw(const Tegra::Engines::Maxwell3D::Regs& regs,
                              const GraphicsPipeline& pipeline, TextureCache& texture_cache,
                              bool indirect, bool dirty_targets, bool counted_observed,
                              u32& written) {
    u64 rejects = CountedDrawRejects(regs, FactsOf(pipeline), texture_cache, indirect,
                                     dirty_targets, counted_observed, written);
    if (pair_ledger.match != nullptr) {
        // ProbePairDrop matched this draw: a depth-only draw goes with its dropped colour draw.
        // Every other reason still holds it.
        if (pair_ledger.match_depth) {
            rejects &= ~u64{RejectNoColorWrite};
        } else if (PassesNowhere(regs)) {
            // A colour draw whose depth-only draw went in this frame, tested EQUAL without depth
            // writes: it passes the test nowhere and leaves every attachment as it is, drawn or
            // dropped. The rules that protect a colour target's contents (written last frame,
            // cleared, never read back) have nothing to protect; it stamps no target either.
            constexpr u64 waivable =
                u64{TextureCache::DrawnGuestRead | TextureCache::DrawnNoHistoryClean |
                    TextureCache::DrawnNoHistoryDirty | TextureCache::DrawnNotCleared}
                << COLOR_TARGET_SHIFT;
            if ((rejects & waivable) != 0) {
                rejects &= ~waivable;
                written &= 1U << Tegra::Engines::Maxwell3D::Regs::NumRenderTargets;
                pair_ledger.waived += rejects == 0;
            }
        }
        if (rejects != 0) {
            ++pair_ledger.refused_rules;
            pair_ledger.refused_counted += (rejects & RejectCountedObserved) != 0;
            pair_ledger.refused_target += (rejects >> COLOR_TARGET_SHIFT) != 0;
            pair_ledger.match = nullptr;
        }
    }
    // The draw is kept: with its pipeline as it is. A built pipeline's log record keeps the
    // reasons of its own build's draws.
    if (rejects == 0 || !EndPairSuspension()) {
        pipeline.NoteUnbuiltRejects(rejects);
#ifdef NX2_COH_DIAG
        if (rejects != 0 && VideoCommon::PipelineLog::Enabled()) {
            LogKeptDraw(regs, pipeline, texture_cache, rejects, written);
        }
#endif
    }
    return rejects == 0;
}

[[gnu::noinline]] void ProbePairDrop(
    GraphicsPipeline& pipeline, Tegra::Engines::Maxwell3D& maxwell3d, bool is_indexed,
    u32 instances,
    const Tegra::Engines::Maxwell3D::DrawManager::IndirectParams* indirect_params) noexcept {
    auto& ledger = pair_ledger;
    const bool indirect = indirect_params != nullptr;
    // The last draw's decision is over: a colour draw of it that was not dropped is drawn.
    SettlePairColor();
    ledger.engine = &maxwell3d;
    ledger.instances = instances;
    ledger.indexed = is_indexed;
    ledger.indirect = indirect;
    ledger.match = nullptr;
    // Every way out of the last draw's decision ended its suspension; were one ever missed, the
    // pipeline would stay unbuilt for good.
    EndPairSuspension();
    if (ledger.live == 0) {
        return;
    }
    // Only where PrepareDraw's unbuilt decision runs for a pipeline that counts as unbuilt: it
    // ends the suspension set below.
    if (!skip_unbuilt_draws || !maxwell3d.GetNativeMacroEngine().native_turing ||
        !PairableDraw(maxwell3d, pipeline, is_indexed, indirect)) {
        return;
    }
    PairEntry& mesh = PairSlot(MakePairKey(maxwell3d, is_indexed, instances));
    if (!mesh.used) {
        return;
    }
    RollPair(mesh);
    if (WritesAnyColor(maxwell3d.regs, pipeline)) {
        // Pending until the decision is over: dropped (NotePairDrop) or drawn (SettlePairColor).
        ledger.color_object_count = MakePairObjects(maxwell3d, ledger.color_objects);
        ledger.color_debt = FindPairDebt(mesh, ledger.color_objects, ledger.color_object_count);
        ledger.color_mesh = &mesh;
        ledger.color_writes_depth = maxwell3d.regs.depth_write_enabled != 0;
        if (ledger.color_debt == nullptr) {
            // The usual decision for an unbuilt pipeline, else drawn.
            return;
        }
        // Its depth-only draw was dropped in this frame: dropped as well, also when the
        // pipeline is built (it finished between the passes, or does during the decision).
        ledger.match_by = ledger.color_debt;
        ledger.match_depth = false;
    } else {
        if (!IsDepthFill(maxwell3d.regs, pipeline)) {
            return;
        }
        ++mesh.depth_seen;
        if (PairBlocked(mesh)) {
            ++ledger.refused_blocked;
            return;
        }
        if (PairRecent(mesh.unsafe_frame, 3)) {
            // A dropped colour draw of the mesh would draw wrong without this depth.
            ++ledger.refused_unsafe;
            return;
        }
        const u32 drops = PairDropsBefore(mesh);
        if (drops == 0 || mesh.last_frame <= mesh.created) {
            // No colour drops in a frame the entry saw whole (entered in the frame before, or
            // in this one).
            ++ledger.refused_new;
            return;
        }
        if (mesh.depth_drops >= drops) {
            ++ledger.refused_count;
            return;
        }
        PairEntry* by = &mesh;
        ledger.match_charged = 0;
        // Whole mesh: in the frame before (seen whole: last_frame is it) every colour draw of
        // the mesh was dropped, one per depth-only draw, and none is drawn so far.
        const bool kept = PairRecent(mesh.kept_frame, 1);
        if (kept || mesh.prev_seen != mesh.prev_drops) {
            PairObjects objects;
            const u32 count = MakePairObjects(maxwell3d, objects);
            by = FindPairObject(mesh, objects, count);
            if (by == nullptr) {
                ++(kept ? ledger.refused_kept : ledger.refused_unequal);
                return;
            }
            if (by->depth_drops >= PairDropsBefore(*by)) {
                ++ledger.refused_count;
                return;
            }
        }
        if (by->color->IsBuilt()) {
            ++ledger.refused_built;
            return;
        }
        ledger.match_by = by;
        ledger.match_depth = true;
    }
    ledger.match = &mesh;
    pipeline.SuspendForPairDrop();
    ledger.suspended = &pipeline;
}

[[gnu::noinline]] void EndPairDropIf(bool kept) noexcept {
    if (kept) {
        pair_ledger.refused_rules += pair_ledger.match != nullptr;
        pair_ledger.refused_counted += pair_ledger.match != nullptr;
        pair_ledger.match = nullptr;
        EndPairSuspension();
    }
}

void NoteAdditivePhantoms(u64 count, u64 epoch_total) noexcept {
    pair_ledger.phantoms += count;
    pair_ledger.phantom_epoch_max = std::max(pair_ledger.phantom_epoch_max, epoch_total);
}

[[gnu::noinline]] void TickPairLedger() noexcept {
    auto& ledger = pair_ledger;
    // The frame's last colour draw, if pending.
    SettlePairColor();
    ++ledger.frame;
    ledger.match = nullptr;
    if (ledger.live == 0) {
        return;
    }
    // Keeps the meshes with colour drops in the frame that ended (or blocked lately) and the
    // addresses with drops or drawn colour draws lately of a mesh kept; the table is filled again
    // without the others (open addressing has no removal).
    static std::array<PairEntry, PairLedger::MAX_LIVE> kept;
    u32 count = 0;
    for (PairEntry& entry : ledger.slots) {
        if (!entry.used) {
            continue;
        }
        RollPair(entry);
        if (PairDropsBefore(entry) != 0 ||
            (entry.key.object != 0 ? PairKept(entry) : PairBlocked(entry))) {
            kept[count++] = entry;
        }
        entry = {};
    }
    ledger.live = 0;
    ledger.objects = 0;
    for (u32 index = 0; index < count; ++index) {
        if (kept[index].key.object == 0) {
            PairSlot(kept[index].key) = kept[index];
            ++ledger.live;
        }
    }
    for (u32 index = 0; index < count; ++index) {
        const PairEntry& entry = kept[index];
        if (entry.key.object == 0) {
            continue;
        }
        PairKey mesh_key = entry.key;
        mesh_key.object = 0;
        if (const PairEntry& mesh = PairSlot(mesh_key);
            mesh.used && mesh.generation == entry.generation) {
            PairSlot(entry.key) = entry;
            ++ledger.live;
            ++ledger.objects;
        }
    }
}

[[gnu::noinline]] void NoteDroppedUnbuiltDraw(GraphicsPipeline& pipeline) noexcept {
    if (NotePairDrop(pipeline)) {
        // A built pipeline's draw, dropped with its pair: no build to hurry.
        return;
    }
    if (BuildAdmission()) {
        pipeline.NoteDroppedDraw();
    }
}

// The draw skip's level (EDEN_NX2_ASYNC_SKIP_LEVEL, default 2; =1 selects level 1). A draw the
// pair ledger drops with its other pass (ProbePairDrop matched it: a depth-only draw with its
// dropped colour draw, or a colour draw whose depth-only draw went in this frame) is decided at
// level 2 (EDEN_NX2_PAIR_COUNTED, default 1): Z-pass counted after a report of the count or under
// a GPU predicate, it is dropped all the same and adds a phantom sample to each later report of
// the epoch (the object reads visible until its pipeline is built), so an object is not left half
// drawn for an occlusion count. The only other level-2 rule, "no colour write", the ledger lifts
// for its depth-only draws anyway.
[[gnu::noinline]] u32 AsyncSkipLevel() noexcept {
    static const u32 level = [] {
        const char* const value = std::getenv("EDEN_NX2_ASYNC_SKIP_LEVEL");
        return value != nullptr && value[0] == '1' ? 1U : 2U;
    }();
    static const bool pair_counted = [] {
        const char* const value = std::getenv("EDEN_NX2_PAIR_COUNTED");
        return value == nullptr || value[0] != '0';
    }();
    return pair_counted && pair_ledger.match != nullptr ? 2U : level;
}

bool TracksDrawnTargets() {
    // The draw skip needs the history; the pipeline log's `skippable` column reports it too.
    return skip_unbuilt_draws || VideoCommon::PipelineLog::Enabled();
}

std::unique_ptr<GraphicsPipeline> PipelineCache::CreateGraphicsPipeline(
    const std::shared_ptr<VideoCommon::PipelineLog::Build>& build_log) {
    const auto begin = std::chrono::steady_clock::now();
    SCOPE_EXIT {
        ReportRuntimePipeline("Graphics", begin);
    };
    GraphicsEnvironments environments;
    GetGraphicsEnvironments(environments, graphics_key.unique_hashes);

    main_pools.ReleaseContents();
    auto pipeline{CreateGraphicsPipeline(main_pools, graphics_key, environments.Span(), nullptr,
                                         true, true, build_log)};
    if (!pipeline || pipeline_cache_filename.empty()) {
        return pipeline;
    }
    SerializeGraphicsPipeline(graphics_key, std::move(environments.envs));
    QueueVulkanPipelineCacheFlush();
    return pipeline;
}

std::unique_ptr<GraphicsPipeline> PipelineCache::CreateGraphicsPipelineFromReusedShaders(
    const std::shared_ptr<VideoCommon::PipelineLog::Build>& build_log) {
    if (!HasReusableShaders(graphics_key)) {
        return nullptr;
    }
    if (build_log) {
        build_log->src = "reuse";
    }
    const auto begin = std::chrono::steady_clock::now();
    GraphicsEnvironments environments;
    GetGraphicsEnvironments(environments, graphics_key.unique_hashes);
    auto pipeline{CreateGraphicsPipeline(main_pools, graphics_key, environments.Span(), nullptr,
                                         true, false, build_log)};
    if (!pipeline) {
        return nullptr;
    }
    ReportRuntimePipeline("Graphics (reused shaders)", begin);
    if (!pipeline_cache_filename.empty()) {
        SerializeGraphicsPipeline(graphics_key, std::move(environments.envs));
        QueueVulkanPipelineCacheFlush();
    }
    return pipeline;
}

void PipelineCache::SerializeGraphicsPipeline(const GraphicsPipelineCacheKey& key,
                                              GraphicsEnvironmentArray envs) {
    serialization_thread.QueueWork([this, key, envs = std::move(envs)] {
        boost::container::static_vector<const GenericEnvironment*, Maxwell::MaxShaderProgram>
            env_ptrs;
        for (size_t index = 0; index < Maxwell::MaxShaderProgram; ++index) {
            if (key.unique_hashes[index] != 0) {
                env_ptrs.push_back(&envs[index]);
            }
        }
        SerializePipeline(pipeline_cache_file, key, env_ptrs, pipeline_cache_filename,
                          CacheVersion());
    });
}

// Asynchronous translation of native graphics pipelines (NX2_SHADER_STUTTER.md).
//
// The GPU thread used to translate a new pipeline (Maxwell code to IR to SPIR-V) before its
// draw, ~2-4 ms each. Now it builds the environments, detaches them from the 3D engine (copies
// what translation reads, see GraphicsEnvironment::Detach) and queues the translation on
// translation_workers, then waits for the result; driver compilation runs on pipeline workers.
// The draw gets its pipeline, and environments that cannot detach use the GPU thread instead.
//
// Only native (Switch 2) programs take this path: their code was lowered when the shader cache
// met them, so translation never reads guest memory for instructions. Compute pipelines stay
// synchronous.
bool PipelineCache::CanTranslateAsynchronously() const {
    if (!use_async_translation) {
        return false;
    }
    if (!maxwell3d->GetNativeMacroEngine().native_turing) {
        return false;
    }
    for (size_t index = 0; index < Maxwell::MaxShaderProgram; ++index) {
        if (graphics_key.unique_hashes[index] == 0) {
            continue;
        }
        if (!shader_infos[index] || !shader_infos[index]->lowered_native) {
            return false;
        }
    }
    return true;
}

std::optional<std::future<PipelineCache::TranslatedGraphicsPipeline>>
PipelineCache::QueueGraphicsTranslation(
    const std::shared_ptr<VideoCommon::PipelineLog::Build>& build_log) {
    const auto begin = std::chrono::steady_clock::now();
    GraphicsEnvironments environments;
    GetGraphicsEnvironments(environments, graphics_key.unique_hashes);

    size_t snapshot_bytes{};
    for (size_t index = 0; index < Maxwell::MaxShaderProgram; ++index) {
        if (graphics_key.unique_hashes[index] == 0) {
            continue;
        }
        if (!environments.envs[index].Detach()) {
            GetTranslationReport().NotDetached();
            return std::nullopt;
        }
        snapshot_bytes += environments.envs[index].SnapshotSizeBytes();
    }

    if (build_log) {
        build_log->src = "async";
    }
    std::promise<TranslatedGraphicsPipeline> promise;
    std::future<TranslatedGraphicsPipeline> result{promise.get_future()};
    translation_workers.QueueWork([this, key = graphics_key, envs = std::move(environments.envs),
                                   promise = std::move(promise), build_log]() mutable {
        promise.set_value(TranslateGraphicsPipeline(key, std::move(envs), std::move(build_log)));
    }, Common::QueuePriority::Demand); // before the late ones, whose draws are dropped
    GetTranslationReport().Queued(std::chrono::steady_clock::now() - begin, snapshot_bytes);
    return result;
}

PipelineCache::TranslatedGraphicsPipeline PipelineCache::TranslateGraphicsPipeline(
    const GraphicsPipelineCacheKey& key, GraphicsEnvironmentArray envs,
    std::shared_ptr<VideoCommon::PipelineLog::Build> build_log) {
    const auto begin = std::chrono::steady_clock::now();
    ShaderPools pools;
    boost::container::static_vector<Shader::Environment*, Maxwell::MaxShaderProgram> env_ptrs;
    for (size_t index = 0; index < Maxwell::MaxShaderProgram; ++index) {
        if (key.unique_hashes[index] != 0) {
            env_ptrs.push_back(&envs[index]);
        }
    }
    std::unique_ptr<GraphicsPipeline> pipeline;
    try {
        // The scheduler waits for driver compilation at the first draw, while the GPU thread
        // waits only for translation.
        pipeline = CreateGraphicsPipeline(pools, key, MakeSpan(env_ptrs), nullptr, true, true,
                                          std::move(build_log));
    } catch (const std::exception& exception) {
        // Shader errors are handled inside; nothing else may end the worker thread.
        LOG_ERROR(Render_Vulkan, "Graphics pipeline translation failed: {}", exception.what());
    }
    return {
        .key = key,
        .pipeline = std::move(pipeline),
        .envs = std::move(envs),
        .build_time = std::chrono::steady_clock::now() - begin,
    };
}

std::unique_ptr<GraphicsPipeline> PipelineCache::AdoptTranslatedGraphicsPipeline(
    std::future<TranslatedGraphicsPipeline>& translated) {
    const auto begin = std::chrono::steady_clock::now();
    // This draw must be shown (one that may be dropped took QueueLateTranslation).
    TranslatedGraphicsPipeline result{translated.get()};
    GetTranslationReport().Waited(std::chrono::steady_clock::now() - begin);
    GetTranslationReport().Adopted(result.build_time);
    // What CreateGraphicsPipeline() does after building on the GPU thread.
    if (result.pipeline && !pipeline_cache_filename.empty()) {
        SerializeGraphicsPipeline(result.key, std::move(result.envs));
        QueueVulkanPipelineCacheFlush();
    }
    return std::move(result.pipeline);
}

// Late translation. A draw that async shader building may drop does not need its programs'
// translation either: the rules read the registers, the pipeline key and two facts known before
// it (MayDropUntranslated). So the worker translates while the GPU thread goes on, and the draws
// are dropped until the GPU thread finds the result at a later draw of the key. A draw that must
// be shown takes the path above, or waits for a translation that is already under way.
bool PipelineCache::MayDropUntranslated(LateDraw& late) {
    if (!SkipsUnbuiltDraws() || !CanTranslateAsynchronously() || !StagesStoreFree() ||
        Settings::values.dump_guest_shaders) {
        return false;
    }
    const auto& regs{maxwell3d->regs};
    if (AsyncSkipLevel() < 2 && regs.zpass_pixel_count_enable != 0) {
        // Level 1 also asks the query cache about the draw's predicate.
        return false;
    }
    u32 stored_colors = 0;
    if (const ShaderInfo* const pixel{
            shader_infos[static_cast<size_t>(Maxwell::ShaderType::Pixel)].get()}) {
        // ExitFragment (exit_program.cpp) stores a colour exactly when the header names it.
        Shader::ProgramHeader header;
        std::memcpy(&header, pixel->lowered_native->code.data(), sizeof(header));
        for (u32 index = 0; index < Maxwell::NumRenderTargets; ++index) {
            stored_colors |= u32{header.ps.HasOutputComponents(index)} << index;
        }
    }
    const ProgramFacts facts{true, graphics_key.state.xfb_enabled != 0,
                             graphics_key.state.attachment0_dual_source_blend != 0,
                             stored_colors};
    return CountedDrawRejects(regs, facts, texture_cache, late.indirect,
                              maxwell3d->dirty.flags[VideoCommon::Dirty::RenderTargets],
                              late.counted_observed, late.written) == 0;
}

bool PipelineCache::QueueLateTranslation() {
    // Translated already for another pipeline: only the driver compile is left.
    if (HasReusableShaders(graphics_key)) {
        return false;
    }
    // The snapshots waiting for a worker (Mario Kart World's pool: 4 MiB a pipeline).
    constexpr size_t MaxSnapshotBytes = 256ULL << 20;
    if (late_snapshot_bytes.load(std::memory_order_relaxed) >= MaxSnapshotBytes) {
        late_counts.full.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    // Detach copies without a flush and asks the buffer cache itself, but the texture cache only
    // at High GPU accuracy. An image the GPU wrote over the bytes takes the usual path.
    const auto image_newer = [this](GPUVAddr address, u64 size) {
        std::scoped_lock lock{texture_cache.mutex};
        return std::ranges::any_of(
            gpu_memory->GetSubmappedRange(address, size), [this](const auto& range) {
                const auto device_addr = gpu_memory->GpuToCpuAddress(range.first);
                return device_addr &&
                       texture_cache.IsRegionGpuModified(*device_addr, range.second);
            });
    };
    const auto& pool_regs{maxwell3d->regs.tex_header};
    bool newer = image_newer(pool_regs.Address(), (u64{pool_regs.limit} + 1) *
                                                      sizeof(Tegra::Texture::TICEntry));
    for (size_t index = 0; index < Maxwell::MaxShaderProgram && !newer; ++index) {
        newer = graphics_key.unique_hashes[index] != 0 &&
                std::ranges::any_of(
                    maxwell3d->state.shader_stages[index == 0 ? 0 : index - 1].const_buffers,
                    [&](const auto& buffer) {
                        return buffer.enabled && buffer.size != 0 &&
                               image_newer(buffer.address,
                                           (std::min)(buffer.size,
                                                      u32{Maxwell::MaxConstBufferSize}) +
                                               sizeof(u32));
                    });
    }
    if (newer) {
        late_counts.image.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    const u64 begin_ns = VideoCommon::PipelineLog::NowNs();
    auto translation{std::make_shared<LateTranslation>()};
    translation->mapping_generation = gpu_memory->MappingGeneration();
    GraphicsEnvironments environments;
    try {
        GetGraphicsEnvironments(environments, graphics_key.unique_hashes);
    } catch (const Shader::Exception&) {
        return false; // The usual path meets it again and handles it.
    }
    std::shared_ptr<const GraphicsEnvironment::TexturePool> pool;
    for (size_t index = 0; index < Maxwell::MaxShaderProgram; ++index) {
        if (graphics_key.unique_hashes[index] != 0 && !environments.envs[index].Detach(&pool)) {
            return false;
        }
    }
    const size_t snapshot_bytes = pool->size() * sizeof(Tegra::Texture::TICEntry);
    late_snapshot_bytes.fetch_add(snapshot_bytes, std::memory_order_relaxed);
    translation->envs = std::move(environments.envs);
    translation->memory = gpu_memory->shared_from_this();
    translation->build_log = RequestGraphicsBuild(graphics_key, "run", true);
    if (const auto& log = translation->build_log) {
        log->src = "async";
        log->gpu_wait_ns = VideoCommon::PipelineLog::NowNs() - begin_ns;
        VideoCommon::PipelineLog::AddFrameWait(*log, log->gpu_wait_ns, false);
    }
    // Weak: the translation holds the job. It is in late_translations until its result is taken.
    auto translate = [this, key = graphics_key, weak = std::weak_ptr{translation},
                      snapshot_bytes] {
        const auto late = weak.lock();
        if (!late) {
            return;
        }
        const u64 emit_begin_ns = VideoCommon::PipelineLog::NowNs();
        ShaderPools pools;
        boost::container::static_vector<Shader::Environment*, Maxwell::MaxShaderProgram> env_ptrs;
        for (size_t index = 0; index < Maxwell::MaxShaderProgram; ++index) {
            if (key.unique_hashes[index] != 0) {
                env_ptrs.push_back(&late->envs[index]);
            }
        }
        const bool mesh = std::ranges::any_of(env_ptrs, [](const Shader::Environment* env) {
            return env->ShaderStage() == Shader::Stage::Mesh;
        });
        const ShaderTranslationKey translation_key{MakeShaderTranslationKey(key, device, mesh)};
        try {
            late->shaders =
                BuildGraphicsShaders(pools, translation_key, MakeSpan(env_ptrs), key.Hash());
            if (late->shaders) {
                shader_reuse.Add(translation_key, late->shaders);
            }
        } catch (const std::exception&) {
            // The GPU thread translates it again and reports what is wrong.
            late->shaders = nullptr;
        }
        for (GraphicsEnvironment& env : late->envs) {
            env.ReleaseSnapshot();
        }
        late_snapshot_bytes.fetch_sub(snapshot_bytes, std::memory_order_relaxed);
        late->emit_ns = VideoCommon::PipelineLog::NowNs() - emit_begin_ns;
        late->done.store(true, std::memory_order_release);
        late->done.notify_one();
    };
    translation->job = PipelineBuildJob::Queue(translation_workers, std::move(translate), nullptr);
    late_translations.emplace(graphics_key, std::move(translation));
    late_counts.queued.fetch_add(1, std::memory_order_relaxed);
    return true;
}

std::unique_ptr<GraphicsPipeline> PipelineCache::AdoptLateTranslation(
    LateTranslation& translation) {
    if (!translation.done.load(std::memory_order_acquire)) {
        late_counts.waited.fetch_add(1, std::memory_order_relaxed);
        const Common::SoundHold::BuildWait build_wait;
        // This draw must be shown: translate here if no worker has started, else raise the worker.
        if (!translation.job->TrySteal()) {
            translation.job->Promote();
            scheduler.HandOverFence();
            translation.done.wait(false, std::memory_order_acquire);
        }
    }
    if (translation.build_log) {
        translation.build_log->emit_ns = translation.emit_ns;
    }
    // A pointer mapped or unmapped since the draw was dropped: the worker's answer may not be the
    // draw's, and the pipeline would keep it.
    bool usable = translation.shaders != nullptr;
    for (size_t index = 0; index < Maxwell::MaxShaderProgram; ++index) {
        usable = usable && (graphics_key.unique_hashes[index] == 0 ||
                            translation.envs[index].StoragePointersUnchangedSince(
                                translation.mapping_generation));
    }
    if (!usable) {
        late_counts.again.fetch_add(1, std::memory_order_relaxed);
        return nullptr;
    }
    auto pipeline{MakeGraphicsPipeline(graphics_key, *translation.shaders, nullptr, true,
                                       translation.build_log)};
    late_counts.adopted.fetch_add(1, std::memory_order_relaxed);
#ifdef NX2_COH_DIAG
    // What MayDropUntranslated took from the header and the store proof.
    u32 header_colors = 0;
    if (graphics_key.unique_hashes[static_cast<size_t>(Maxwell::ShaderType::Pixel)] != 0) {
        const auto& sph{
            translation.envs[static_cast<size_t>(Maxwell::ShaderType::Pixel)].SPH()};
        for (u32 index = 0; index < Maxwell::NumRenderTargets; ++index) {
            header_colors |= u32{sph.ps.HasOutputComponents(index)} << index;
        }
    }
    if (!pipeline->WritesOnlyAttachments() || StoredColors(*pipeline) != header_colors) {
        late_counts.wrong.fetch_add(1, std::memory_order_relaxed);
        LOG_ERROR(Render_Vulkan, "Late translation {:016x}: draws were dropped wrongly",
                  graphics_key.Hash());
    }
#endif
    if (!pipeline_cache_filename.empty()) {
        SerializeGraphicsPipeline(graphics_key, std::move(translation.envs));
        QueueVulkanPipelineCacheFlush();
    }
    return pipeline;
}

std::unique_ptr<ComputePipeline> PipelineCache::CreateComputePipeline(
    const ComputePipelineCacheKey& key, const ShaderInfo* shader,
    const std::shared_ptr<VideoCommon::PipelineLog::Build>& build_log,
    std::span<const u64> keep_pointers, std::optional<u32>* refused_bank) {
    const auto begin = std::chrono::steady_clock::now();
    SCOPE_EXIT {
        ReportRuntimePipeline("Compute", begin);
    };
    const GPUVAddr program_base{kepler_compute->regs.code_loc.Address()};
    const auto& qmd{kepler_compute->launch_description};
    ComputeEnvironment env{*kepler_compute, *gpu_memory, program_base, qmd.program_start,
                           shader->lowered_native};
    env.SetCachedSize(shader->size_bytes);
    env.KeepStoragePointers(keep_pointers);

    main_pools.ReleaseContents();
    auto pipeline{CreateComputePipeline(main_pools, key, env, nullptr, true, build_log)};
    if (!pipeline && refused_bank) {
        *refused_bank = env.RefusedBoundBuffer();
    }
    if (!pipeline || pipeline_cache_filename.empty()) {
        return pipeline;
    }
    if (build_log) {
        build_log->stored = true;
    }
    serialization_thread.QueueWork([this, key, env_ = std::move(env)] {
        SerializePipeline(pipeline_cache_file, key, std::array<const GenericEnvironment*, 1>{&env_},
                          pipeline_cache_filename, CacheVersion());
    });
    QueueVulkanPipelineCacheFlush();
    return pipeline;
}

std::unique_ptr<ComputePipeline> PipelineCache::CreateComputePipeline(
    ShaderPools& pools, const ComputePipelineCacheKey& key, Shader::Environment& env,
    PipelineStatistics* statistics, bool build_in_parallel,
    std::shared_ptr<VideoCommon::PipelineLog::Build> build_log, bool* missing_layout) try {
    auto hash = key.Hash();
    if (device.HasBrokenCompute()) {
        LOG_ERROR(Render_Vulkan, "Skipping {:#016x}", hash);
        return nullptr;
    }

    LOG_DEBUG(Render_Vulkan, "{:#016x}", hash);

    const u64 emit_begin_ns = build_log ? VideoCommon::PipelineLog::NowNs() : 0;
    // Also when translation throws.
    SCOPE_EXIT {
        if (build_log && build_log->emit_ns == 0) {
            build_log->emit_ns = VideoCommon::PipelineLog::NowNs() - emit_begin_ns;
        }
    };
    Shader::Maxwell::Flow::CFG cfg{env, pools.flow_block, env.StartAddress()};

    std::optional<u64> local_layout;
    if (cfg.HasLocalMemoryAccesses()) {
        const auto high = env.LocalMemoryHighSize();
        if (!high) {
            if (missing_layout) {
                *missing_layout = true;
            } else {
                LOG_INFO(Render_Vulkan, "Compute shader {:016x} needs a live local layout",
                         key.unique_hash);
            }
            return nullptr;
        }
        local_layout = (u64{*high} << 32) | env.LocalMemorySize();
    }

    // Dump it before error.
    if (Settings::values.dump_guest_shaders) {
        env.Dump(hash, key.unique_hash);
    }

    auto program{TranslateProgram(pools.inst, pools.block, env, cfg, host_info)};
    // Compute has eight constant buffers. The Ampere lowering reads NVN2's root tables (banks
    // 24-31) from bank 17, which only the 3D engine provides.
    if (program.info.constant_buffer_mask >> Tegra::Engines::KeplerCompute::NumConstBuffers) {
        throw Shader::RuntimeError("Compute program reads constant buffer mask {:#x}",
                                   program.info.constant_buffer_mask);
    }
    VideoCommon::CheckComputeHandleBanks(program.info);
    program.info.paper_group = program.workgroup_size;
    Shader::Optimization::BuildImageReachPass(program);
    // EDEN_NX2_DUMP_CSHASH=<hex>[,...]: write the IR of those compute shaders to
    // EDEN_NX2_DUMP_DIR (default /tmp) as cs-<hash>.ir (diagnostics).
    if (const char* list = std::getenv("EDEN_NX2_DUMP_CSHASH")) {
        const std::string wanted = fmt::format("{:016x}", key.unique_hash);
        if (std::string_view{list}.find(wanted) != std::string_view::npos) {
            const char* dir = std::getenv("EDEN_NX2_DUMP_DIR");
            const std::string path = fmt::format("{}/cs-{}.ir", dir ? dir : "/tmp", wanted);
            if (std::FILE* f = std::fopen(path.c_str(), "wb")) {
                const std::string text = Shader::IR::DumpProgram(program);
                std::fwrite(text.data(), 1, text.size(), f);
                std::fprintf(f, "\n// shared_memory_size=%u workgroup=%u,%u,%u local_memory=%u\n",
                             program.shared_memory_size, program.workgroup_size[0],
                             program.workgroup_size[1], program.workgroup_size[2],
                             program.local_memory_size);
                std::fclose(f);
            }
        }
    }
    {
        // FirstWorkgroupInitPass verdict, once per shader it matches.
        if (program.info.first_wg_init) {
            static std::mutex first_wg_mutex;
            static std::unordered_set<u64> first_wg_logged;
            std::scoped_lock lock{first_wg_mutex};
            if (first_wg_logged.insert(key.unique_hash).second) {
                LOG_INFO(Render_Vulkan, "Compute shader {:016x}: first workgroup init: {}",
                         key.unique_hash, program.info.first_wg_verdict);
            }
        }
    }
    if (program.info.untracked_global_writes != 0) {
        LOG_WARNING(Render_Vulkan, "Compute shader {:016x}: {} global stores/atomics through "
                    "untracked pointers (dropped unless they hit a bound NVN storage buffer)",
                    key.unique_hash, program.info.untracked_global_writes);
    }
    NoteUntrackedShader(program.info, key.unique_hash, -1);
    const u32 max_shared_memory = device.GetMaxComputeSharedMemorySize();
    if (program.shared_memory_size > max_shared_memory) {
        // Shared memory past the host limit (32 KiB on Apple GPUs) goes to a per-workgroup slot
        // of a storage buffer (Info::shared_spill_stride); the first max_shared_memory bytes
        // stay in workgroup memory.
        // Up to 128 MiB of slots. Only larger and indirect dispatches share slots, between
        // workgroups thousands apart (an M5 Max runs a few hundred of these at once).
        constexpr u32 MAX_SPILL_BYTES = 128U << 20;
        const u32 split = max_shared_memory & ~15U;
        const u32 stride = Common::AlignUp(program.shared_memory_size - split, 16U);
        program.info.shared_spill_split = split;
        program.info.shared_spill_stride = stride;
        program.info.shared_spill_slots = (std::max)(MAX_SPILL_BYTES / stride, 1U);
        LOG_WARNING(Render_Vulkan,
                    "shared spill: {:016x} needs {} bytes > host {}; bytes {}+ live in a "
                    "storage buffer (up to {} slots of {} bytes)",
                    key.unique_hash, program.shared_memory_size, max_shared_memory, split,
                    program.info.shared_spill_slots, stride);
    }
    program.info.write_bound_check = WriteBoundCheck::Enabled();
    Shader::PointerWords pointer_words;
    const std::vector<u32> code{EmitSPIRV(profile, program, &pointer_words)};
#ifdef NX2_COH_DIAG
    NeverLoadedCheck::Look(code, program.info, key.unique_hash);
#endif
    if (program.info.atomic_subgroup_converted != 0 ||
        program.info.atomic_subgroup_rejected != 0) {
        LOG_INFO(Render_Vulkan,
                 "atomic subgroup: compute shader {:016x}: {} float atomics converted ({}), {} "
                 "rejected ({} depth, {} uniformity)",
                 key.unique_hash, program.info.atomic_subgroup_converted,
                 program.info.atomic_subgroup_variants, program.info.atomic_subgroup_rejected,
                 program.info.atomic_subgroup_rejected_depth,
                 program.info.atomic_subgroup_rejected_uniform);
    }
    if (program.info.atomic_native_f32_add != 0) {
        LOG_INFO(Render_Vulkan, "native float add: compute shader {:016x}: {} sites",
                 key.unique_hash, program.info.atomic_native_f32_add);
    }
    device.SaveShader(code);
    vk::ShaderModule spv_module{BuildShader(device, code)};
    if (build_log) {
        build_log->emit_ns = VideoCommon::PipelineLog::NowNs() - emit_begin_ns;
    }

    // Text log + .spv dump. Same split as the graphics path.
    const bool should_log = GPU::Logging::IsActive();
    const bool should_dump = Settings::values.gpu_log_shader_dumps.GetValue();
    if (should_log || should_dump) {
        const std::string shader_name = fmt::format("shader_{:016x}_compute", key.unique_hash);
        if (should_log) {
            const std::string shader_info = fmt::format("SPIR-V size: {} bytes, hash: {:016x}",
                code.size() * sizeof(u32), key.unique_hash);
            GPU::Logging::GPULogger::GetInstance().LogShaderCompilation(shader_name, shader_info);
        }
        if (should_dump) {
            GPU::Logging::DumpSpirvShader(key.unique_hash,
                                          std::span<const u32>(code.data(), code.size()));
        }
    }

    if (device.HasDebuggingToolAttached()) {
        const auto name{fmt::format("Shader {:016x}", key.unique_hash)};
        spv_module.SetObjectNameEXT(name.c_str());
    }
    Common::ThreadWorker* const thread_worker{build_in_parallel ? &workers : nullptr};
    VideoCommon::Nx2Perf::Add(VideoCommon::Nx2Perf::Counter::PipelineBuilds);
    auto unbound_slots = env.IsNativeProgram() ? env.UnboundStoragePointerSlots()
                                               : std::vector<Shader::StoragePointerSlot>{};
    // An array with one mapped slot can already have a tracked store. Filling another slot
    // can expand its write signature even when no store was counted as untracked.
    program.info.shared_native_compute = env.IsNativeProgram() && !local_layout;
    program.info.may_gain_storage_writes =
        program.info.shared_native_compute && !unbound_slots.empty() &&
        (program.info.untracked_global_stores != 0 ||
         std::ranges::any_of(program.info.storage_buffers_descriptors,
                             [](const auto& desc) { return desc.is_written; }));
    auto pipeline{std::make_unique<ComputePipeline>(
        session_stop, device, scheduler, vulkan_pipeline_cache, descriptor_pool, guest_descriptor_queue,
        descriptor_buffer_ring, thread_worker, statistics, &shader_notify, program.info,
        std::move(spv_module), key.unique_hash, std::move(build_log))};
    pipeline->pointer_words = pointer_words;
    pipeline->local_layout = local_layout;
    if (env.IsNativeProgram()) {
        pipeline->unbound_pointer_slots = std::move(unbound_slots);
        if (!pipeline->unbound_pointer_slots.empty()) {
            pipeline->check_dispatch.store(true, std::memory_order_relaxed);
        }
        pipeline->mapped_pointers = env.MappedStoragePointerKeys();
        // Once per translation (capped): the slots a native compute program left unbound, which
        // RebuildIfUnboundSlotFilled watches (a culling program missing a list slot shows here).
        constexpr u32 MaxUnboundLines = 256;
        const u32 line = pipeline->unbound_pointer_slots.empty()
                             ? 0
                             : compute_unbound_logged.fetch_add(1, std::memory_order_relaxed) + 1;
        if (line != 0 && line <= MaxUnboundLines) {
            std::string slots;
            for (const Shader::StoragePointerSlot& slot : pipeline->unbound_pointer_slots) {
                slots += ' ';
                slots += FormatPointerSlot(slot);
            }
            LOG_INFO(Render_Vulkan, "Compute {:016x}: {} pointers bound, watched unbound:{}{}",
                     key.unique_hash, pipeline->mapped_pointers.size(), slots,
                     line == MaxUnboundLines ? " (last such line this session)" : "");
        }
    }
    return pipeline;

} catch (const Shader::Exception& exception) {
    LOG_ERROR(Render_Vulkan, "{}", exception.what());
    return nullptr;
}

void PipelineCache::SerializeVulkanPipelineCache(const std::filesystem::path& filename,
                                                 const vk::PipelineCache& pipeline_cache,
                                                 u32 cache_version) try {
    // Written beside the cache and renamed over it: the emulator stopped mid-write left the cache
    // empty, and every later boot failed to read it.
    auto temporary = filename;
    temporary += ".tmp";
    std::ofstream file(temporary, std::ios::binary);
    file.exceptions(std::ifstream::failbit);
    if (!file.is_open()) {
        LOG_ERROR(Common_Filesystem, "Failed to open Vulkan driver pipeline cache file {}",
                  Common::FS::PathToUTF8String(filename));
        return;
    }
    file.write(VULKAN_CACHE_MAGIC_NUMBER.data(), VULKAN_CACHE_MAGIC_NUMBER.size())
        .write(reinterpret_cast<const char*>(&cache_version), sizeof(cache_version));

    size_t cache_size = 0;
    std::vector<char> cache_data;
    if (pipeline_cache) {
        pipeline_cache.Read(&cache_size, nullptr);
        cache_data.resize(cache_size);
        pipeline_cache.Read(&cache_size, cache_data.data());
    }
    file.write(cache_data.data(), cache_size);
    file.close();
    std::error_code error;
    std::filesystem::rename(temporary, filename, error);
    if (error) {
        LOG_ERROR(Common_Filesystem, "Failed to replace Vulkan driver pipeline cache file {}: {}",
                  Common::FS::PathToUTF8String(filename), error.message());
        std::filesystem::remove(temporary, error);
        return;
    }

    LOG_INFO(Render_Vulkan, "Vulkan driver pipelines cached at: {}",
             Common::FS::PathToUTF8String(filename));

} catch (const std::ios_base::failure& e) {
    // Only the partial file: the cache it was to replace is still good.
    LOG_ERROR(Common_Filesystem, "{}", e.what());
    auto temporary = filename;
    temporary += ".tmp";
    std::error_code error;
    std::filesystem::remove(temporary, error);
}

vk::PipelineCache PipelineCache::LoadVulkanPipelineCache(const std::filesystem::path& filename,
                                                         u32 expected_cache_version) {
    const auto create_pipeline_cache = [this](size_t data_size, const void* data) {
        VkPipelineCacheCreateInfo pipeline_cache_ci = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO,
            .pNext = nullptr,
            .flags = 0,
            .initialDataSize = data_size,
            .pInitialData = data};
        return device.GetLogical().CreatePipelineCache(pipeline_cache_ci);
    };
    try {
        std::ifstream file(filename, std::ios::binary | std::ios::ate);
        if (!file.is_open()) {
            return create_pipeline_cache(0, nullptr);
        }
        file.exceptions(std::ifstream::failbit);
        const auto end{file.tellg()};
        file.seekg(0, std::ios::beg);

        std::array<char, 8> magic_number;
        u32 cache_version;
        // A file cut short (the emulator stopped while writing it) would throw from the reads
        // below, and macOS's libc++ throws an ios_base::failure the handler doesn't match.
        if (static_cast<size_t>(end) < magic_number.size() + sizeof(cache_version)) {
            file.close();
            LOG_ERROR(Common_Filesystem, "Truncated Vulkan driver pipeline cache file, deleting it");
            Common::FS::RemoveFile(filename);
            return create_pipeline_cache(0, nullptr);
        }
        file.read(magic_number.data(), magic_number.size())
            .read(reinterpret_cast<char*>(&cache_version), sizeof(cache_version));
        if (magic_number != VULKAN_CACHE_MAGIC_NUMBER || cache_version != expected_cache_version) {
            file.close();
            if (Common::FS::RemoveFile(filename)) {
                if (magic_number != VULKAN_CACHE_MAGIC_NUMBER) {
                    LOG_ERROR(Common_Filesystem, "Invalid Vulkan driver pipeline cache file");
                }
                if (cache_version != expected_cache_version) {
                    LOG_INFO(Common_Filesystem, "Deleting old Vulkan driver pipeline cache");
                }
            } else {
                LOG_ERROR(Common_Filesystem,
                          "Invalid Vulkan pipeline cache file and failed to delete it in \"{}\"",
                          Common::FS::PathToUTF8String(filename));
            }
            return create_pipeline_cache(0, nullptr);
        }

        static constexpr size_t header_size = magic_number.size() + sizeof(cache_version);
        const size_t cache_size = static_cast<size_t>(end) - header_size;
        std::vector<char> cache_data(cache_size);
        file.read(cache_data.data(), cache_size);

        LOG_INFO(Render_Vulkan,
                 "Loaded Vulkan driver pipeline cache: ", Common::FS::PathToUTF8String(filename));

        return create_pipeline_cache(cache_size, cache_data.data());

    } catch (const std::ios_base::failure& e) {
        LOG_ERROR(Common_Filesystem, "{}", e.what());
        if (!Common::FS::RemoveFile(filename)) {
            LOG_ERROR(Common_Filesystem, "Failed to delete Vulkan driver pipeline cache file {}",
                      Common::FS::PathToUTF8String(filename));
        }

        return create_pipeline_cache(0, nullptr);
    }
}

} // namespace Vulkan
