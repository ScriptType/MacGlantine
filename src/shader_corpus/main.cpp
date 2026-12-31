// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// glantine-shader-corpus: runs the shader recompiler over guest shaders offline, without the
// emulator, and prints one JSON line per shader.
//
// Inputs (files or directories, searched recursively):
//   - pipeline caches (<title id>/vulkan.bin, "yuzucach" magic): the Maxwell code the emulator
//     translated, with the environment it read (texture types, cbuf values, header). For native
//     programs this is the code the lowering produced when the cache was written.
//   - native program dumps (EDEN_NX2_SHADER_DUMP=<dir>: <key>-<cs|gfx>-<address>.bin): the raw
//     guest Ampere instructions, lowered again here with the lowering in this tree.
//
// Phases per shader: lower (native dumps only), translate (Maxwell frontend and IR passes),
// spirv (--spirv: the SPIR-V backend with a KosmicKrisp profile). Every pipeline runs in a
// forked child, so a crash or hang is reported against the shader being processed.

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cerrno>
#include <csignal>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <optional>
#include <set>
#include <random>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <vector>

#include <poll.h>
#include <sys/wait.h>
#include <unistd.h>

#include <fmt/format.h>

#include "common/cityhash.h"
#include "common/common_types.h"
#include "shader_recompiler/write_bound.h"
#include "video_core/renderer_vulkan/nx2_never_loaded_check.h"
#include "shader_recompiler/write_reach.h"
#include "shader_recompiler/backend/bindings.h"
#ifdef CORPUS_HAS_NVN_STORAGE_DESCRIPTOR
#include "shader_recompiler/backend/nvn_storage_descriptor.h"
#endif
#include "shader_recompiler/backend/spirv/emit_spirv.h"
#include "shader_recompiler/environment.h"
#include "shader_recompiler/exception.h"
#include "shader_recompiler/frontend/ampere/lower_to_maxwell.h"
#include "shader_recompiler/frontend/ampere/program_address_map.h"
#include "shader_recompiler/frontend/ir/basic_block.h"
#include "shader_recompiler/frontend/ir/program.h"
#include "shader_recompiler/frontend/maxwell/control_flow.h"
#include "shader_recompiler/frontend/maxwell/translate_program.h"
#include "shader_recompiler/host_translate_info.h"
#include "shader_recompiler/ir_opt/passes.h"
#include "shader_recompiler/object_pool.h"
#include "shader_recompiler/profile.h"
#include "shader_recompiler/runtime_info.h"
#include "video_core/renderer_vulkan/fixed_pipeline_state.h"
#include "video_core/surface.h"

namespace fs = std::filesystem;
using Maxwell = Tegra::Engines::Maxwell3D::Regs;

namespace {

constexpr std::array<char, 8> CacheMagic{'y', 'u', 'z', 'u', 'c', 'a', 'c', 'h'};
constexpr u32 CacheVersion = CORPUS_CACHE_VERSION;
// Cache formats this tool reads: 21 adds the storage pointer classifications; 22 to 24 only
// invalidate old translations (the record layout is that of 21). Newer versions of this tree are
// read as 21: a layout change shows up as corrupt or truncated records in the log.
constexpr u32 OldestCacheVersion = 20;
constexpr u32 NewestCacheVersion = (std::max)(21U, CacheVersion);
constexpr size_t HeaderWords = sizeof(Shader::ProgramHeader) / sizeof(u64);
constexpr size_t MaxShaderProgram = 6;

// The pipeline keys as the cache stores them (vk_graphics_pipeline.h, vk_pipeline_cache.h).
struct GraphicsKey {
    std::array<u64, MaxShaderProgram> unique_hashes;
    Vulkan::FixedPipelineState state;
};
struct ComputeKey {
    u64 unique_hash;
    u32 shared_memory_size;
    std::array<u32, 3> workgroup_size;
};

// ---------------------------------------------------------------------------------------------
// JSON output

std::string Quote(std::string_view text) {
    std::string out{"\""};
    for (const char c : text) {
        switch (c) {
        case '"': out += "\\\""; break;
        case '\\': out += "\\\\"; break;
        case '\n': out += "\\n"; break;
        case '\t': out += "\\t"; break;
        default:
            if (static_cast<unsigned char>(c) < 0x20) {
                out += fmt::format("\\u{:04x}", static_cast<unsigned char>(c));
            } else {
                out += c;
            }
        }
    }
    return out + '"';
}

// Ordered fields of one JSON object; values are already encoded.
struct Json {
    std::vector<std::pair<std::string, std::string>> fields;

    Json& Str(std::string_view key, std::string_view value) {
        return Raw(key, Quote(value));
    }
    Json& Num(std::string_view key, u64 value) {
        return Raw(key, std::to_string(value));
    }
    Json& Raw(std::string_view key, std::string value) {
        for (auto& [name, existing] : fields) {
            if (name == key) {
                existing = std::move(value);
                return *this;
            }
        }
        fields.emplace_back(key, std::move(value));
        return *this;
    }
    std::string Text() const {
        std::string out{"{"};
        for (const auto& [name, value] : fields) {
            if (out.size() > 1) out += ',';
            out += Quote(name) + ':' + value;
        }
        return out + '}';
    }
};

std::string Hex16(u64 value) {
    return fmt::format("{:016x}", value);
}

std::string_view StageName(Shader::Stage stage) {
    switch (stage) {
    case Shader::Stage::VertexA: return "vertex_a";
    case Shader::Stage::VertexB: return "vertex";
    case Shader::Stage::TessellationControl: return "tess_control";
    case Shader::Stage::TessellationEval: return "tess_eval";
    case Shader::Stage::Geometry: return "geometry";
    case Shader::Stage::Fragment: return "fragment";
    case Shader::Stage::Compute: return "compute";
    case Shader::Stage::Task: return "task";
    case Shader::Stage::Mesh: return "mesh";
    }
    return "unknown";
}

// The stage token kosmicomp reads from a file name.
std::string_view SpirvStageToken(Shader::Stage stage) {
    switch (stage) {
    case Shader::Stage::VertexA:
    case Shader::Stage::VertexB: return "vert";
    case Shader::Stage::TessellationControl: return "tesc";
    case Shader::Stage::TessellationEval: return "tese";
    case Shader::Stage::Geometry: return "geom";
    case Shader::Stage::Fragment: return "frag";
    case Shader::Stage::Compute: return "comp";
    case Shader::Stage::Task: return "task";
    case Shader::Stage::Mesh: return "mesh";
    }
    return "unknown";
}

// ---------------------------------------------------------------------------------------------
// Environment read from a pipeline cache (the format of VideoCommon::FileEnvironment). Reads it
// has no answer for are answered with defaults and counted, instead of thrown: a program lowered
// again may read a little differently from the one the cache recorded.

class CorpusEnvironment final : public Shader::Environment {
public:
    bool Deserialize(std::istream& file, u32 version) {
        u64 code_size{}, num_texture_types{}, num_texture_pixel_formats{}, num_cbuf_values{},
            num_storage_pointer_types{}, num_cbuf_replacements{};
        Read(file, code_size);
        Read(file, num_texture_types);
        Read(file, num_texture_pixel_formats);
        Read(file, num_cbuf_values);
        if (version >= 21) Read(file, num_storage_pointer_types);
        Read(file, num_cbuf_replacements);
        Read(file, local_memory_size);
        Read(file, texture_bound);
        Read(file, start_address);
        Read(file, read_lowest);
        Read(file, read_highest);
        Read(file, viewport_transform_state);
        Read(file, stage);
        constexpr u64 limit = 64ULL << 20;
        if (!file || code_size > limit || num_texture_types > limit || num_cbuf_values > limit ||
            num_texture_pixel_formats > limit || num_cbuf_replacements > limit ||
            num_storage_pointer_types > limit ||
            static_cast<u32>(stage) > static_cast<u32>(Shader::Stage::Mesh)) {
            return false;
        }
        code.resize((code_size + sizeof(u64) - 1) / sizeof(u64));
        file.read(reinterpret_cast<char*>(code.data()), static_cast<std::streamsize>(code_size));
        for (u64 i = 0; i < num_texture_types; ++i) {
            u32 key{};
            Shader::TextureType type{};
            Read(file, key);
            Read(file, type);
            texture_types.emplace(key, type);
        }
        for (u64 i = 0; i < num_texture_pixel_formats; ++i) {
            u32 key{};
            Shader::TexturePixelFormat format{};
            Read(file, key);
            Read(file, format);
            texture_pixel_formats.emplace(key, format);
        }
        for (u64 i = 0; i < num_cbuf_values; ++i) {
            u64 key{};
            u32 value{};
            Read(file, key);
            Read(file, value);
            cbuf_values.emplace(key, value);
        }
        for (u64 i = 0; i < num_storage_pointer_types; ++i) {
            u64 key{};
            u8 value{};
            Read(file, key);
            Read(file, value);
            storage_pointer_types.emplace(key, value);
        }
        for (u64 i = 0; i < num_cbuf_replacements; ++i) {
            u64 key{};
            Shader::ReplaceConstant value{};
            Read(file, key);
            Read(file, value);
            cbuf_replacements.emplace(key, value);
        }
        if (stage == Shader::Stage::Compute) {
            Read(file, workgroup_size);
            Read(file, shared_memory_size);
        } else {
            Read(file, sph);
            if (stage == Shader::Stage::Geometry) {
                Read(file, gp_passthrough_mask);
            }
            if (stage == Shader::Stage::Task || stage == Shader::Stage::Mesh) {
                Read(file, mesh_registers);
                Read(file, mesh_primitive_header);
            }
        }
        is_proprietary_driver = texture_bound == 2 || IsNative();
        return static_cast<bool>(file);
    }

    bool IsNative() const {
        return Shader::Ampere::HasNativeAddressMap(code);
    }

    std::optional<u32> RecordedWord(u32 index, u32 offset) const {
        const auto it = cbuf_values.find((static_cast<u64>(index) << 32) | offset);
        return it == cbuf_values.end() ? std::nullopt : std::optional{it->second};
    }

    // CityHash64 of the code after the program header: what a native program lowers to,
    // whatever header its pipeline had.
    u64 BodyHash() const {
        if (code.size() <= HeaderWords) return 0;
        return Common::CityHash64(reinterpret_cast<const char*>(code.data() + HeaderWords),
                                  (code.size() - HeaderWords) * sizeof(u64));
    }

    // Replaces the code after the header with a fresh lowering.
    void ReplaceBody(std::span<const u64> body, u32 required_texture_buffer) {
        code.resize(HeaderWords);
        code.insert(code.end(), body.begin(), body.end());
        read_lowest = 0;
        read_highest = static_cast<u32>((code.size() - 1) * sizeof(u64));
        if (required_texture_buffer != ~0U) {
            texture_bound = required_texture_buffer;
        }
        is_proprietary_driver = true;
    }

    // A native compute program with no cached environment: its header and dispatch state
    // are unknown, so these are guesses.
    void MakeSyntheticCompute(std::span<const u64> body, u32 required_texture_buffer) {
        stage = Shader::Stage::Compute;
        start_address = sizeof(Shader::ProgramHeader);
        workgroup_size = {64, 1, 1};
        shared_memory_size = 48 * 1024;
        local_memory_size = 0x1000;
        texture_bound = 1;
        code.assign(HeaderWords, 0);
        ReplaceBody(body, required_texture_buffer);
    }

    u64 ReadInstruction(u32 address) override {
        if (address < read_lowest || address > read_highest) {
            throw Shader::LogicError("Out of bounds address {}", address);
        }
        return code[(address - read_lowest) / sizeof(u64)];
    }

    u32 TranslateProgramAddress(u32 address) const override {
        if (const auto translated = Shader::Ampere::NativeProgramAddress(code, address)) {
            return *translated;
        }
        if (IsNative()) {
            throw Shader::RuntimeError("Invalid cached native indirect branch address {:#x}",
                                       address);
        }
        return address;
    }

    // Environment queries trees after the upstream shader compiler merge have (detected in
    // CMakeLists.txt, so one source builds against trees before and after it).
#ifdef CORPUS_ENV_IS_NATIVE_PROGRAM
    bool IsNativeProgram() const override {
        return IsNative();
    }
#endif
#ifdef CORPUS_ENV_HAS_NATIVE_INSTRUCTIONS
    bool HasNativeInstructions() const override {
        return IsNative();
    }
#endif
#ifdef CORPUS_ENV_IS_CBUF_STORAGE_BUFFER_POINTER
    bool IsCbufStorageBufferPointer(u32 index, u32 offset) override {
        const u64 key = (static_cast<u64>(index) << 32) | offset;
        if (const auto it = storage_pointer_types.find(key); it != storage_pointer_types.end()) {
            return it->second != 0;
        }
        // Not recorded (caches before version 21, native dumps). The emulator asks whether the
        // value is a mapped GPU address; guess from the cbuf values the cache recorded.
        ++pointer_guesses;
        const auto low = cbuf_values.find(key);
        const auto high = cbuf_values.find(key + 4);
        if (low == cbuf_values.end() || high == cbuf_values.end()) return true;
        const u64 address = low->second | (static_cast<u64>(high->second) << 32);
        return address >= (1ULL << 20) && address < (1ULL << 40);
    }
    // An entry of a pointer table, as the emulator answered it (MakeIndirectCbufKey in
    // shader_environment.cpp): taken for a pointer, an unmapped one would add a storage buffer.
    bool IsCbufIndirectStorageBufferPointer(u32 index, u32 offset, u32 indirect) override {
        const u64 key = (u64{1} << 63) | (static_cast<u64>(indirect & 0x3fffff) << 40) |
                        (static_cast<u64>(index) << 32) | offset;
        if (const auto it = storage_pointer_types.find(key); it != storage_pointer_types.end()) {
            return it->second != 0;
        }
        ++pointer_guesses;
        return true;
    }
#endif

    u32 ReadCbufValue(u32 cbuf_index, u32 cbuf_offset) override {
        const auto it = cbuf_values.find((static_cast<u64>(cbuf_index) << 32) | cbuf_offset);
        if (it == cbuf_values.end()) {
            ++misses;
            return 0;
        }
        return it->second;
    }

    Shader::TextureType ReadTextureType(u32 handle) override {
        const auto it = texture_types.find(handle);
        if (it == texture_types.end()) {
            ++misses;
            return Shader::TextureType::Color2D;
        }
        return it->second;
    }

    Shader::TexturePixelFormat ReadTexturePixelFormat(u32 handle) override {
        const auto it = texture_pixel_formats.find(handle);
        if (it == texture_pixel_formats.end()) {
            ++misses;
            return Shader::TexturePixelFormat::A8B8G8R8_UNORM;
        }
        return it->second;
    }

    bool IsTexturePixelFormatInteger(u32 handle) override {
        return VideoCore::Surface::IsPixelFormatInteger(
            static_cast<VideoCore::Surface::PixelFormat>(ReadTexturePixelFormat(handle)));
    }

    u32 ReadViewportTransformState() override {
        return viewport_transform_state;
    }
    u32 TextureBoundBuffer() const override {
        return texture_bound;
    }
    u32 LocalMemorySize() const override {
        return local_memory_size;
    }
    u32 SharedMemorySize() const override {
        return shared_memory_size;
    }
    std::array<u32, 3> WorkgroupSize() const override {
        return workgroup_size;
    }
    bool HasHLEMacroState() const override {
        return false;
    }
    std::optional<Shader::ReplaceConstant> GetReplaceConstBuffer(u32 bank, u32 offset) override {
        const auto it = cbuf_replacements.find((static_cast<u64>(bank) << 32) | offset);
        if (it == cbuf_replacements.end()) return std::nullopt;
        return it->second;
    }
    void Dump(u64, u64) override {}

    // What the cache recorded about a storage pointer word, without counting a miss or a guess:
    // the emulator's answer (mapped or not) and the 64-bit value at that cbuf offset.
    std::optional<bool> RecordedPointerType(u32 index, u32 offset) const {
        const auto it = storage_pointer_types.find((static_cast<u64>(index) << 32) | offset);
        if (it == storage_pointer_types.end()) return std::nullopt;
        return it->second != 0;
    }
    std::optional<u64> RecordedPointerValue(u32 index, u32 offset) const {
        const u64 key = (static_cast<u64>(index) << 32) | offset;
        const auto low = cbuf_values.find(key);
        const auto high = cbuf_values.find(key + 4);
        if (low == cbuf_values.end() || high == cbuf_values.end()) return std::nullopt;
        return low->second | (static_cast<u64>(high->second) << 32);
    }

    std::vector<u64> code;
    u32 misses{};
    u32 pointer_guesses{};

private:
    template <typename T>
    static void Read(std::istream& file, T& value) {
        file.read(reinterpret_cast<char*>(&value), sizeof(value));
    }

    u32 local_memory_size{};
    u32 texture_bound{};
    u32 read_lowest{};
    u32 read_highest{};
    u32 viewport_transform_state{};
    u32 shared_memory_size{};
    std::array<u32, 3> workgroup_size{};
    std::unordered_map<u32, Shader::TextureType> texture_types;
    std::unordered_map<u32, Shader::TexturePixelFormat> texture_pixel_formats;
    std::unordered_map<u64, u32> cbuf_values;
    std::unordered_map<u64, u8> storage_pointer_types;
    std::unordered_map<u64, Shader::ReplaceConstant> cbuf_replacements;
};

// ---------------------------------------------------------------------------------------------
// Host description: KosmicKrisp on Apple Silicon (kk_physical_device.c), as PipelineCache
// builds it from the device. Fixed here; the tool does not open a Vulkan device.

Shader::Profile KosmicKrispProfile() {
    const u32 subgroup_stages = (1u << static_cast<u32>(Shader::Stage::Compute)) |
                                (1u << static_cast<u32>(Shader::Stage::Fragment)) |
                                (1u << static_cast<u32>(Shader::Stage::Task)) |
                                (1u << static_cast<u32>(Shader::Stage::Mesh));
    return Shader::Profile{
        .supported_spirv = 0x00010600,
        .unified_descriptor_binding = true,
        .support_descriptor_aliasing = true,
        .support_int8 = true,
        .support_uniform_and_storage_buffer_8bit = true,
        .support_storage_buffer_8bit = true,
        .support_int16 = true,
        .support_uniform_and_storage_buffer_16bit = true,
        .support_storage_buffer_16bit = true,
        .support_int64 = true,
        .support_vertex_instance_id = false,
        .support_float_controls = true,
        .support_separate_denorm_behavior = false,
        .support_separate_rounding_mode = false,
        .support_fp16_denorm_preserve = false,
        .support_fp32_denorm_preserve = false,
        .support_fp16_denorm_flush = false,
        .support_fp32_denorm_flush = false,
        .support_fp16_signed_zero_nan_preserve = true,
        .support_fp32_signed_zero_nan_preserve = true,
        .support_fp64_signed_zero_nan_preserve = false,
        .support_explicit_workgroup_layout = true,
        .support_workgroup_layout_8bit_access = true,
        .support_workgroup_layout_16bit_access = true,
        .support_shader_quad_control = false,
        .support_quad_shuffles = true,
        .support_vote = true,
        .support_shuffle_relative = true,
        .supported_subgroup_stages = subgroup_stages,
        .support_viewport_index_layer_non_geometry = true,
        .support_viewport_mask = false,
        .support_typeless_image_loads = true,
        .support_demote_to_helper_invocation = true,
        .support_int64_atomics = false,
        .support_shared_int64_atomics = false,
        .support_derivative_control = true,
        .support_geometry_shader_passthrough = false,
        .support_native_ndc = true,
        .support_scaled_attributes = true,
        .support_multi_viewport = true,
        .support_geometry_streams = false,
        .support_sampled_image_array_nonuniform_indexing = true,
        .support_storage_image_array_nonuniform_indexing = true,
        .support_uniform_texel_buffer_array_nonuniform_indexing = true,
        .support_storage_texel_buffer_array_nonuniform_indexing = true,
        .warp_size_potentially_larger_than_guest = false,
        .lower_left_origin_mode = false,
        .need_declared_frag_colors = false,
        .need_gather_subpixel_offset = false,
        .has_broken_spirv_clamp = false,
        .has_broken_spirv_position_input = false,
        .has_broken_unsigned_image_offsets = false,
        .has_broken_signed_operations = false,
        .has_broken_fp16_float_controls = false,
        .has_broken_fp32_denorm_flush = false,
        .ignore_nan_fp_comparisons = false,
        .has_broken_spirv_subgroup_mask_vector_extract_dynamic = false,
        .has_broken_spirv_subgroup_shuffle = false,
        .max_subgroup_size = 32,
        .has_broken_robust = false,
        .min_ssbo_alignment = 16,
        .max_user_clip_distances = 8,
    };
}

Shader::HostTranslateInfo KosmicKrispHostInfo() {
    constexpr u32 descriptors = 1u << 20;
    Shader::HostTranslateInfo info{
        .min_ssbo_alignment = 16,
        .max_per_stage_descriptor_sampled_images = descriptors,
        .max_per_stage_resources = ~0u,
        .max_per_stage_descriptor_samplers = descriptors,
        .max_descriptor_set_samplers = descriptors,
        .max_descriptor_set_uniform_buffers = descriptors,
        .max_descriptor_set_uniform_buffers_dynamic = 32,
        .max_descriptor_set_storage_buffers = descriptors,
        .max_descriptor_set_storage_buffers_dynamic = 32,
        .max_descriptor_set_sampled_images = descriptors,
        .max_descriptor_set_storage_images = descriptors,
        .max_descriptor_set_input_attachements = descriptors,
        .support_narrow_storage = true,
        .support_float64 = false,
        .support_float16 = true,
        .support_int64 = true,
        .needs_demote_reorder = false,
        .support_snorm_render_buffer = true,
        .support_viewport_index_layer = true,
        .support_viewport_mask = false,
        .support_geometry_shader_passthrough = false,
        .support_conditional_barrier = false,
        .single_lane_geometry_subgroups = true,
    };
    info.ApplyDescriptorLimitPolicy();
    return info;
}

// Apple GPUs: 32 KiB of threadgroup memory; larger requests spill (vk_pipeline_cache.cpp).
constexpr u32 MaxComputeSharedMemory = 32 * 1024;

// ---------------------------------------------------------------------------------------------
// Runtime info from a graphics pipeline key, as MakeShaderTranslationKey and MakeRuntimeInfo in
// vk_pipeline_cache.cpp build it (without transform feedback, which KosmicKrisp lacks, and
// with float color outputs).

Shader::InputTopology InputTopology(Maxwell::PrimitiveTopology topology) {
    switch (topology) {
    case Maxwell::PrimitiveTopology::Points:
        return Shader::InputTopology::Points;
    case Maxwell::PrimitiveTopology::Lines:
    case Maxwell::PrimitiveTopology::LineLoop:
    case Maxwell::PrimitiveTopology::LineStrip:
        return Shader::InputTopology::Lines;
    case Maxwell::PrimitiveTopology::LinesAdjacency:
    case Maxwell::PrimitiveTopology::LineStripAdjacency:
        return Shader::InputTopology::LinesAdjacency;
    case Maxwell::PrimitiveTopology::TrianglesAdjacency:
    case Maxwell::PrimitiveTopology::TriangleStripAdjacency:
        return Shader::InputTopology::TrianglesAdjacency;
    default:
        return Shader::InputTopology::Triangles;
    }
}

Shader::OutputTopology OutputTopology(Maxwell::PrimitiveTopology topology) {
    switch (topology) {
    case Maxwell::PrimitiveTopology::Points:
        return Shader::OutputTopology::PointList;
    case Maxwell::PrimitiveTopology::LineStrip:
        return Shader::OutputTopology::LineStrip;
    default:
        return Shader::OutputTopology::TriangleStrip;
    }
}

Shader::CompareFunction CompareFunction(u32 packed) {
    // FixedPipelineState::UnpackComparisonOp: packed + 1 is the D3D comparison op.
    switch (static_cast<Maxwell::ComparisonOp>(packed + 1)) {
    case Maxwell::ComparisonOp::Never_D3D: return Shader::CompareFunction::Never;
    case Maxwell::ComparisonOp::Less_D3D: return Shader::CompareFunction::Less;
    case Maxwell::ComparisonOp::Equal_D3D: return Shader::CompareFunction::Equal;
    case Maxwell::ComparisonOp::LessEqual_D3D: return Shader::CompareFunction::LessThanEqual;
    case Maxwell::ComparisonOp::Greater_D3D: return Shader::CompareFunction::Greater;
    case Maxwell::ComparisonOp::NotEqual_D3D: return Shader::CompareFunction::NotEqual;
    case Maxwell::ComparisonOp::GreaterEqual_D3D: return Shader::CompareFunction::GreaterThanEqual;
    default: return Shader::CompareFunction::Always;
    }
}

Shader::AttributeType GenericInputType(const Vulkan::FixedPipelineState& state, size_t index) {
    if (state.dynamic_vertex_input) {
        switch (state.DynamicAttributeType(index)) {
        case 1: return Shader::AttributeType::Float;
        case 2: return Shader::AttributeType::SignedInt;
        case 3: return Shader::AttributeType::UnsignedInt;
        default: return Shader::AttributeType::Disabled;
        }
    }
    const auto& attribute = state.attributes[index];
    if (attribute.enabled == 0) return Shader::AttributeType::Disabled;
    switch (attribute.Type()) {
    case Maxwell::VertexAttribute::Type::SInt: return Shader::AttributeType::SignedInt;
    case Maxwell::VertexAttribute::Type::UInt: return Shader::AttributeType::UnsignedInt;
    case Maxwell::VertexAttribute::Type::UScaled: return Shader::AttributeType::UnsignedScaled;
    case Maxwell::VertexAttribute::Type::SScaled: return Shader::AttributeType::SignedScaled;
    default: return Shader::AttributeType::Float;
    }
}

// ---------------------------------------------------------------------------------------------
// Storage warnings: accesses that translate fine but read or write an empty buffer at run time.
// global_memory_to_storage_buffer_pass.cpp rebases an access onto a storage buffer when it can
// trace its address to a cbuf pointer. Whatever it cannot trace stays a global access, and the
// backend routes that at run time (spirv_emit_context.cpp DefineGlobalMemoryFunctions) to the
// bound NVN buffer holding the address, or to the nearest native candidate pointer: with no
// such buffer a load reads 0 and a store or atomic is dropped. A buffer it did bind can come from
// a cbuf word that holds no address (a small offset such as 0x30): the emulator then binds
// nothing (NULL_BINDING) and every access is lost the same way.

enum class AccessKind { Load, Store, Atomic };

std::optional<AccessKind> GlobalAccess(std::string_view name) {
    if (name.starts_with("LoadGlobal")) return AccessKind::Load;
    if (name.starts_with("WriteGlobal")) return AccessKind::Store;
    if (name.starts_with("GlobalAtomic")) return AccessKind::Atomic;
    return std::nullopt;
}

std::optional<AccessKind> StorageAccess(std::string_view name) {
    if (name.starts_with("LoadStorage")) return AccessKind::Load;
    if (name.starts_with("WriteStorage")) return AccessKind::Store;
    if (name.starts_with("StorageAtomic")) return AccessKind::Atomic;
    return std::nullopt;
}

std::string_view AccessName(AccessKind kind) {
    switch (kind) {
    case AccessKind::Load: return "load";
    case AccessKind::Store: return "store";
    case AccessKind::Atomic: return "atomic";
    }
    return "?";
}

// Where an untracked address comes from: "memory" when it depends on a loaded value (a pointer
// read from a buffer, which no cbuf tracking can follow), "cbuf" when it reads constant buffer
// words the pass failed to pair into a pointer, otherwise "computed".
std::string_view AddressSource(const Shader::IR::Value& address) {
    std::vector<const Shader::IR::Inst*> pending;
    std::set<const Shader::IR::Inst*> visited;
    const auto push = [&](const Shader::IR::Value& value) {
        if (!value.IsImmediate() && visited.size() < 512 &&
            visited.insert(value.InstRecursive()).second) {
            pending.push_back(value.InstRecursive());
        }
    };
    push(address);
    bool cbuf{};
    while (!pending.empty()) {
        const Shader::IR::Inst* const inst = pending.back();
        pending.pop_back();
        const std::string_view name = Shader::IR::NameOf(inst->GetOpcode());
        if (name.starts_with("Load") || name.find("Atomic") != std::string_view::npos) {
            return "memory";
        }
        if (name.starts_with("GetCbuf")) {
            cbuf = true;
            continue;
        }
        for (size_t arg = 0; arg < inst->NumArgs(); ++arg) push(inst->Arg(arg));
    }
    return cbuf ? "cbuf" : "computed";
}

// Storage buffers the backend's global fallback can route an untracked address to.
size_t RoutableBuffers(const Shader::Info& info) {
#ifdef CORPUS_INFO_NATIVE_GLOBAL_BOUNDS
    if (info.native_global_bounds) return info.storage_buffers_descriptors.size();
#endif
#ifdef CORPUS_HAS_NVN_STORAGE_DESCRIPTOR
    return static_cast<size_t>(std::ranges::count_if(
        info.storage_buffers_descriptors, [&](const Shader::StorageBufferDescriptor& descriptor) {
            return Shader::Backend::UsesNvnStorageDescriptor(info, descriptor);
        }));
#else
    return info.storage_buffers_descriptors.size();
#endif
}

#ifdef CORPUS_DESC_STATIC_SIZE
// A WriteBoundOp program (shader_info.h) in postfix.
std::string BoundText(const std::vector<u32>& program_words) {
    using Op = Shader::WriteBoundOp;
    std::string text;
    const auto& code = program_words;
    for (size_t pc = 0; pc < code.size();) {
        const auto op = static_cast<Op>(code[pc++]);
        const auto next = [&] { return pc < code.size() ? code[pc++] : 0U; };
        if (!text.empty()) text += ' ';
        switch (op) {
        case Op::Const: text += fmt::format("{:#x}", next()); break;
        case Op::Cbuf: { const u32 i = next(); text += fmt::format("c{}[{:#x}]", i, next()); break; }
        case Op::Base: { const u32 i = next(); text += fmt::format("base(c{}[{:#x}])", i, next()); break; }
        case Op::Grid: text += fmt::format("grid{}", next()); break;
        case Op::Range: text += fmt::format("[0,{:#x}]", next()); break;
        case Op::Unknown: text += '?'; break;
        case Op::Add: text += '+'; break;
        case Op::Sub: text += '-'; break;
        case Op::Mul: text += '*'; break;
        case Op::Shl: text += fmt::format("<<{}", next()); break;
        case Op::Shr: text += fmt::format(">>{}", next()); break;
        case Op::And: text += '&'; break;
        case Op::Or: text += '|'; break;
        case Op::Xor: text += '^'; break;
        case Op::UMin: text += "umin"; break;
        case Op::UMax: text += "umax"; break;
        case Op::Hull: text += "hull"; break;
        case Op::Bfe: { const u32 o = next(); text += fmt::format("bfe{},{}", o, next()); break; }
        case Op::Bfi: { const u32 o = next(); text += fmt::format("bfi{},{}", o, next()); break; }
        case Op::Clamp: text += next() != 0 ? "clamp<" : "clamp<="; break;
        case Op::End: { const u32 imm = next(); text += fmt::format("end{:+}+{}", static_cast<s32>(imm), next()); break; }
        case Op::Vertex: text += "vertex"; break;
        case Op::Instance: text += "instance"; break;
        case Op::Behind: { const u32 i = next(), o = next(); text += fmt::format("(*c{}[{:#x}])[{:#x}]", i, o, next()); break; }
        case Op::Record: text += fmt::format("record[{:#x}]", next()); break;
        default: text += "??"; break;
        }
    }
    return text;
}

// Why a buffer has no bound (WRITE_BOUND_REJECT_*): the first opcode the bound could not cross.
std::string RejectText(u32 reject) {
    switch (reject) {
    case Shader::WRITE_BOUND_REJECT_CANDIDATES: return "runtime-candidates";
    case Shader::WRITE_BOUND_REJECT_LOADED: return "loaded-pointer";
    case Shader::WRITE_BOUND_REJECT_UNTRACKED: return "untracked-stores";
    case Shader::WRITE_BOUND_REJECT_STAGE: return "stage";
    case Shader::WRITE_BOUND_REJECT_SIZE: return "size";
    case Shader::WRITE_BOUND_REJECT_IMMEDIATE: return "immediate";
    case Shader::WRITE_BOUND_REJECT_LOOP: return "loop";
    default: break;
    }
    return reject < Shader::WRITE_BOUND_REJECT_SPECIAL
               ? std::string{Shader::IR::NameOf(static_cast<Shader::IR::Opcode>(reject - 1))}
               : std::string{"?"};
}

#endif

// Appends the storage warnings of a translated program to `record` ("warnings", an array of
// objects, and "warning_count"); nothing when there are none.
// Texture handles (OoT light tables): descriptors and elements, those computed by a
// handle program, and those whose handle word is a storage buffer's address word (the
// emulator's HandleIsStoragePointer: such a handle binds the null view), with how many of the
// latter sample with depth comparison (shadow maps).
void AddTextureHandleStats(Json& record, const Shader::IR::Program& program) {
    const Shader::Info& info = program.info;
    u32 descs = 0, elements = 0, prog_descs = 0, ptr_descs = 0, ptr_elements = 0, ptr_depth = 0;
    u32 max_count = 0, tables = 0, table_depth = 0;
    for (const auto& desc : info.texture_descriptors) {
        ++descs;
        elements += desc.count;
        max_count = std::max(max_count, desc.count);
        if (desc.handle_program != ~0U) {
            ++prog_descs;
        }
        u32 ptr_here = 0;
        if (desc.handle_program == ~0U && !desc.has_secondary) {
            for (u32 index = 0; index < desc.count; ++index) {
                const u32 offset = desc.cbuf_offset + (index << desc.size_shift);
                const bool is_ptr = std::ranges::any_of(
                    info.storage_buffers_descriptors, [&](const auto& storage) {
                        return storage.cbuf_index == desc.cbuf_index &&
                               offset >= storage.cbuf_offset &&
                               offset - storage.cbuf_offset < sizeof(u64);
                    });
                ptr_here += is_ptr ? 1 : 0;
            }
        }
        if (ptr_here == 0 && desc.handle_is_pointer_word) {
            // Light tables: a pointer word no storage buffer binds binds null too.
            ptr_here = desc.count;
        }
        if (ptr_here != 0) {
            ++ptr_descs;
            ptr_elements += ptr_here;
            ptr_depth += desc.is_depth ? 1 : 0;
        }
        if (desc.handle_program != ~0U && desc.count > 1) {
            ++tables;
            table_depth += desc.is_depth ? 1 : 0;
        }
    }
    if (descs == 0) return;
    // The table fields only when there are tables (light tables): records without them
    // stay as before.
    std::string table_fields;
    if (tables != 0 || info.binds_unmapped_pointer_word) {
        table_fields = fmt::format(R"(,"tables":{},"table_depth":{},"unmapped_ptr":{})", tables,
                                   table_depth, info.binds_unmapped_pointer_word ? 1 : 0);
    }
    record.Raw("tex", fmt::format(R"({{"descs":{},"elements":{},"max_count":{},"handle_programs":{},)"
                                  R"("prog_descs":{},"ptr_descs":{},"ptr_elements":{},"ptr_depth":{}{}}})",
                                  descs, elements, max_count, info.handle_programs.size(),
                                  prog_descs, ptr_descs, ptr_elements, ptr_depth, table_fields));
}

void AddStorageWarnings(Json& record, const Shader::IR::Program& program,
                        const CorpusEnvironment& env) {
    const Shader::Info& info = program.info;
    std::vector<std::string> warnings;
    // Bound buffers whose pointer word is not a usable address, by binding index.
    std::map<u32, std::string> bad_pointers;
    for (size_t binding = 0; binding < info.storage_buffers_descriptors.size(); ++binding) {
        const auto& descriptor = info.storage_buffers_descriptors[binding];
        const std::string cbuf = fmt::format("c{}[{:#x}]", descriptor.cbuf_index, descriptor.cbuf_offset);
        const auto value = env.RecordedPointerValue(descriptor.cbuf_index, descriptor.cbuf_offset);
        const auto mapped = env.RecordedPointerType(descriptor.cbuf_index, descriptor.cbuf_offset);
        std::string kind;
        if (value && (*value < (1ULL << 20) || *value >= (1ULL << 40))) {
            kind = "pointer-not-address"; // 0, or a constant such as 0x30: a null binding
        } else if (mapped && !*mapped) {
            kind = "pointer-unmapped"; // unmapped when recorded; may be mapped by the dispatch
        } else {
            continue;
        }
        bad_pointers.emplace(static_cast<u32>(binding), kind);
        std::string warning = fmt::format(R"({{"kind":"{}","binding":{},"cbuf":"{}")", kind,
                                          binding, cbuf);
        if (value) warning += fmt::format(R"(,"value":"{:#x}")", *value);
        warnings.push_back(warning + fmt::format(R"(,"written":{}}})",
                                                 descriptor.is_written ? "true" : "false"));
    }
    const size_t routable = RoutableBuffers(info);
#ifdef CORPUS_INFO_NATIVE_GLOBAL_BOUNDS
    const bool candidates = info.native_global_bounds;
#else
    const bool candidates = false;
#endif
    const std::string_view fallback = routable == 0 ? "null" : candidates ? "candidates" : "search";
    // (kind, opcode, address source) -> count, and (kind, opcode, binding) -> count
    std::map<std::tuple<std::string, std::string, std::string>, u32> untracked;
    std::map<std::tuple<std::string, std::string, u32>, u32> through_bad;
    // The tracking result: accesses per bound buffer and per kind, and the untracked ones.
    std::vector<std::array<u32, 3>> per_buffer(info.storage_buffers_descriptors.size());
    std::array<u32, 3> untracked_kinds{};
    for (const Shader::IR::Block* block : program.blocks) {
        for (const Shader::IR::Inst& inst : block->Instructions()) {
            const std::string_view name = Shader::IR::NameOf(inst.GetOpcode());
            if (const auto kind = GlobalAccess(name)) {
                ++untracked[{fmt::format("untracked-{}", AccessName(*kind)), std::string{name},
                             std::string{AddressSource(inst.Arg(0))}}];
                ++untracked_kinds[static_cast<size_t>(*kind)];
                continue;
            }
            const auto kind = StorageAccess(name);
            if (!kind || !inst.Arg(0).IsImmediate()) continue;
            const u32 binding = inst.Arg(0).U32();
            if (binding < per_buffer.size()) ++per_buffer[binding][static_cast<size_t>(*kind)];
            if (*kind == AccessKind::Load) continue;
            if (const auto bad = bad_pointers.find(binding); bad != bad_pointers.end()) {
                ++through_bad[{fmt::format("{}-to-bad-pointer", AccessName(*kind)), std::string{name},
                               binding}];
            }
        }
    }
    for (const auto& [key, count] : untracked) {
        warnings.push_back(fmt::format(
            R"({{"kind":"{}","op":"{}","address":"{}","count":{},"fallback":"{}","routable":{}}})",
            std::get<0>(key), std::get<1>(key), std::get<2>(key), count, fallback, routable));
    }
    for (const auto& [key, count] : through_bad) {
        warnings.push_back(fmt::format(R"({{"kind":"{}","op":"{}","binding":{},"count":{}}})",
                                       std::get<0>(key), std::get<1>(key), std::get<2>(key),
                                       count));
    }
    if (candidates) {
        // Uncertain: several cbuf pointers can feed one address; the nearest base wins at run time.
        warnings.push_back(fmt::format(R"({{"kind":"runtime-candidates","buffers":{}}})",
                                       info.storage_buffers_descriptors.size()));
    }
    if (!info.storage_buffers_descriptors.empty() || info.uses_global_memory) {
        // Which cbuf pointer each access was tracked to: a change here moves accesses between
        // buffers (or between a buffer and the global fallback) even when the SPIR-V is valid.
        std::string buffers{"["};
        for (size_t binding = 0; binding < per_buffer.size(); ++binding) {
            const auto& descriptor = info.storage_buffers_descriptors[binding];
            const auto& counts = per_buffer[binding];
            if (buffers.size() > 1) buffers += ',';
            buffers += fmt::format(
                R"({{"cbuf":"c{}[{:#x}]","written":{},"load":{},"store":{},"atomic":{})",
                descriptor.cbuf_index, descriptor.cbuf_offset,
                descriptor.is_written ? "true" : "false", counts[0], counts[1], counts[2]);
#ifdef CORPUS_DESC_STATIC_SIZE
            if (descriptor.static_size) buffers += fmt::format(R"(,"static_size":{})", descriptor.static_size);
            if (descriptor.written_size) buffers += fmt::format(R"(,"written_size":{})", descriptor.written_size);
            if (descriptor.access_size) buffers += fmt::format(R"(,"access_size":{})", descriptor.access_size);
            if (!descriptor.is_read) buffers += R"(,"unread":true)";
            if (!descriptor.written_bound.empty()) {
                buffers += fmt::format(R"(,"written_bound":"{}")", BoundText(descriptor.written_bound));
            }
            if (!descriptor.read_bound.empty()) {
                buffers += fmt::format(R"(,"read_bound":"{}")", BoundText(descriptor.read_bound));
            }
            if (const u32 reject = descriptor.read_bound_reject) {
                buffers += fmt::format(R"(,"read_reject":"{}")", RejectText(reject));
            }
            if (const u32 reject = descriptor.written_bound_reject) {
                // Why a written buffer has no bound: the first opcode the bound could not cross.
                buffers += fmt::format(R"(,"bound_reject":"{}")", RejectText(reject));
            }
#endif
            // (StorageBufferDescriptor::never_loaded; false says "perhaps")
            buffers += fmt::format(R"(,"never_loaded":{})", descriptor.never_loaded ? "true" : "false");
            buffers += '}';
        }
        record.Raw("storage",
                   fmt::format(R"({{"buffers":{}],"untracked":{{"load":{},"store":{},"atomic":{}}},)"
                               R"("untracked_writes":{},"runtime_bounds":{},"fallback":"{}"}})",
                               buffers, untracked_kinds[0], untracked_kinds[1], untracked_kinds[2],
                               info.untracked_global_writes, candidates ? "true" : "false",
                               fallback));
    }
    if (warnings.empty()) return;
    std::string array{"["};
    for (const auto& warning : warnings) {
        if (array.size() > 1) array += ',';
        array += warning;
    }
    record.Raw("warnings", array + ']').Num("warning_count", warnings.size());
}

Shader::RuntimeInfo MakeRuntimeInfo(std::span<const Shader::IR::Program> programs,
                                    const GraphicsKey& key, const Shader::IR::Program& program,
                                    const Shader::IR::Program* previous) {
    const auto& state = key.state;
    Shader::RuntimeInfo info;
    if (previous) {
        info.previous_stage_stores = previous->info.stores;
        info.previous_stage_legacy_stores_mapping = previous->info.legacy_stores_mapping;
        if (previous->is_geometry_passthrough) {
            info.previous_stage_stores.mask |= previous->info.passthrough.mask;
        }
        if (previous->stage == Shader::Stage::Mesh) {
            for (const u32 line : previous->mesh.primitive_lines) {
                const auto attribute = static_cast<Shader::IR::Attribute>(line);
                if (Shader::IR::IsGeneric(attribute)) {
                    info.per_primitive_generics.set(Shader::IR::GenericAttributeIndex(attribute));
                }
            }
        }
    } else {
        info.previous_stage_stores.mask.set();
    }
    const auto input_topology = InputTopology(state.topology);
    const bool has_geometry = key.unique_hashes[4] != 0 && !programs[4].is_geometry_passthrough;
    const float point_size = std::bit_cast<float>(state.point_size);
    switch (program.stage) {
    case Shader::Stage::VertexB:
        if (!has_geometry) {
            if (input_topology == Shader::InputTopology::Points) {
                info.fixed_state_point_size = point_size;
            }
            info.convert_depth_mode = state.ndc_minus_one_to_one != 0;
        }
        for (size_t index = 0; index < Maxwell::NumVertexAttributes; ++index) {
            info.generic_input_types[index] = GenericInputType(state, index);
        }
        break;
    case Shader::Stage::TessellationEval:
        info.tess_clockwise = state.tessellation_clockwise != 0;
        switch (state.tessellation_primitive.Value()) {
        case 0: info.tess_primitive = Shader::TessPrimitive::Isolines; break;
        case 2: info.tess_primitive = Shader::TessPrimitive::Quads; break;
        default: info.tess_primitive = Shader::TessPrimitive::Triangles; break;
        }
        switch (state.tessellation_spacing.Value()) {
        case 1: info.tess_spacing = Shader::TessSpacing::FractionalOdd; break;
        case 2: info.tess_spacing = Shader::TessSpacing::FractionalEven; break;
        default: info.tess_spacing = Shader::TessSpacing::Equal; break;
        }
        break;
    case Shader::Stage::Mesh:
        info.convert_depth_mode = state.ndc_minus_one_to_one != 0;
        break;
    case Shader::Stage::Geometry:
        if (program.output_topology == Shader::OutputTopology::PointList) {
            info.fixed_state_point_size = point_size;
        }
        info.convert_depth_mode = state.ndc_minus_one_to_one != 0;
        break;
    case Shader::Stage::Fragment:
        info.alpha_test_func = CompareFunction(state.alpha_test_func.Value());
        info.alpha_test_reference = std::bit_cast<float>(state.alpha_test_ref);
        info.dual_source_blend = state.attachment0_dual_source_blend != 0;
        break;
    default:
        break;
    }
    info.input_topology = input_topology;
    info.force_early_z = state.early_z != 0;
    info.y_negate = state.y_negate != 0;
    return info;
}

// ---------------------------------------------------------------------------------------------
// Corpus contents

struct Pipeline {
    std::string file;
    std::string title;
    bool compute{};
    GraphicsKey graphics{};
    ComputeKey compute_key{};
    std::vector<CorpusEnvironment> envs;

    // The unique hash of each environment, in order.
    std::vector<u64> Hashes() const {
        if (compute) return {compute_key.unique_hash};
        std::vector<u64> result;
        for (const u64 hash : graphics.unique_hashes) {
            if (hash != 0) result.push_back(hash);
        }
        return result;
    }
};

struct NativeDump {
    fs::path path;
    std::string title;
    u64 key{};
    bool compute{};
};

// A shader to report, and where to find it in its pipeline.
struct Subject {
    size_t env_index{}; // in Pipeline::envs
    Json base;          // identity fields
};

struct Job {
    size_t pipeline{}; // index into pipelines, or ~0 for lowering only
    std::vector<Subject> subjects;
    // Native programs: the raw instructions to lower first (with subjects[0]).
    std::vector<Shader::Ampere::Instruction> native;
    bool native_geometry{};
    Shader::Ampere::TessellationStage tessellation_stage{};
    const NativeDump* dump{};
};

/// One line of --reach-cases: HASH GX GY GZ DROP CBUF:OFFSET=VALUE... (hexadecimal but the grid
/// and DROP, the index of a store to leave out: a control, -1 for none).
struct ReachCase {
    std::array<u32, 3> grid{};
    int drop{-1};
    std::map<std::pair<u32, u32>, u32> words;
};

struct Options {
    bool spirv{};
    fs::path spirv_out;
    unsigned jobs{std::max(1u, std::thread::hardware_concurrency())};
    bool fork{true};
    unsigned timeout{120};
    std::string title;
    fs::path pairs;
    fs::path stages;
    size_t limit{~size_t{0}};
    /// Direct guest memory (storage buffer host bases), the emulator's default translation
    /// (direct storage buffers, on with the hypervisor); --no-direct: the legacy one.
    bool direct{true};
    /// --only: cache jobs of the pipelines that have this shader hash (0: all).
    u64 only{};
    /// --tensor: lower native dumps with HMMA as calls of the shared software helper, as the
    /// emulator does; without it every HMMA site is expanded inline.
    bool tensor{};
    /// --reach: also EvaluateWriteReach, with the constant words the cache recorded.
    bool reach{};
    /// --reach-cases: dispatches to evaluate, by shader hash.
    std::unordered_map<u64, std::vector<ReachCase>> reach_cases;
};

u64 MicrosSince(std::chrono::steady_clock::time_point begin) {
    return static_cast<u64>(std::chrono::duration_cast<std::chrono::microseconds>(
                                std::chrono::steady_clock::now() - begin)
                                .count());
}

std::unordered_map<u64, std::vector<ReachCase>> ReadReachCases(const std::string& path) {
    std::unordered_map<u64, std::vector<ReachCase>> cases;
    std::ifstream file(path);
    for (std::string line; std::getline(file, line);) {
        std::istringstream in(line);
        std::string hash;
        ReachCase entry;
        if (!(in >> hash >> entry.grid[0] >> entry.grid[1] >> entry.grid[2] >> entry.drop)) continue;
        for (std::string word; in >> word;) {
            const size_t colon = word.find(':'), equals = word.find('=');
            entry.words[{static_cast<u32>(std::stoul(word.substr(0, colon), nullptr, 16)),
                         static_cast<u32>(std::stoul(word.substr(colon + 1, equals - colon - 1),
                                                     nullptr, 16))}] =
                static_cast<u32>(std::stoul(word.substr(equals + 1), nullptr, 16));
        }
        cases[std::stoull(hash, nullptr, 16)].push_back(std::move(entry));
    }
    return cases;
}

std::string ReachText(const std::vector<Shader::WriteReach>& reaches) {
    static constexpr std::array FAILURES{"", "address", "range", "work", "stopped"};
    std::string text{"["};
    for (const Shader::WriteReach& reach : reaches) {
        if (text.size() > 1) text += ',';
        if (reach.failure != Shader::WriteReachFailure::None) {
            text += fmt::format(R"({{"b":{},"fail":"{}"}})", reach.binding,
                                FAILURES[static_cast<size_t>(reach.failure)]);
            continue;
        }
        text += fmt::format(R"({{"b":{},"low":{},"high":{},"gaps":{},"pieces":[)", reach.binding,
                            reach.lowest, reach.highest, reach.gaps);
        for (size_t index = 0; index < reach.pieces.size(); ++index) {
            text += fmt::format("{}[{},{}]", index == 0 ? "" : ",", reach.pieces[index].begin,
                                reach.pieces[index].end);
        }
        text += "]}";
    }
    return text + ']';
}

void AddWriteReach(Json& record, const Shader::IR::Program& program,
                   const CorpusEnvironment& env, const Options& options, u64 hash) {
    if (!program.info.write_reach) return;
    const Shader::WriteReachProgram& reach = *program.info.write_reach;
    std::string words;
    std::vector<u32> values;
    for (const auto& word : reach.words) {
        const std::optional<u32> recorded = env.RecordedWord(word.index, word.offset);
        values.push_back(recorded.value_or(64));
        words += fmt::format(R"({}"{:x}:{:x}{}")", words.empty() ? "" : ",", word.index,
                             word.offset, recorded ? "" : "?");
    }
    const auto run = [&](const Shader::WriteReachProgram& graph, std::span<const u32> with,
                         std::array<u32, 3> grid) {
        Shader::WriteReachCost cost;
        const auto begin = std::chrono::steady_clock::now();
        const auto result = Shader::EvaluateWriteReach(graph, with, grid, {}, nullptr, &cost);
        return fmt::format(R"("us":{},"invocations":{},"values":{},"bindings":{})",
                           MicrosSince(begin), cost.invocations, cost.values, ReachText(result));
    };
    record.Raw("reach", fmt::format(R"({{"nodes":{},"stores":{},"group":[{},{},{}],"words":[{}],{}}})",
                                    reach.nodes.size(), reach.stores.size(),
                                    reach.workgroup_size[0], reach.workgroup_size[1],
                                    reach.workgroup_size[2], words, run(reach, values, {2, 2, 2})));
    // Two proofs of one write: with any words the reach must not pass the bound (written_bound).
    std::mt19937 random{static_cast<u32>(hash)};
    size_t compared = 0, past = 0;
    std::string worst;
    for (int round = 0; round < 64; ++round) {
        std::map<std::pair<u32, u32>, u32> some;
        const auto word = [&](u32 index, u32 offset) -> std::optional<u32> {
            const auto [it, fresh] = some.try_emplace({index, offset}, 0U);
            if (fresh) it->second = random() % 4 == 0 ? random() % 4 : 16 * (1 + random() % 16);
            return it->second;
        };
        const std::array<u32, 3> grid{1 + random() % 4, 1 + random() % 4, 1};
        for (size_t index = 0; index < reach.words.size(); ++index) {
            values[index] = *word(reach.words[index].index, reach.words[index].offset);
        }
        for (const Shader::WriteReach& result : Shader::EvaluateWriteReach(reach, values, grid)) {
            const auto& desc = program.info.storage_buffers_descriptors[result.binding];
            if (result.failure != Shader::WriteReachFailure::None || desc.written_bound.empty()) continue;
            const u32 pointer = *word(desc.cbuf_index, desc.cbuf_offset);
            const auto bound = Shader::EvaluateWriteBound(desc.written_bound, pointer, pointer & ~15U, word, [&](u32 axis) { return std::optional<u32>{grid[axis]}; });
            if (!bound) continue;
            ++compared;
            if (result.highest != 0 && result.highest + (pointer & 15U) > *bound) {
                if (past++ == 0) worst = fmt::format("b{} reach {} bound {}", result.binding, result.highest + (pointer & 15U), *bound);
            }
        }
    }
    record.Raw("reach_bound", fmt::format(R"({{"compared":{},"past":{},"first":"{}"}})", compared, past, worst));
    const auto cases = options.reach_cases.find(hash);
    if (cases == options.reach_cases.end()) return;
    std::string text;
    for (const ReachCase& entry : cases->second) {
        std::string missing;
        for (size_t index = 0; index < reach.words.size(); ++index) {
            const auto it = entry.words.find({reach.words[index].index, reach.words[index].offset});
            if (it != entry.words.end()) {
                values[index] = it->second;
            } else {
                missing += fmt::format(R"({}"{:x}:{:x}")", missing.empty() ? "" : ",",
                                       reach.words[index].index, reach.words[index].offset);
            }
        }
        Shader::WriteReachProgram graph = reach;
        if (entry.drop >= 0 && static_cast<size_t>(entry.drop) < graph.stores.size()) {
            graph.stores.erase(graph.stores.begin() + entry.drop);
        }
        text += fmt::format(R"({}{{"grid":[{},{},{}],"drop":{},"missing":[{}],{}}})",
                            text.empty() ? "" : ",", entry.grid[0], entry.grid[1], entry.grid[2],
                            entry.drop, missing, run(graph, values, entry.grid));
    }
    record.Raw("reach_cases", '[' + text + ']');
}

// The title id a path belongs to: its innermost 16-hex-digit component.
std::string TitleOf(const fs::path& path, const std::string& fallback) {
    std::string found;
    for (const auto& part : path) {
        const std::string text = part.string();
        if (text.size() == 16 && std::all_of(text.begin(), text.end(), [](char c) {
                return std::isxdigit(static_cast<unsigned char>(c)) != 0;
            })) {
            found = text;
            std::transform(found.begin(), found.end(), found.begin(),
                           [](char c) { return static_cast<char>(std::tolower(c)); });
        }
    }
    return found.empty() ? (fallback.empty() ? "unknown" : fallback) : found;
}

// <key>-<cs|gfx>-<address>.bin (EDEN_NX2_SHADER_DUMP)
std::optional<NativeDump> ParseNativeDumpName(const fs::path& path) {
    const std::string name = path.filename().string();
    if (name.size() < 16 + 4 || !name.ends_with(".bin") || name.ends_with(".mapped.bin")) {
        return std::nullopt;
    }
    const std::string_view view{name};
    const std::string_view key = view.substr(0, 16);
    const bool hex = std::all_of(key.begin(), key.end(), [](char c) {
        return std::isxdigit(static_cast<unsigned char>(c)) != 0;
    });
    if (!hex) return std::nullopt;
    const std::string_view rest = view.substr(16);
    NativeDump dump;
    if (rest.starts_with("-cs-")) {
        dump.compute = true;
    } else if (!rest.starts_with("-gfx-")) {
        return std::nullopt;
    }
    dump.path = path;
    dump.key = std::stoull(std::string{key}, nullptr, 16);
    return dump;
}

class Corpus {
public:
    explicit Corpus(const Options& options_) : options{options_} {}

    void AddPath(const fs::path& path) {
        std::error_code error;
        if (fs::is_directory(path, error)) {
            std::vector<fs::path> files;
            for (auto it = fs::recursive_directory_iterator(
                     path, fs::directory_options::skip_permission_denied, error);
                 it != fs::recursive_directory_iterator(); it.increment(error)) {
                if (error) break;
                if (it->is_regular_file(error)) files.push_back(it->path());
            }
            std::sort(files.begin(), files.end());
            for (const auto& file : files) AddFile(file, false);
        } else {
            AddFile(path, true);
        }
    }

    void LoadPairs() {
        if (options.pairs.empty()) return;
        std::ifstream file(options.pairs);
        std::string title, key, hash;
        while (file >> title >> key >> hash) {
            pairs[title][std::stoull(key, nullptr, 16)] = std::stoull(hash, nullptr, 16);
        }
    }

    // An extraction manifest describes the binding, not a graphics environment.
    // Reject incomplete/ambiguous stage inputs instead of quietly testing None.
    bool LoadStages() {
        if (options.stages.empty()) return true;
        std::ifstream file(options.stages);
        std::string title, key, stage;
        while (file >> title) {
            if (!(file >> key >> stage) || !stages[title].emplace(key, stage).second) return false;
        }
        if (!file.eof() || file.bad()) return false;
        for (const NativeDump& dump : natives) {
            const auto& name = stages[dump.title][Hex16(dump.key)];
            if (dump.compute ? name != "compute"
                             : name != "tess_ctl" && name != "tess_eval" && name != "vertex" &&
                                   name != "pixel" && name != "geometry") return false;
        }
        return true;
    }

    // Body hash and unique hash -> (pipeline, env), per title.
    void BuildIndex() {
        for (size_t p = 0; p < pipelines.size(); ++p) {
            const auto hashes = pipelines[p].Hashes();
            for (size_t e = 0; e < pipelines[p].envs.size(); ++e) {
                const auto& env = pipelines[p].envs[e];
                by_hash[pipelines[p].title].try_emplace(hashes[e], p, e);
                if (env.IsNative()) {
                    by_body[pipelines[p].title].try_emplace(env.BodyHash(), p, e);
                }
            }
        }
    }

    // One job per native dump. Its pipeline is found in the child, after lowering (which may
    // crash).
    std::vector<Job> MakeNativeJobs() {
        std::vector<Job> jobs;
        for (const NativeDump& dump : natives) {
            Job job;
            if (!ReadNative(dump, job)) continue;
            job.pipeline = ~size_t{0};
            job.dump = &dump;
            Json base;
            base.Str("title", dump.title)
                .Str("kind", "native")
                .Str("file", dump.path.string())
                .Str("key", Hex16(dump.key))
                .Str("stage", dump.compute ? "compute" : "graphics")
                .Num("instructions", job.native.size());
            if (!options.stages.empty()) {
                const auto& name = stages.at(dump.title).at(Hex16(dump.key));
                base.Str("manifest_stage", name);
                if (name == "tess_ctl") {
                    job.tessellation_stage = Shader::Ampere::TessellationStage::Control;
                } else if (name == "tess_eval") {
                    job.tessellation_stage = Shader::Ampere::TessellationStage::Evaluation;
                }
            }
            job.subjects.push_back({.env_index = 0, .base = std::move(base)});
            jobs.push_back(std::move(job));
        }
        return jobs;
    }

    // Cache shaders no native dump reported, one job per first pipeline that has them.
    std::vector<Job> MakeCacheJobs(const std::set<std::pair<std::string, u64>>& covered) {
        std::vector<Job> jobs;
        for (size_t p = 0; p < pipelines.size(); ++p) {
            const auto& pipeline = pipelines[p];
            const auto hashes = pipeline.Hashes();
            if (options.only != 0 &&
                std::find(hashes.begin(), hashes.end(), options.only) == hashes.end()) {
                continue;
            }
            Job job;
            job.pipeline = p;
            for (size_t e = 0; e < hashes.size(); ++e) {
                if (by_hash[pipeline.title][hashes[e]] != std::make_pair(p, e)) continue;
                if (covered.contains({pipeline.title, hashes[e]})) continue;
                Json base;
                base.Str("title", pipeline.title)
                    .Str("kind", "cache")
                    .Str("file", pipeline.file)
                    .Str("hash", Hex16(hashes[e]))
                    .Str("stage", StageName(pipeline.envs[e].ShaderStage()))
                    .Raw("native", pipeline.envs[e].IsNative() ? "true" : "false")
                    .Str("env", "cache");
                job.subjects.push_back({.env_index = e, .base = std::move(base)});
            }
            if (!job.subjects.empty()) jobs.push_back(std::move(job));
        }
        return jobs;
    }

    // The pipeline of a lowered native program: by what it lowers to now, or by the pairing a
    // previous run recorded (the lowering may have changed since the cache was written).
    std::optional<std::pair<size_t, size_t>> FindNativePipeline(const NativeDump& dump,
                                                                u64 body_hash) {
        if (const auto it = by_body[dump.title].find(body_hash); it != by_body[dump.title].end()) {
            return it->second;
        }
        if (const auto title = pairs.find(dump.title); title != pairs.end()) {
            if (const auto key = title->second.find(dump.key); key != title->second.end()) {
                if (const auto it = by_hash[dump.title].find(key->second);
                    it != by_hash[dump.title].end()) {
                    return it->second;
                }
            }
        }
        return std::nullopt;
    }

    // The lowered code after the program header, as GenericEnvironment::LowerNativeCode lays it
    // out: a zero scheduling word before every third instruction, a zero, the address map.
    static std::vector<u64> LoweredBody(const Shader::Ampere::LoweredProgram& lowered) {
        std::vector<u64> code(HeaderWords);
        for (const u64 instruction : lowered.instructions) {
            if ((code.size() * sizeof(u64)) % 32 == 0) code.push_back(0);
            code.push_back(instruction);
        }
        code.push_back(0);
        Shader::Ampere::AppendNativeAddressMap(code, lowered.source_instruction_offsets,
                                               lowered.indirect_barred);
        return {code.begin() + HeaderWords, code.end()};
    }

    void RunJob(const Job& job, int fd);

    std::vector<Pipeline> pipelines;
    std::vector<NativeDump> natives;
    std::map<std::string, std::unordered_map<u64, std::pair<size_t, size_t>>> by_body;
    std::map<std::string, std::unordered_map<u64, std::pair<size_t, size_t>>> by_hash;

private:
    void AddFile(const fs::path& path, bool explicit_file) {
        if (auto dump = ParseNativeDumpName(path)) {
            dump->title = TitleOf(path.parent_path(), options.title);
            // The same program at another address: the key hashes the instructions.
            if (!seen_native_keys[dump->title].insert(dump->key).second) return;
            natives.push_back(std::move(*dump));
            return;
        }
        std::ifstream file(path, std::ios::binary);
        std::array<char, 8> magic{};
        file.read(magic.data(), magic.size());
        if (!file || magic != CacheMagic) {
            if (explicit_file) {
                fmt::print(stderr, "skip {}: not a pipeline cache or native dump\n", path.string());
            }
            return;
        }
        u32 version{};
        file.read(reinterpret_cast<char*>(&version), sizeof(version));
        if (version < OldestCacheVersion || version > NewestCacheVersion) {
            fmt::print(stderr, "skip {}: cache version {} (this tool reads {} to {})\n",
                       path.string(), version, OldestCacheVersion, NewestCacheVersion);
            return;
        }
        if (version != CacheVersion) {
            fmt::print(stderr, "{}: cache version {}, this tree writes {} (read anyway)\n",
                       path.string(), version, CacheVersion);
        }
        LoadCache(file, path, version);
    }

    void LoadCache(std::ifstream& file, const fs::path& path, u32 version) {
        const std::string title = TitleOf(path.parent_path(), options.title);
        auto& seen = seen_hashes[title];
        size_t records = 0, kept = 0;
        while (file.peek() != EOF) {
            u32 num_envs{};
            file.read(reinterpret_cast<char*>(&num_envs), sizeof(num_envs));
            if (!file || num_envs == 0 || num_envs > MaxShaderProgram) {
                fmt::print(stderr, "{}: corrupt record {} (stopping)\n", path.string(), records);
                break;
            }
            Pipeline pipeline;
            pipeline.envs.resize(num_envs);
            bool ok = true;
            for (auto& env : pipeline.envs) ok = ok && env.Deserialize(file, version);
            if (!ok) {
                fmt::print(stderr, "{}: truncated record {} (stopping)\n", path.string(), records);
                break;
            }
            pipeline.compute = pipeline.envs.front().ShaderStage() == Shader::Stage::Compute;
            if (pipeline.compute) {
                file.read(reinterpret_cast<char*>(&pipeline.compute_key), sizeof(ComputeKey));
            } else {
                file.read(reinterpret_cast<char*>(&pipeline.graphics), sizeof(GraphicsKey));
            }
            if (!file) break;
            ++records;
            const auto hashes = pipeline.Hashes();
            if (hashes.size() != pipeline.envs.size()) {
                fmt::print(stderr, "{}: record {} has {} programs but {} hashes (stopping)\n",
                           path.string(), records, pipeline.envs.size(), hashes.size());
                break;
            }
            bool fresh = false;
            for (const u64 hash : hashes) fresh |= seen.insert(hash).second;
            if (!fresh) continue;
            pipeline.file = path.string();
            pipeline.title = title;
            pipelines.push_back(std::move(pipeline));
            ++kept;
        }
        fmt::print(stderr, "{}: {} pipelines, {} with new shaders\n", path.string(), records, kept);
    }

    bool ReadNative(const NativeDump& dump, Job& job) {
        std::ifstream file(dump.path, std::ios::binary | std::ios::ate);
        const auto size = static_cast<size_t>(file.tellg());
        if (!file || size == 0 || size % sizeof(Shader::Ampere::Instruction) != 0) {
            fmt::print(stderr, "skip {}: not a whole number of instructions\n", dump.path.string());
            return false;
        }
        job.native.resize(size / sizeof(Shader::Ampere::Instruction));
        file.seekg(0);
        file.read(reinterpret_cast<char*>(job.native.data()), static_cast<std::streamsize>(size));
        // The dump does not say which graphics stage the program was bound to; a geometry
        // program starts with its program counter load (lower_to_maxwell.h).
        job.native_geometry = !dump.compute && job.native.front().Bits(0, 12) == 0x34e;
        return static_cast<bool>(file);
    }

    const Options& options;
    std::map<std::string, std::set<u64>> seen_hashes;
    std::map<std::string, std::set<u64>> seen_native_keys;
    std::map<std::string, std::unordered_map<u64, u64>> pairs;
    std::map<std::string, std::unordered_map<std::string, std::string>> stages;
};

// ---------------------------------------------------------------------------------------------
// Running a job (in the forked child). Lines on `fd`:
//   P <subject> <phase>   progress, so a crash is attributed to the shader and phase
//   R <subject> <json>    the result

void Emit(int fd, const std::string& line) {
    size_t done = 0;
    while (done < line.size()) {
        const ssize_t written = write(fd, line.data() + done, line.size() - done);
        if (written <= 0) {
            if (errno == EINTR) continue;
            return;
        }
        done += static_cast<size_t>(written);
    }
}

void Progress(int fd, size_t subject, std::string_view phase) {
    Emit(fd, fmt::format("P {} {}\n", subject, phase));
}

// The type and message of the exception being handled (no RTTI in this build).
std::pair<std::string, std::string> CurrentException() {
    try {
        throw;
    } catch (const Shader::NotImplementedException& e) {
        return {"NotImplementedException", e.what()};
    } catch (const Shader::LogicError& e) {
        return {"LogicError", e.what()};
    } catch (const Shader::RuntimeError& e) {
        return {"RuntimeError", e.what()};
    } catch (const Shader::InvalidArgument& e) {
        return {"InvalidArgument", e.what()};
    } catch (const Shader::Exception& e) {
        return {"Shader::Exception", e.what()};
    } catch (const std::exception& e) {
        return {"std::exception", e.what()};
    } catch (...) {
        return {"unknown", ""};
    }
}

struct Pools {
    Shader::ObjectPool<Shader::IR::Inst> inst{8192};
    Shader::ObjectPool<Shader::IR::Block> block{32};
    Shader::ObjectPool<Shader::Maxwell::Flow::Block> flow_block{32};
};

void Corpus::RunJob(const Job& job_in, int fd) {
    Job job = job_in;
    Shader::Profile profile = KosmicKrispProfile();
    // As vk_pipeline_cache.cpp: KosmicKrisp has subgroup vote, ballot and shuffle in compute,
    // shaderBufferFloat32AtomicAdd and descriptor aliasing.
    profile.atomic_subgroup = true;
    profile.native_f32_add = true;
    // As vk_pipeline_cache.cpp: KosmicKrisp has shaderStorageBufferArrayNonUniformIndexing.
    profile.route_loop = true;
    Shader::HostTranslateInfo host_info = KosmicKrispHostInfo();
    // As vk_pipeline_cache.cpp: KosmicKrisp has nonuniform sampled image array indexing.
    host_info.support_handle_table_arrays = true;
    if (options.direct) {
        // As vk_pipeline_cache.cpp with direct memory (its default).
        host_info.storage_host_bases = true;
        profile.storage_base_slots = Shader::Backend::SPIRV::MAX_STORAGE_BASES;
    }
    host_info.keep_write_reach = options.reach;
    // Per subject: the result so far.
    std::vector<Json> results;
    for (const auto& subject : job.subjects) results.push_back(subject.base);
    const auto fail = [&](size_t s, std::string_view phase, std::string_view result,
                          std::string_view reason, std::string_view type) {
        results[s].Str("result", result).Str("phase", phase).Str("reason", reason);
        if (!type.empty()) results[s].Str("exception", type);
    };
    const auto failed = [&](size_t s) {
        for (const auto& [name, value] : results[s].fields) {
            if (name == "result") return true;
        }
        return false;
    };

    // Lowering (native programs).
    std::optional<Pipeline> local;
    Pipeline* pipeline = job.pipeline == ~size_t{0} ? nullptr : &pipelines[job.pipeline];
    if (!job.native.empty()) {
        Progress(fd, 0, "lower");
        // An SPH names a slot, not the live MeshControl bit. Preserve the existing
        // lowering (including mesh-in-eval); try the declared tessellation stage
        // only for a rejected dump. Runtime has the registers and needs no retry.
        Shader::Ampere::LoweringOptions lowering{.geometry = job.native_geometry,
                                                .tensor = options.tensor};
        auto lowered = Shader::Ampere::LowerToMaxwell(job.native, lowering);
        if (!lowered && job.tessellation_stage != Shader::Ampere::TessellationStage::None) {
            lowering.tessellation_stage = job.tessellation_stage;
            auto tess = Shader::Ampere::LowerToMaxwell(job.native, lowering);
            if (tess) {
                results[0].Str("tess_retry", "ok");
                lowered = std::move(tess);
            } else {
                results[0].Str("tess_error", tess.error);
            }
        }
        if (!lowered) {
            const size_t index = lowered.error_offset / sizeof(Shader::Ampere::Instruction);
            const auto words = index < job.native.size() ? job.native[index].words
                                                         : std::array<u32, 4>{};
            fail(0, "lower", "rejected", lowered.error, "");
            results[0]
                .Str("opcode", fmt::format("0x{:03x}", words[0] & 0xfff))
                .Num("offset", lowered.error_offset)
                .Str("words", fmt::format("{:08x} {:08x} {:08x} {:08x}", words[0], words[1],
                                          words[2], words[3]));
            Emit(fd, fmt::format("R 0 {}\n", results[0].Text()));
            return;
        }
        results[0].Str("lower", "ok").Num("lowered_instructions", lowered.instructions.size());
        const auto body = LoweredBody(lowered);
        const u64 body_hash = Common::CityHash64(reinterpret_cast<const char*>(body.data()),
                                                 body.size() * sizeof(u64));
        results[0].Str("lowered_hash", Hex16(body_hash));
        if (const auto match = FindNativePipeline(*job.dump, body_hash)) {
            local = pipelines[match->first];
            job.subjects[0].env_index = match->second;
            auto& env = local->envs[match->second];
            results[0]
                .Str("hash", Hex16(local->Hashes()[match->second]))
                .Str("stage", StageName(env.ShaderStage()))
                .Str("env", "cache");
            env.ReplaceBody(body, lowered.required_texture_buffer);
        } else if (job.dump->compute) {
            local.emplace();
            local->title = job.dump->title;
            local->compute = true;
            local->envs.resize(1);
            local->envs[0].MakeSyntheticCompute(body, lowered.required_texture_buffer);
            results[0].Str("env", "synthetic");
        } else {
            results[0].Str("result", "ok").Str("env", "none").Str("translate", "no-env");
            Emit(fd, fmt::format("R 0 {}\n", results[0].Text()));
            return;
        }
        pipeline = &*local;
    }

    // Which subject (if any) each environment of the pipeline reports.
    std::vector<std::optional<size_t>> subject_of(pipeline->envs.size());
    for (size_t s = 0; s < job.subjects.size(); ++s) subject_of[job.subjects[s].env_index] = s;
    const auto finish = [&] {
        for (size_t s = 0; s < results.size(); ++s) {
            if (!failed(s)) results[s].Str("result", "ok");
            const auto& env = pipeline->envs[job.subjects[s].env_index];
            if (env.misses) results[s].Num("env_misses", env.misses);
            if (env.pointer_guesses) results[s].Num("pointer_guesses", env.pointer_guesses);
            Emit(fd, fmt::format("R {} {}\n", s, results[s].Text()));
        }
    };
    const auto spirv_path = [&](size_t s, Shader::Stage stage) -> std::string {
        if (options.spirv_out.empty()) return {};
        const std::string title = pipeline->title.empty() ? "unknown" : pipeline->title;
        const auto folder = options.spirv_out / title;
        std::error_code error;
        fs::create_directories(folder, error);
        std::string id;
        for (const auto& [name, value] : results[s].fields) {
            if (name == "hash" || (id.empty() && name == "key")) id = value.substr(1, 16);
        }
        return (folder / fmt::format("{}.{}.spv", id, SpirvStageToken(stage))).string();
    };
    const auto write_spirv = [&](size_t s, Shader::Stage stage, const std::vector<u32>& code) {
        // A stable hash of the emitted words, to tell which shaders a change touches.
        const u64 hash = Common::CityHash64(reinterpret_cast<const char*>(code.data()),
                                            code.size() * sizeof(u32));
        results[s].Str("spirv", "ok").Num("spirv_words", code.size()).Str("spirv_hash", Hex16(hash));
        const std::string path = spirv_path(s, stage);
        if (path.empty()) return;
        std::ofstream out(path, std::ios::binary);
        out.write(reinterpret_cast<const char*>(code.data()),
                  static_cast<std::streamsize>(code.size() * sizeof(u32)));
        results[s].Str("spv", path);
    };
    // What the finished module loads from, found without any knowledge of the proof
    const auto note_loads = [&](size_t s, const Shader::Info& info, const std::vector<u32>& code) {
        u64 never = 0, written = 0, loaded = 0;
        const auto& storage = info.storage_buffers_descriptors;
        for (size_t i = 0; i < storage.size() && i < 64; ++i) {
            never |= u64{storage[i].never_loaded} << i;
            written |= u64{storage[i].is_written} << i;
        }
        const bool judged = Vulkan::NeverLoadedCheck::Loaded(code, storage.size(), loaded);
        results[s].Raw("loads", fmt::format(R"({{"buffers":{},"written":{},"never":{},"judged":{},"loaded":{}}})", storage.size(), written, never, judged ? "true" : "false", loaded));
    };
    Pools pools;

    if (pipeline->compute) {
        auto& env = pipeline->envs[0];
        try {
            Progress(fd, 0, "translate");
            Shader::Maxwell::Flow::CFG cfg{env, pools.flow_block, env.StartAddress()};
            auto program = Shader::Maxwell::TranslateProgram(pools.inst, pools.block, env, cfg,
                                                             host_info);
            results[0].Str("translate", "ok");
            AddStorageWarnings(results[0], program, env);
            AddTextureHandleStats(results[0], program);
            if (options.reach) {
                AddWriteReach(results[0], program, env, options, pipeline->Hashes().front());
            }
            if (options.spirv) {
                Progress(fd, 0, "spirv");
                if (program.shared_memory_size > MaxComputeSharedMemory) {
                    // vk_pipeline_cache.cpp: spill past the host limit to a storage buffer.
                    const u32 split = MaxComputeSharedMemory & ~15U;
                    const u32 stride = (program.shared_memory_size - split + 15) & ~15U;
                    program.info.shared_spill_split = split;
                    program.info.shared_spill_stride = stride;
                    program.info.shared_spill_slots = std::max((128U << 20) / stride, 1U);
                }
                try {
                    Shader::RuntimeInfo runtime_info{};
                    Shader::Backend::Bindings binding;
                    const auto code = Shader::Backend::SPIRV::EmitSPIRV(profile, runtime_info, program, binding);
                    write_spirv(0, Shader::Stage::Compute, code);
                    note_loads(0, program.info, code);
                    if (program.info.atomic_subgroup_converted != 0 ||
                        program.info.atomic_subgroup_rejected != 0) {
                        results[0]
                            .Num("atomic_subgroup", program.info.atomic_subgroup_converted)
                            .Str("atomic_subgroup_variants",
                                 program.info.atomic_subgroup_variants)
                            .Num("atomic_subgroup_rejected",
                                 program.info.atomic_subgroup_rejected)
                            .Num("atomic_subgroup_rejected_depth",
                                 program.info.atomic_subgroup_rejected_depth)
                            .Num("atomic_subgroup_rejected_uniform",
                                 program.info.atomic_subgroup_rejected_uniform);
                    }
                    if (program.info.atomic_native_f32_add != 0) {
                        results[0].Num("atomic_native_f32_add",
                                       program.info.atomic_native_f32_add);
                    }
                } catch (...) {
                    const auto [type, what] = CurrentException();
                    fail(0, "spirv", "rejected", what, type);
                }
            }
        } catch (...) {
            const auto [type, what] = CurrentException();
            fail(0, "translate", "rejected", what, type);
        }
        finish();
        return;
    }

    // Graphics: BuildGraphicsShaders in vk_pipeline_cache.cpp, one stage at a time so a failure
    // is attributed to its shader.
    const auto& key = pipeline->graphics;
    std::array<Shader::IR::Program, MaxShaderProgram> programs;
    std::array<bool, MaxShaderProgram> translated{};
    const bool uses_vertex_a = key.unique_hashes[0] != 0;
    const bool uses_vertex_b = key.unique_hashes[1] != 0;
    Shader::IR::Program* layer_source{};
    bool pipeline_ok = true;
    size_t env_index = 0;
    std::array<std::optional<size_t>, MaxShaderProgram> slot_subject{};
    for (size_t index = 0; index < MaxShaderProgram; ++index) {
        if (key.unique_hashes[index] == 0) {
            if (layer_source && index == 4) {
                programs[index] = Shader::Maxwell::GenerateGeometryPassthrough(
                    pools.inst, pools.block, host_info, *layer_source,
                    OutputTopology(key.state.topology));
                translated[index] = true;
            }
            continue;
        }
        const size_t this_env = env_index++;
        auto& env = pipeline->envs[this_env];
        const auto s = subject_of[this_env];
        slot_subject[index] = s;
        try {
            if (s) Progress(fd, *s, "translate");
            const auto cfg_begin = std::chrono::steady_clock::now();
            const u32 cfg_offset = env.StartAddress() + sizeof(Shader::ProgramHeader);
            Shader::Maxwell::Flow::CFG cfg(env, pools.flow_block, cfg_offset, index == 0);
            if (s) results[*s].Num("cfg_us", MicrosSince(cfg_begin));
            const auto translate_begin = std::chrono::steady_clock::now();
            if (!uses_vertex_a || index != 1) {
                programs[index] = Shader::Maxwell::TranslateProgram(pools.inst, pools.block, env,
                                                                    cfg, host_info);
            } else {
                auto program_vb = Shader::Maxwell::TranslateProgram(pools.inst, pools.block, env,
                                                                    cfg, host_info);
                programs[index] =
                    Shader::Maxwell::MergeDualVertexPrograms(programs[0], program_vb, env);
            }
            translated[index] = true;
            if (s) results[*s].Num("translate_us", MicrosSince(translate_begin));
            if (Shader::Optimization::HasBrokenPattern(programs[index])) {
                // The emulator skips the whole pipeline (not on NVIDIA's driver).
                if (s) fail(*s, "translate", "rejected", "shader with known issues (HasBrokenPattern)", "");
                pipeline_ok = false;
            } else if (s) {
                results[*s].Str("translate", "ok");
                AddStorageWarnings(results[*s], programs[index], env);
                AddTextureHandleStats(results[*s], programs[index]);
            }
            if (programs[index].info.requires_layer_emulation) layer_source = &programs[index];
        } catch (...) {
            const auto [type, what] = CurrentException();
            if (s) fail(*s, "translate", "rejected", what, type);
            pipeline_ok = false;
        }
    }
    if (pipeline_ok && host_info.support_handle_table_arrays) {
        // As BuildGraphicsShaders: the texture arrays of all stages fit the descriptor set.
        std::array<Shader::IR::Program*, MaxShaderProgram> stages{};
        size_t num_stages = 0;
        for (size_t index = uses_vertex_a && uses_vertex_b ? 1 : 0; index < MaxShaderProgram;
             ++index) {
            if (translated[index]) stages[num_stages++] = &programs[index];
        }
        try {
            Shader::Optimization::LimitPipelineSampledTextureArrays(
                std::span{stages.data(), num_stages}, host_info);
        } catch (...) {
            const auto [type, what] = CurrentException();
            for (size_t s = 0; s < results.size(); ++s) {
                if (!failed(s)) fail(s, "translate", "rejected", what, type);
            }
            pipeline_ok = false;
        }
    }
    if (options.spirv) {
        if (!pipeline_ok) {
            for (size_t s = 0; s < results.size(); ++s) {
                if (!failed(s)) results[s].Str("spirv", "skipped (pipeline failed to translate)");
            }
        } else {
            const Shader::IR::Program* previous{};
            Shader::Backend::Bindings binding;
            for (size_t index = uses_vertex_a && uses_vertex_b ? 1 : 0; index < MaxShaderProgram;
                 ++index) {
                if (!translated[index]) continue;
                // VertexA is merged into VertexB: report its SPIR-V with VertexB's.
                std::vector<size_t> owners;
                if (slot_subject[index]) owners.push_back(*slot_subject[index]);
                if (index == 1 && uses_vertex_a && slot_subject[0]) owners.push_back(*slot_subject[0]);
                auto& program = programs[index];
                for (const size_t s : owners) Progress(fd, s, "spirv");
                try {
                    const auto spirv_begin = std::chrono::steady_clock::now();
                    auto runtime_info = MakeRuntimeInfo(programs, key, program, previous);
                    Shader::Maxwell::ConvertLegacyToGeneric(program, runtime_info);
                    const auto code =
                        Shader::Backend::SPIRV::EmitSPIRV(profile, runtime_info, program, binding);
                    const u64 spirv_us = MicrosSince(spirv_begin);
                    for (const size_t s : owners) {
                        write_spirv(s, program.stage, code);
                        note_loads(s, program.info, code);
                        results[s].Num("spirv_us", spirv_us);
                    }
                } catch (...) {
                    const auto [type, what] = CurrentException();
                    for (const size_t s : owners) fail(s, "spirv", "rejected", what, type);
                    break; // later stages read this one's outputs
                }
                previous = &program;
            }
        }
    }
    finish();
}

// ---------------------------------------------------------------------------------------------
// Parent: runs the jobs in forked children, at most options.jobs at a time.

struct Child {
    pid_t pid{};
    int fd{-1};
    size_t job{};
    std::string buffer;
    std::set<size_t> reported;
    std::map<size_t, std::string> phase;
};

std::string SignalName(int signal) {
    switch (signal) {
    case SIGSEGV: return "SIGSEGV";
    case SIGBUS: return "SIGBUS";
    case SIGABRT: return "SIGABRT";
    case SIGILL: return "SIGILL";
    case SIGTRAP: return "SIGTRAP";
    case SIGFPE: return "SIGFPE";
    case SIGALRM: return "SIGALRM (timeout)";
    case SIGKILL: return "SIGKILL";
    default: return fmt::format("signal {}", signal);
    }
}

// Cache shaders that native results reported (title, hash).
std::set<std::pair<std::string, u64>> covered;

std::string FieldOf(std::string_view json, std::string_view name) {
    const std::string pattern = fmt::format("\"{}\":\"", name);
    const size_t at = json.find(pattern);
    if (at == std::string_view::npos) return {};
    const size_t begin = at + pattern.size();
    return std::string{json.substr(begin, json.find('"', begin) - begin)};
}

void HandleLine(Child& child, std::string_view line) {
    if (line.size() < 4) return;
    const char kind = line[0];
    const size_t space = line.find(' ', 2);
    if (space == std::string_view::npos) return;
    const size_t subject = std::stoul(std::string{line.substr(2, space - 2)});
    const std::string_view rest = line.substr(space + 1);
    if (kind == 'P') {
        child.phase[subject] = std::string{rest};
    } else if (kind == 'R') {
        child.reported.insert(subject);
        if (FieldOf(rest, "kind") == "native") {
            const std::string hash = FieldOf(rest, "hash");
            if (!hash.empty()) covered.emplace(FieldOf(rest, "title"), std::stoull(hash, nullptr, 16));
        }
        fmt::print("{}\n", rest);
        std::fflush(stdout);
    }
}

void Reap(Child& child, const std::vector<Job>& jobs) {
    int status = 0;
    while (waitpid(child.pid, &status, 0) < 0 && errno == EINTR) {
    }
    std::string reason;
    if (WIFSIGNALED(status)) {
        reason = SignalName(WTERMSIG(status));
    } else if (WIFEXITED(status) && WEXITSTATUS(status) != 0) {
        reason = fmt::format("exit status {}", WEXITSTATUS(status));
    }
    const Job& job = jobs[child.job];
    for (size_t s = 0; s < job.subjects.size(); ++s) {
        if (child.reported.contains(s)) continue;
        Json record = job.subjects[s].base;
        const auto phase = child.phase.find(s);
        record.Str("result", "crashed")
            .Str("phase", phase != child.phase.end() ? phase->second : "pipeline")
            .Str("reason", reason.empty() ? "no result" : reason);
        fmt::print("{}\n", record.Text());
    }
    std::fflush(stdout);
}

int Run(Corpus& corpus, const std::vector<Job>& jobs, const Options& options) {
    if (!options.fork) {
        for (size_t j = 0; j < jobs.size(); ++j) {
            int pipe_fds[2];
            if (pipe(pipe_fds) != 0) return 1;
            // Small results fit the pipe buffer; read it back after each job.
            std::thread reader([&, fd = pipe_fds[0]] {
                std::string buffer;
                char chunk[4096];
                ssize_t n;
                while ((n = read(fd, chunk, sizeof(chunk))) > 0) buffer.append(chunk, n);
                size_t start = 0, end;
                Child local;
                while ((end = buffer.find('\n', start)) != std::string::npos) {
                    HandleLine(local, std::string_view{buffer}.substr(start, end - start));
                    start = end + 1;
                }
                close(fd);
            });
            corpus.RunJob(jobs[j], pipe_fds[1]);
            close(pipe_fds[1]);
            reader.join();
        }
        return 0;
    }
    std::vector<Child> running;
    size_t next = 0;
    while (next < jobs.size() || !running.empty()) {
        while (next < jobs.size() && running.size() < options.jobs) {
            int pipe_fds[2];
            if (pipe(pipe_fds) != 0) {
                std::perror("pipe");
                return 1;
            }
            const pid_t pid = fork();
            if (pid < 0) {
                std::perror("fork");
                return 1;
            }
            if (pid == 0) {
                close(pipe_fds[0]);
                alarm(options.timeout);
                corpus.RunJob(jobs[next], pipe_fds[1]);
                close(pipe_fds[1]);
                _exit(0);
            }
            close(pipe_fds[1]);
            running.push_back(Child{.pid = pid, .fd = pipe_fds[0], .job = next});
            ++next;
        }
        std::vector<pollfd> fds;
        for (const auto& child : running) fds.push_back({.fd = child.fd, .events = POLLIN});
        if (poll(fds.data(), fds.size(), -1) < 0) {
            if (errno == EINTR) continue;
            std::perror("poll");
            return 1;
        }
        for (size_t i = fds.size(); i-- > 0;) {
            if (!(fds[i].revents & (POLLIN | POLLHUP | POLLERR))) continue;
            Child& child = running[i];
            char chunk[65536];
            const ssize_t n = read(child.fd, chunk, sizeof(chunk));
            if (n > 0) {
                child.buffer.append(chunk, static_cast<size_t>(n));
                size_t end;
                while ((end = child.buffer.find('\n')) != std::string::npos) {
                    HandleLine(child, std::string_view{child.buffer}.substr(0, end));
                    child.buffer.erase(0, end + 1);
                }
                continue;
            }
            if (n < 0 && errno == EINTR) continue;
            close(child.fd);
            Reap(child, jobs);
            running.erase(running.begin() + static_cast<std::ptrdiff_t>(i));
        }
    }
    return 0;
}

void Usage() {
    fmt::print(stderr,
               "usage: glantine-shader-corpus [options] <cache files, native dumps or dirs...>\n"
               "  --spirv            also run the SPIR-V backend (KosmicKrisp profile); reports a\n"
               "                     CityHash64 of the words as spirv_hash\n"
               "  --dump-spirv DIR   write the SPIR-V to DIR/<title>/<hash>.<stage>.spv (implies --spirv)\n"
               "  --jobs N           pipelines translated at once (default: all cores)\n"
               "  --timeout S        seconds per pipeline before it counts as crashed (default 120)\n"
               "  --no-fork          run in this process (a crash ends the run; for debuggers)\n"
               "  --title ID         title id for inputs whose path has none\n"
               "  --pairs FILE       '<title> <native key> <cache hash>' lines pairing native dumps\n"
               "                     with cached environments when the lowering changed\n"
               "  --stages FILE      '<title> <native key> <stage>' rows from extraction manifests\n"
               "  --limit N          run only the first N jobs\n"
               "  --no-direct        legacy translation: no direct memory (storage buffer host\n"
               "                     bases), as without the hypervisor; --direct (default) is\n"
               "                     accepted\n"
               "  --only HASH        only the cached pipelines that have this shader hash\n"
               "  --reach            also evaluate the reach of compute stores without a bound\n"
               "  --reach-cases FILE lines 'HASH GX GY GZ DROP CBUF:OFFSET=VALUE...' (implies --reach)\n"
               "  --tensor           lower native dumps with HMMA as calls of the software helper,\n"
               "                     as the emulator does (default: every HMMA site inline)\n"
               "JSON fields cfg_us, translate_us, spirv_us: time per phase (wall clock).\n"
               "Prints one JSON object per shader on stdout. Pipeline caches: versions {} to {}\n"
               "(this tree writes {}).\n",
               OldestCacheVersion, NewestCacheVersion, CacheVersion);
}

} // Anonymous namespace

int main(int argc, char** argv) {
    Options options;
    std::vector<fs::path> inputs;
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg{argv[i]};
        const auto value = [&]() -> std::string {
            if (i + 1 >= argc) {
                Usage();
                std::exit(2);
            }
            return argv[++i];
        };
        if (arg == "--spirv") {
            options.spirv = true;
        } else if (arg == "--spirv-out" || arg == "--dump-spirv") {
            options.spirv = true;
            options.spirv_out = value();
        } else if (arg == "--jobs") {
            options.jobs = std::max(1, std::stoi(value()));
        } else if (arg == "--timeout") {
            options.timeout = static_cast<unsigned>(std::stoul(value()));
        } else if (arg == "--no-fork") {
            options.fork = false;
        } else if (arg == "--title") {
            options.title = value();
        } else if (arg == "--pairs") {
            options.pairs = value();
        } else if (arg == "--stages") {
            options.stages = value();
        } else if (arg == "--direct") {
            options.direct = true;
        } else if (arg == "--no-direct") {
            options.direct = false;
        } else if (arg == "--tensor") {
            options.tensor = true;
        } else if (arg == "--reach") {
            options.reach = true;
        } else if (arg == "--reach-cases") {
            options.reach = true;
            options.reach_cases = ReadReachCases(value());
        } else if (arg == "--only") {
            options.only = std::stoull(value(), nullptr, 16);
        } else if (arg == "--limit") {
            options.limit = std::stoull(value());
        } else if (arg == "-h" || arg == "--help") {
            Usage();
            return 0;
        } else if (arg.starts_with("--")) {
            Usage();
            return 2;
        } else {
            inputs.emplace_back(arg);
        }
    }
    if (inputs.empty()) {
        Usage();
        return 2;
    }
    // The effective translation, for the run's metadata (tools/shader_corpus.py reads this line).
    fmt::print(stderr, "translation: {}\n", options.direct ? "direct" : "legacy");
    Corpus corpus{options};
    for (const auto& input : inputs) corpus.AddPath(input);
    if (!corpus.LoadStages()) {
        fmt::print(stderr, "missing, duplicate or invalid native stage mapping\n");
        return 2;
    }
    corpus.LoadPairs();
    corpus.BuildIndex();
    // Native dumps first: the cache shaders they pair with are not reported again.
    auto native_jobs = corpus.MakeNativeJobs();
    if (native_jobs.size() > options.limit) native_jobs.resize(options.limit);
    fmt::print(stderr, "{} native dumps, {} cached pipelines with new shaders\n",
               native_jobs.size(), corpus.pipelines.size());
    if (const int result = Run(corpus, native_jobs, options); result != 0) return result;
    auto cache_jobs = corpus.MakeCacheJobs(covered);
    if (cache_jobs.size() > options.limit) cache_jobs.resize(options.limit);
    size_t shaders = 0;
    for (const auto& job : cache_jobs) shaders += job.subjects.size();
    fmt::print(stderr, "{} cached shaders not covered by native dumps, in {} pipelines\n",
               shaders, cache_jobs.size());
    return Run(corpus, cache_jobs, options);
}
