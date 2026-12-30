// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2021 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdlib>
#include <thread>
#include <filesystem>
#include <cstring>
#include <string>
#include <tuple>
#include <fstream>
#include <memory>
#include <optional>
#include <utility>

#include "common/assert.h"
#include "common/cityhash.h"
#include "common/common_types.h"
#include "common/div_ceil.h"
#include "common/fs/fs.h"
#include "common/fs/path_util.h"
#include "common/logging.h"
#include "common/settings.h"
#include <ranges>
#include "shader_recompiler/environment.h"
#include "shader_recompiler/exception.h"
#include "shader_recompiler/frontend/ampere/lower_to_maxwell.h"
#include "shader_recompiler/frontend/ampere/program_override.h"
#include "shader_recompiler/frontend/ampere/program_capture.h"
#include "shader_recompiler/frontend/ampere/program_address_map.h"
#include "video_core/nx2.h"
#include "video_core/nx2_upcensus.h"
#include "video_core/engines/kepler_compute.h"
#include "video_core/memory_manager.h"
#include "video_core/shader_environment.h"
#include "video_core/texture_cache/format_lookup_table.h"
#include "video_core/textures/texture.h"

namespace VideoCommon {

constexpr std::array<char, 8> MAGIC_NUMBER{'y', 'u', 'z', 'u', 'c', 'a', 'c', 'h'};

constexpr size_t INST_SIZE = sizeof(u64);

using Maxwell = Tegra::Engines::Maxwell3D::Regs;

// Reserved constant-buffer metadata, so the record header and serialized pipeline key stay put.
constexpr u64 LocalMemoryHighKey = (u64{0xffffffff} << 32) | 3;

static u64 MakeCbufKey(u32 index, u32 offset) {
    return (static_cast<u64>(index) << 32) | offset;
}

// Pointer-table entries share the classification map with plain constant buffer pointers.
static u64 MakeIndirectCbufKey(u32 index, u32 offset, u32 indirect) {
    return (u64{1} << 63) | (static_cast<u64>(indirect & 0x3fffff) << 40) |
           MakeCbufKey(index, offset);
}

// Pointer slots that held null or an unmapped address when the program was translated and were
// therefore not bound as storage buffers: plain constant buffer slots whose two words translation
// read, and pointer-table entries (keys of MakeIndirectCbufKey). A later mapped address makes the
// translation stale (upstream 6645721f2c; 0e4bed82a9 / bf69ee351b added unmapped plain slots and
// table entries: OoT's foliage culling reads its lists through c4 table entries that were unbound
// at capture, and culled into nothing until the cache was cleared). Sorted by slot, a table's
// entries after their slot, so a check reads each table pointer once.
static std::vector<Shader::StoragePointerSlot> UnboundStoragePointerSlotsOf(
    const ::Common::unordered_map<u64, u32>& cbuf_values,
    const ::Common::unordered_map<u64, u8>& storage_pointer_types) {
    std::vector<Shader::StoragePointerSlot> slots;
    for (const auto& [key, type] : storage_pointer_types) {
        if (type != 0) {
            continue;
        }
        const u32 index = static_cast<u32>(key >> 32) & 0xff;
        const u32 offset = static_cast<u32>(key);
        if ((key >> 63) != 0) {
            slots.push_back({index, offset, static_cast<u32>(key >> 40) & 0x3fffff});
        } else if (cbuf_values.contains(key) && cbuf_values.contains(key + 4)) {
            slots.push_back({index, offset, std::nullopt});
        }
    }
    std::ranges::sort(slots, [](const auto& lhs, const auto& rhs) {
        return std::tie(lhs.index, lhs.offset, lhs.indirect) <
               std::tie(rhs.index, rhs.offset, rhs.indirect);
    });
    return slots;
}

// The slots bound as storage buffer pointers, as sorted classification keys.
static std::vector<u64> MappedStoragePointerKeysOf(
    const ::Common::unordered_map<u64, u8>& storage_pointer_types) {
    std::vector<u64> keys;
    for (const auto& [key, type] : storage_pointer_types) {
        if (type != 0) {
            keys.push_back(key);
        }
    }
    std::ranges::sort(keys);
    return keys;
}

static Shader::TextureType ConvertTextureType(const Tegra::Texture::TICEntry& entry) {
    switch (entry.texture_type) {
    case Tegra::Texture::TextureType::Texture1D:
        return Shader::TextureType::Color1D;
    case Tegra::Texture::TextureType::Texture2D:
    case Tegra::Texture::TextureType::Texture2DNoMipmap:
        return entry.normalized_coords ? Shader::TextureType::Color2D
                                       : Shader::TextureType::Color2DRect;
    case Tegra::Texture::TextureType::Texture3D:
        return Shader::TextureType::Color3D;
    case Tegra::Texture::TextureType::TextureCubemap:
        return Shader::TextureType::ColorCube;
    case Tegra::Texture::TextureType::Texture1DArray:
        return Shader::TextureType::ColorArray1D;
    case Tegra::Texture::TextureType::Texture2DArray:
        return Shader::TextureType::ColorArray2D;
    case Tegra::Texture::TextureType::Texture1DBuffer:
        return Shader::TextureType::Buffer;
    case Tegra::Texture::TextureType::TextureCubeArray:
        return Shader::TextureType::ColorArrayCube;
    default:
        LOG_ERROR(Shader, "Invalid texture_type={}. Falling back to texture_type={}", static_cast<int>(entry.texture_type.Value()), Shader::TextureType::Color2D);
        return Shader::TextureType::Color2D;
    }
}

static Shader::TexturePixelFormat ConvertTexturePixelFormat(const Tegra::Texture::TICEntry& entry) {
    // Format 0 is no format: the zero entry of a handle past the pool. Answer the lookup's own
    // fallback without its "unimplemented" report.
    if (static_cast<u32>(entry.format.Value()) == 0) {
        return static_cast<Shader::TexturePixelFormat>(VideoCore::Surface::PixelFormat::A8B8G8R8_UNORM);
    }
    return static_cast<Shader::TexturePixelFormat>(
        PixelFormatFromTextureInfo(entry.format, entry.r_type, entry.g_type, entry.b_type,
                                   entry.a_type, entry.srgb_conversion));
}

static std::string_view StageToPrefix(Shader::Stage stage) {
    switch (stage) {
    case Shader::Stage::VertexB:
        return "vs";
    case Shader::Stage::TessellationControl:
        return "tc";
    case Shader::Stage::TessellationEval:
        return "te";
    case Shader::Stage::Geometry:
        return "gs";
    case Shader::Stage::Fragment:
        return "fs";
    case Shader::Stage::Compute:
        return "cs";
    case Shader::Stage::VertexA:
        return "va";
    case Shader::Stage::Task:
        return "ts";
    case Shader::Stage::Mesh:
        return "ms";
    default:
        return "uk";
    }
}

static void DumpImpl(u64 /*pipeline_hash*/, u64 shader_hash, std::span<const u64> code,
                     [[maybe_unused]] u32 read_highest, [[maybe_unused]] u32 read_lowest,
                     u32 initial_offset, Shader::Stage stage) {
    const auto dump_dir{Common::FS::GetEdenPath(Common::FS::EdenPath::DumpDir)};
    if (!Common::FS::CreateDir(dump_dir)) {
        LOG_ERROR(Common_Filesystem, "Failed to create dump directory");
        return;
    }
    const auto prefix = StageToPrefix(stage);
    const auto name{dump_dir /
                    fmt::format("{:016x}_{:016x}_{}.ash",
                                Settings::GetCurrentProgramID(), shader_hash, prefix)};
    std::fstream shader_file(name, std::ios::out | std::ios::binary);
    ASSERT(initial_offset % sizeof(u64) == 0);
    const size_t jump_index = initial_offset / sizeof(u64);
    const size_t code_size = code.size_bytes() - initial_offset;
    shader_file.write(reinterpret_cast<const char*>(&code[jump_index]), code_size);

    // + 1 instruction, due to the fact that we skip the final self branch instruction in the code,
    // but we need to consider it for padding, otherwise nvdisasm rages.
    const size_t padding_needed = (32 - ((code_size + INST_SIZE) % 32)) % 32;
    for (size_t i = 0; i < INST_SIZE + padding_needed; i++) {
        shader_file.put(0);
    }
}

GenericEnvironment::GenericEnvironment(Tegra::MemoryManager& gpu_memory_, GPUVAddr program_base_,
                                       u32 start_address_)
    : gpu_memory{&gpu_memory_}, program_base{program_base_} {
    start_address = start_address_;
}

GenericEnvironment::~GenericEnvironment() = default;

u32 GenericEnvironment::TextureBoundBuffer() const {
    return texture_bound;
}

u32 GenericEnvironment::LocalMemorySize() const {
    return local_memory_size;
}

u32 GenericEnvironment::SharedMemorySize() const {
    return shared_memory_size;
}

std::array<u32, 3> GenericEnvironment::WorkgroupSize() const {
    return workgroup_size;
}

u64 GenericEnvironment::ReadInstruction(u32 address) {
    read_lowest = (std::min)(read_lowest, address);
    read_highest = (std::max)(read_highest, address);

    if (address >= cached_lowest && address < cached_highest) {
        return code[(address - cached_lowest) / INST_SIZE];
    }
    if (native_source_size) {
        throw Shader::RuntimeError("Lowered native instruction address out of range: {:#x}", address);
    }
    has_unbound_instructions = true;
    return gpu_memory->Read<u64>(program_base + address);
}

u32 GenericEnvironment::TranslateProgramAddress(u32 address) const {
    if (const auto translated = Shader::Ampere::NativeProgramAddress(code, address)) return *translated;
    if (native_source_size || Shader::Ampere::HasNativeAddressMap(code))
        throw Shader::RuntimeError("Invalid native indirect branch address {:#x}", address);
    return address;
}

bool GenericEnvironment::IsNativeProgram() const {
    return native_source_size != 0 || Shader::Ampere::HasNativeAddressMap(code);
}

bool GenericEnvironment::IsCbufStorageBufferPointer(u32 index, u32 offset) {
    const u64 key = MakeCbufKey(index, offset);
    if (const auto it = storage_pointer_types.find(key); it != storage_pointer_types.end()) {
        return it->second != 0;
    }
    const u64 address = u64{ReadCbufValue(index, offset)} |
                        (u64{ReadCbufValue(index, offset + 4)} << 32);
    const bool mapped = address != 0 && gpu_memory->IsWithinGPUAddressRange(address) &&
                        gpu_memory->IsFullyMappedRange(address, 1);
    storage_pointer_types.emplace(key, static_cast<u8>(mapped));
    return mapped;
}

bool GenericEnvironment::HasNativeInstructions() const {
    return native_source_size != 0 || Shader::Ampere::HasNativeAddressMap(code);
}

bool GenericEnvironment::IsCbufIndirectStorageBufferPointer(u32 index, u32 offset, u32 indirect) {
    const u64 key = MakeIndirectCbufKey(index, offset, indirect);
    if (const auto it = storage_pointer_types.find(key); it != storage_pointer_types.end()) {
        return it->second != 0;
    }
    bool mapped = false;
    if (IsCbufStorageBufferPointer(index, offset)) {
        const u64 holder =
            u64{ReadCbufValue(index, offset)} | (u64{ReadCbufValue(index, offset + 4)} << 32);
        if (gpu_memory->IsFullyMappedRange(holder + indirect, sizeof(u64))) {
            const u64 address = gpu_memory->Read<u64>(holder + indirect);
            mapped = address != 0 && gpu_memory->IsWithinGPUAddressRange(address) &&
                     gpu_memory->IsFullyMappedRange(address, 1);
        }
    }
    storage_pointer_types.emplace(key, static_cast<u8>(mapped));
    return mapped;
}

std::vector<Shader::StoragePointerSlot> GenericEnvironment::UnboundStoragePointerSlots() const {
    return UnboundStoragePointerSlotsOf(cbuf_values, storage_pointer_types);
}

std::vector<u64> GenericEnvironment::MappedStoragePointerKeys() const {
    return MappedStoragePointerKeysOf(storage_pointer_types);
}

bool GenericEnvironment::StoragePointersUnchangedSince(u64 generation) const {
    const u64 now = gpu_memory->MappingGeneration();
    return std::ranges::all_of(storage_pointer_types, [&](const auto& entry) {
        const u64 key = entry.first;
        const auto low = cbuf_values.find(key);
        const auto high = cbuf_values.find(key + sizeof(u32));
        if (key >> 63 != 0 || low == cbuf_values.end() || high == cbuf_values.end()) {
            return false;
        }
        const u64 address = u64{low->second} | (u64{high->second} << 32);
        return !gpu_memory->IsWithinGPUAddressRange(address) ||
               gpu_memory->MappingUnchangedSince(generation, now, address, 1);
    });
}

void GenericEnvironment::KeepStoragePointers(std::span<const u64> keys) {
    for (const u64 key : keys) {
        storage_pointer_types.insert_or_assign(key, u8{1});
    }
}

static u64 NativeHash(std::span<const u64> code, u32 texture_bound) {
    return Common::CityHash64WithSeed(reinterpret_cast<const char*>(code.data()),
                                      code.size() * sizeof(u64), texture_bound) ^
           0x4f554e4345000003ULL;
}

u64 NativeProgramHash(const LoweredNativeCode& lowered) {
    return NativeHash(lowered.code, lowered.texture_bound);
}

// A native program read from a game file, lowered as GenericEnvironment::LowerNativeCode lowers
// one captured from guest memory. `native_code`: the instructions; `header`: what a captured
// program's first words hold (a graphics program's header, zero for a compute program).
static std::shared_ptr<const LoweredNativeCode> LowerNativeFile(
    std::span<const u8> native_code, const Shader::ProgramHeader& header, size_t header_bytes,
    bool root_tables) {
    using Shader::Ampere::Instruction;
    std::vector<Instruction> native;
    Shader::Ampere::ProgramCaptureState capture;
    const size_t available = std::min<size_t>(
        native_code.size() / sizeof(Instruction),
        Shader::Ampere::ProgramCaptureState::MaximumInstructions);
    bool complete = false;
    for (size_t index = 0; index < available && !complete; ++index) {
        Instruction instruction;
        std::memcpy(&instruction, native_code.data() + index * sizeof(Instruction),
                    sizeof(Instruction));
        native.push_back(instruction);
        const auto status = capture.Observe(instruction, static_cast<u32>(index));
        if (status == Shader::Ampere::ProgramCaptureState::Result::InvalidTarget) {
            return nullptr;
        }
        complete = status == Shader::Ampere::ProgramCaptureState::Result::Complete;
    }
    if (!complete) {
        return nullptr;
    }
    const auto lowered = Shader::Ampere::LowerToMaxwell(
        native, {.geometry = false,
                 .tensor = true,
                 .root_tables = root_tables,
                 .native_code_address = 0});
    if (!lowered) {
        return nullptr;
    }
    auto result = std::make_shared<LoweredNativeCode>();
    result->texture_bound = lowered.required_texture_buffer;
    result->source_size = header_bytes + lowered.source_size;
    auto& code = result->code;
    code.resize(sizeof(Shader::ProgramHeader) / sizeof(u64));
    std::memcpy(code.data(), &header, sizeof(header));
    for (const u64 instruction : lowered.instructions) {
        if ((code.size() * sizeof(u64)) % 32 == 0) {
            code.push_back(0); // Maxwell scheduling word
        }
        code.push_back(instruction);
    }
    result->instruction_words = code.size();
    code.push_back(0);
    Shader::Ampere::AppendNativeAddressMap(code, lowered.source_instruction_offsets,
                                           lowered.indirect_barred);
    // Kept for the session (shader cache, environments): not at the push_back growth's capacity.
    code.shrink_to_fit();
    return result;
}

std::shared_ptr<const LoweredNativeCode> LowerNativeComputeFile(std::span<const u8> native_code) {
    return LowerNativeFile(native_code, Shader::ProgramHeader{}, 0, false);
}

std::shared_ptr<const LoweredNativeCode> LowerNativeGraphicsFile(
    std::span<const u8> native_program) {
    if (native_program.size() <= NativeGraphicsHeaderBytes) {
        return nullptr;
    }
    Shader::ProgramHeader header;
    std::memcpy(&header, native_program.data(), sizeof(header));
    return LowerNativeFile(native_program.subspan(NativeGraphicsHeaderBytes), header,
                           NativeGraphicsHeaderBytes, Tegra::Nx2RootTables::on);
}

std::optional<u64> GenericEnvironment::Analyze() {
    if (native_source_size) {
        // Include the converted header and a version tag to isolate this experimental ABI. The
        // lowering's texture buffer is not in the code but changes the translation: seed with it.
        return NativeHash(code, lowered_native->texture_bound);
    }
    const std::optional<u64> size{TryFindSize()};
    if (!size) {
        return std::nullopt;
    }
    cached_lowest = start_address;
    cached_highest = start_address + static_cast<u32>(*size);
    return Common::CityHash64(reinterpret_cast<const char*>(code.data()), *size);
}

std::optional<GenericEnvironment::InstructionWords> GenericEnvironment::AnalyzedInstructions()
    const {
    if (native_source_size) {
        return InstructionWords{code, 0, initial_offset,
                                static_cast<u32>(lowered_native->instruction_words * INST_SIZE)};
    }
    if (cached_highest <= cached_lowest) {
        return std::nullopt;
    }
    return InstructionWords{code, cached_lowest, cached_lowest + initial_offset, cached_highest};
}

void GenericEnvironment::SetCachedSize(size_t size_bytes) {
    if (native_source_size) {
        if (size_bytes != CachedSizeBytes()) {
            throw Shader::RuntimeError("Native shader changed while constructing pipeline");
        }
        return;
    }
    cached_lowest = start_address;
    cached_highest = start_address + static_cast<u32>(size_bytes);
    code.resize(CachedSizeWords());
    gpu_memory->ReadBlock(program_base + cached_lowest, code.data(), code.size() * sizeof(u64));
}

size_t GenericEnvironment::CachedSizeWords() const noexcept {
    return CachedSizeBytes() / INST_SIZE;
}

size_t GenericEnvironment::CachedSizeBytes() const noexcept {
    return static_cast<size_t>(cached_highest) - cached_lowest + INST_SIZE;
}

size_t GenericEnvironment::ReadSizeBytes() const noexcept {
    return read_highest - read_lowest + INST_SIZE;
}

bool GenericEnvironment::CanBeSerialized() const noexcept {
    return !has_unbound_instructions;
}

u64 GenericEnvironment::CalculateHash() const {
    const size_t size{ReadSizeBytes()};
    const auto data{std::make_unique<char[]>(size)};
    gpu_memory->ReadBlock(program_base + read_lowest, data.get(), size);
    return Common::CityHash64(data.get(), size);
}

void GenericEnvironment::Dump(u64 pipeline_hash, u64 shader_hash) {
    DumpImpl(pipeline_hash, shader_hash, code, read_highest, read_lowest, initial_offset, stage);
}

void GenericEnvironment::Serialize(std::ofstream& file) const {
    const u64 code_size{static_cast<u64>(CachedSizeBytes())};
    const u64 num_texture_types{static_cast<u64>(texture_types.size())};
    const u64 num_texture_pixel_formats{static_cast<u64>(texture_pixel_formats.size())};
    const bool record_layout = stage == Shader::Stage::Compute && IsNativeProgram();
    const u64 num_cbuf_values{static_cast<u64>(cbuf_values.size()) + record_layout};
    const u64 num_storage_pointer_types{static_cast<u64>(storage_pointer_types.size())};
    const u64 num_cbuf_replacement_values{static_cast<u64>(cbuf_replacements.size())};

    file.write(reinterpret_cast<const char*>(&code_size), sizeof(code_size))
        .write(reinterpret_cast<const char*>(&num_texture_types), sizeof(num_texture_types))
        .write(reinterpret_cast<const char*>(&num_texture_pixel_formats),
               sizeof(num_texture_pixel_formats))
        .write(reinterpret_cast<const char*>(&num_cbuf_values), sizeof(num_cbuf_values))
        .write(reinterpret_cast<const char*>(&num_storage_pointer_types),
               sizeof(num_storage_pointer_types))
        .write(reinterpret_cast<const char*>(&num_cbuf_replacement_values),
               sizeof(num_cbuf_replacement_values))
        .write(reinterpret_cast<const char*>(&local_memory_size), sizeof(local_memory_size))
        .write(reinterpret_cast<const char*>(&texture_bound), sizeof(texture_bound))
        .write(reinterpret_cast<const char*>(&start_address), sizeof(start_address))
        .write(reinterpret_cast<const char*>(&cached_lowest), sizeof(cached_lowest))
        .write(reinterpret_cast<const char*>(&cached_highest), sizeof(cached_highest))
        .write(reinterpret_cast<const char*>(&viewport_transform_state),
               sizeof(viewport_transform_state))
        .write(reinterpret_cast<const char*>(&stage), sizeof(stage))
        .write(reinterpret_cast<const char*>(code.data()), code_size);
    for (const auto& [key, type] : texture_types) {
        file.write(reinterpret_cast<const char*>(&key), sizeof(key))
            .write(reinterpret_cast<const char*>(&type), sizeof(type));
    }
    for (const auto& [key, format] : texture_pixel_formats) {
        file.write(reinterpret_cast<const char*>(&key), sizeof(key))
            .write(reinterpret_cast<const char*>(&format), sizeof(format));
    }
    for (const auto& [key, type] : cbuf_values) {
        file.write(reinterpret_cast<const char*>(&key), sizeof(key))
            .write(reinterpret_cast<const char*>(&type), sizeof(type));
    }
    if (record_layout) {
        file.write(reinterpret_cast<const char*>(&LocalMemoryHighKey), sizeof(LocalMemoryHighKey))
            .write(reinterpret_cast<const char*>(&local_memory_high_size), sizeof(local_memory_high_size));
    }
    for (const auto& [key, type] : storage_pointer_types) {
        file.write(reinterpret_cast<const char*>(&key), sizeof(key))
            .write(reinterpret_cast<const char*>(&type), sizeof(type));
    }
    for (const auto& [key, type] : cbuf_replacements) {
        file.write(reinterpret_cast<const char*>(&key), sizeof(key))
            .write(reinterpret_cast<const char*>(&type), sizeof(type));
    }
    if (stage == Shader::Stage::Compute) {
        file.write(reinterpret_cast<const char*>(&workgroup_size), sizeof(workgroup_size))
            .write(reinterpret_cast<const char*>(&shared_memory_size), sizeof(shared_memory_size));
    } else {
        file.write(reinterpret_cast<const char*>(&sph), sizeof(sph));
        if (stage == Shader::Stage::Geometry) {
            file.write(reinterpret_cast<const char*>(&gp_passthrough_mask),
                       sizeof(gp_passthrough_mask));
        }
        if (stage == Shader::Stage::Task || stage == Shader::Stage::Mesh) {
            file.write(reinterpret_cast<const char*>(&mesh_registers), sizeof(mesh_registers))
                .write(reinterpret_cast<const char*>(&mesh_primitive_header),
                       sizeof(mesh_primitive_header));
        }
    }
}

std::optional<u64> GenericEnvironment::TryFindSize() {
    static constexpr size_t BLOCK_SIZE = 0x1000;
    static constexpr size_t MAXIMUM_SIZE = 0x100000;

    static constexpr u64 SELF_BRANCH_A = 0xE2400FFFFF87000FULL;
    static constexpr u64 SELF_BRANCH_B = 0xE2400FFFFF07000FULL;

    static constexpr u64 EXIT_VALUE = 0xE30000000007000FULL;

    code.resize(MAXIMUM_SIZE / INST_SIZE);

    GPUVAddr guest_addr{program_base + start_address};
    size_t offset{0};
    size_t size{BLOCK_SIZE};
    while (size <= MAXIMUM_SIZE) {
        u64* const data = code.data() + offset / INST_SIZE;
        gpu_memory->ReadBlock(guest_addr, data, BLOCK_SIZE);
        for (size_t index = 0; index < BLOCK_SIZE; index += INST_SIZE) {
            const u64 inst = data[index / INST_SIZE];
            if (inst == SELF_BRANCH_A || inst == SELF_BRANCH_B) {
                return offset + index;
            }
            if (!is_proprietary_driver && inst == EXIT_VALUE) {
                return offset + index + INST_SIZE;
            }
        }
        guest_addr += BLOCK_SIZE;
        size += BLOCK_SIZE;
        offset += BLOCK_SIZE;
    }
    return std::nullopt;
}

/// A plain 2D RGBA8 texture: what a shader is compiled for where there is no descriptor (past the
/// pool, or an empty one).
static Tegra::Texture::TICEntry NullTexture2D() {
    Tegra::Texture::TICEntry entry{};
    entry.format.Assign(Tegra::Texture::TextureFormat::A8B8G8R8);
    entry.r_type.Assign(Tegra::Texture::ComponentType::UNORM);
    entry.g_type.Assign(Tegra::Texture::ComponentType::UNORM);
    entry.b_type.Assign(Tegra::Texture::ComponentType::UNORM);
    entry.a_type.Assign(Tegra::Texture::ComponentType::UNORM);
    entry.texture_type.Assign(Tegra::Texture::TextureType::Texture2D);
    entry.normalized_coords.Assign(1);
    return entry;
}

static Tegra::Texture::TICEntry TextureInfoOrNull2D(const Tegra::Texture::TICEntry& entry);

Tegra::Texture::TICEntry GenericEnvironment::ReadTextureInfo(GPUVAddr tic_addr, u32 tic_limit,
                                                             bool via_header_index, u32 raw) {
    auto handle{Tegra::Texture::TexturePair(raw, via_header_index)};
    handle.first = Tegra::Texture::TextureHeaderIndex(handle.first, tic_limit,
                                                      gpu_memory->UsesNativeTiling());
    if (handle.first > tic_limit) {
        // Past the pool: the draw binds a null view (LookupImageView). Reading it would flush
        // whatever lies there (OoT: a 15 MiB render target, a readback that waits for the GPU and
        // every pipeline the scheduler waits on).
        return NullTexture2D();
    }
    const GPUVAddr descriptor_addr{tic_addr + handle.first * sizeof(Tegra::Texture::TICEntry)};
    Tegra::Texture::TICEntry entry;
    gpu_memory->ReadBlock(descriptor_addr, &entry, sizeof(entry));
    return TextureInfoOrNull2D(entry);
}

static Tegra::Texture::TICEntry TextureInfoOrNull2D(const Tegra::Texture::TICEntry& entry) {
    if (entry.raw == decltype(entry.raw){}) {
        // An empty descriptor (the null texture, handle 0 in NVN games) a draw uses before the
        // game assigns the real texture: its zeroes say "1D texture", and a size query of a
        // texture that turns out 2D kept a null 1D view for good (upstream dbf839e58f: Pokemon
        // Legends Z-A's tonemap sampled one texel for the whole screen). Compiled as 2D RGBA8,
        // as past the pool. Older cache records keep their 1D type until the cache bump.
        Tegra::UpCensus::Add(Tegra::UpCensus::C::EmptyTextureDescriptors);
        return NullTexture2D();
    }
    return entry;
}

namespace {

// Reads a native program a 4 KiB page at a time instead of one 16-byte instruction at a time.
// Each page is read with ReadBlock, so GPU-written code is flushed first, once per page instead
// of once per instruction. An instruction that is not inside a fully mapped page is left to the
// caller.
class NativeInstructionReader {
public:
    using Instruction = Shader::Ampere::Instruction;
    static constexpr GPUVAddr PageSize = 0x1000;

    explicit NativeInstructionReader(Tegra::MemoryManager& gpu_memory_)
        : gpu_memory{gpu_memory_} {}

    /// Copies the instruction at `address` into `out`, loading its page first if needed.
    /// Returns false when the instruction is not inside a fully mapped page.
    bool TryRead(GPUVAddr address, Instruction& out) {
        if (!Holds(address)) {
            LoadFrom(address);
        }
        if (!Holds(address)) {
            return false;
        }
        out = page[(address - page_begin) / sizeof(Instruction)];
        return true;
    }

private:
    bool Holds(GPUVAddr address) const {
        return address >= page_begin && address + sizeof(Instruction) <= page_end;
    }

    // Loads from `address` up to the next page boundary; loads nothing if that range is not
    // fully mapped.
    void LoadFrom(GPUVAddr address) {
        const GPUVAddr next_page = (address | (PageSize - 1)) + 1;
        const GPUVAddr length = next_page - address;
        page_begin = address;
        page_end = address;
        if (length >= sizeof(Instruction) && gpu_memory.IsFullyMappedRange(address, length)) {
            gpu_memory.ReadBlock(address, page.data(), length);
            page_end = next_page;
        }
    }

    Tegra::MemoryManager& gpu_memory;
    std::array<Instruction, PageSize / sizeof(Instruction)> page;
    GPUVAddr page_begin{};
    GPUVAddr page_end{};
};

} // Anonymous namespace

// A native program is captured and lowered once, when the shader cache first meets it. The
// environments built later for its pipelines receive that result instead of lowering again.
void GenericEnvironment::InitializeNativeCode(std::shared_ptr<const LoweredNativeCode> lowered,
                                              u32 source_header_size) {
    if (!lowered) {
        lowered = LowerNativeCode(source_header_size);
    }
    if (lowered->texture_bound != ~0U) {
        // Native TEX carries its cbuf index explicitly; TEXS obtains it from the environment.
        texture_bound = lowered->texture_bound;
    }
    native_source_size = lowered->source_size;
    code = lowered->code;
    cached_lowest = 0;
    cached_highest = static_cast<u32>((code.size() - 1) * sizeof(u64));
    lowered_native = std::move(lowered);
}

std::shared_ptr<const LoweredNativeCode> GenericEnvironment::LowerNativeCode(u32 source_header_size) {
    using Shader::Ampere::Instruction;
    const u32 native_header_size = source_header_size;
    constexpr u32 maximum_instructions = Shader::Ampere::ProgramCaptureState::MaximumInstructions;
    std::vector<Instruction> native;
    Shader::Ampere::ProgramCaptureState capture;
    NativeInstructionReader reader{*gpu_memory};
    bool complete = false;
    for (u32 index = 0; index < maximum_instructions; ++index) {
        const GPUVAddr address = program_base + native_header_size + index * sizeof(Instruction);
        Instruction instruction;
        if (!reader.TryRead(address, instruction)) {
            // Not inside a fully mapped page: check and read this one instruction on its own.
            if (!gpu_memory->IsFullyMappedRange(address, sizeof(Instruction))) {
                // The program may end before a branch target past its last EXIT (the capture
                // can't tell); stop at the mapping's end and let the lowering judge what was
                // captured.
                if (!native.empty()) break;
                throw Shader::RuntimeError("Unmapped native shader instruction at {:#x}", address);
            }
            gpu_memory->ReadBlock(address, &instruction, sizeof(instruction));
        }
        native.push_back(instruction);
        const auto status = capture.Observe(instruction, index);
        if (status == Shader::Ampere::ProgramCaptureState::Result::InvalidTarget) {
            if (const char* dir = std::getenv("EDEN_NX2_SHADER_DUMP")) {
                const auto path = fmt::format("{}/rejected-{:x}.bin", dir, program_base + native_header_size);
                if (std::FILE* file = std::fopen(path.c_str(), "wb")) {
                    std::fwrite(native.data(), sizeof(Instruction), std::min<size_t>(native.size(), 4096), file);
                    std::fclose(file);
                }
            }
            throw NativeProgramRefused(native_header_size + native.size() * sizeof(Instruction), "Native shader branch outside capture bounds at {:#x} +{:#x} [{:08x} {:08x} {:08x} {:08x}]",
                                       program_base + native_header_size, index * 16,
                                       instruction.words[0], instruction.words[1],
                                       instruction.words[2], instruction.words[3]);
        }
        if ((complete = status == Shader::Ampere::ProgramCaptureState::Result::Complete)) break;
    }
    const size_t refused_size = complete ? native_header_size + native.size() * sizeof(Instruction) : 0;
    // .tensor: HMMA through the shared software helper, as upstream does. Without it every HMMA
    // site is expanded inline (OoT: up to 6.4M SPIR-V words per program, which KK fails on).
    // .native_code_address: a geometry program's program counter load (0x34e) reads the
    // address of its own instruction; without it the program is rejected.
    // .root_tables: graphics stages get NVN2's root tables 1-7 streamed behind table 0 in bank 17
    // (EDEN_NX2_ROOT_TABLES); compute dispatches bind no root tables, so compute programs that read
    // them stay rejected.
    // Use the resolved stage: a native mesh shader can occupy the tessellation slot.
    using Shader::Ampere::TessellationStage;
    const auto tessellation_stage = stage == Shader::Stage::TessellationControl
                                        ? TessellationStage::Control
                                    : stage == Shader::Stage::TessellationEval
                                        ? TessellationStage::Evaluation
                                        : TessellationStage::None;
    auto lowered = Shader::Ampere::LowerToMaxwell(
        native, {.geometry = stage == Shader::Stage::Geometry,
                 .tensor = true,
                 .root_tables = stage != Shader::Stage::Compute && Tegra::Nx2RootTables::on,
                 .native_code_address = program_base + native_header_size,
                 .tessellation_stage = tessellation_stage});
    // EDEN_NX2_REJECT=<hex address>,...: treat these programs as rejected (to find which newly
    // lowered program changes a game's behaviour without rebuilding).
    if (static const std::string reject_list = [] {
            const char* text = std::getenv("EDEN_NX2_REJECT");
            return text ? "," + std::string{text} + "," : std::string{};
        }();
        !reject_list.empty() &&
        reject_list.find(fmt::format(",{:x},", program_base)) != std::string::npos) {
        throw NativeProgramRefused(refused_size, "Native shader at {:#x} rejected by EDEN_NX2_REJECT", program_base);
    }
    // EDEN_NX2_SHADER_DUMP=<dir>: keep every captured native program (named by its key) so the
    // lowering can be tested offline against all of a game's shaders.
    const auto dump_mapped = [&](const std::filesystem::path& path) {
        std::ofstream mapped(path, std::ios::binary);
        if (!mapped) return 0U;
        std::array<u8, 0x1000> block{};
        u32 offset = 0;
        while (offset < 0x10000) {
            const size_t size = std::min<size_t>(
                block.size() - ((program_base + offset) % block.size()), 0x10000 - offset);
            if (!gpu_memory->IsWithinGPUAddressRange(program_base + offset) ||
                !gpu_memory->IsWithinGPUAddressRange(program_base + offset + size - 1) ||
                !gpu_memory->IsContinuousRange(program_base + offset, size)) {
                break;
            }
            gpu_memory->ReadBlock(program_base + offset, block.data(), size);
            mapped.write(reinterpret_cast<const char*>(block.data()), size);
            if (!mapped) break;
            offset += static_cast<u32>(size);
        }
        return offset;
    };
    if (static const char* const dump_directory = std::getenv("EDEN_NX2_SHADER_DUMP");
        dump_directory != nullptr) {
        const auto folder = std::filesystem::path{dump_directory};
        const auto path = folder / fmt::format("{:016x}-{}-{:x}.bin", Shader::Ampere::NativeProgramKey(native),
                                               source_header_size == 0 ? "cs" : "gfx", program_base);
        if (!std::filesystem::exists(path)) {
            std::filesystem::create_directories(folder);
            std::ofstream dump(path, std::ios::binary);
            dump.write(reinterpret_cast<const char*>(native.data()),
                       native.size() * sizeof(Shader::Ampere::Instruction));
        }
        if (!lowered && std::getenv("EDEN_NX2_SHADER_DUMP_MAPPED")) {
            auto mapped_path = path;
            mapped_path.replace_extension(".mapped.bin");
            const u32 size = dump_mapped(mapped_path);
            LOG_INFO(Shader, "Mapped native shader dump at {:#x}: {} bytes in {}", program_base,
                     size, mapped_path.string());
        }
    }
    if (!lowered) {
        if (const char* directory = std::getenv("EDEN_NATIVE_SHADER_OVERRIDE_DIR")) {
            const auto key = fmt::format("{:016x}", Shader::Ampere::NativeProgramKey(native));
            const auto folder = std::filesystem::path{directory};
            std::filesystem::create_directories(folder);
            const auto source_path = folder / (key + ".source.bin");
            const auto override_path = folder / (key + ".override.bin");
            {
                std::ofstream dump(source_path, std::ios::binary);
                dump.write(reinterpret_cast<const char*>(native.data()), native.size() * sizeof(Shader::Ampere::Instruction));
            }
            {
                // Retain mapped bytes beyond the first EXIT for investigating
                // native CALL targets in compiler library subroutines.
                dump_mapped(folder / (key + ".mapped.bin"));
            }
            LOG_WARNING(Shader, "Native shader paused: key={}, offset={:#x}, reason={}, source={}",
                        key, lowered.error_offset, lowered.error, source_path.string());
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::minutes{30};
            const bool wait_for_override = std::getenv("EDEN_NATIVE_SHADER_OVERRIDE_NO_WAIT") == nullptr;
            while (!gpu_memory->IsShuttingDown() && std::chrono::steady_clock::now() < deadline &&
                   (wait_for_override || std::filesystem::exists(override_path))) {
                if (std::filesystem::exists(override_path)) {
                    std::ifstream file(override_path, std::ios::binary | std::ios::ate);
                    const auto length = file.tellg();
                    if (length <= 0 || length > 16 * 1024 * 1024) {
                        throw Shader::RuntimeError("Invalid native shader override size");
                    }
                    std::vector<u8> bytes(static_cast<size_t>(length));
                    file.seekg(0);
                    file.read(reinterpret_cast<char*>(bytes.data()), bytes.size());
                    if (!file) throw Shader::RuntimeError("Native shader override read failed");
                    const u32 source_bytes = Shader::Ampere::ProgramOverrideSourceSize(bytes);
                    if (source_bytes > native.size() * sizeof(Shader::Ampere::Instruction)) {
                        if (!gpu_memory->IsFullyMappedRange(program_base + native_header_size, source_bytes))
                            throw Shader::RuntimeError("Unmapped extended native shader source");
                        native.resize(source_bytes / sizeof(Shader::Ampere::Instruction));
                        gpu_memory->ReadBlock(program_base + native_header_size, native.data(), source_bytes);
                    }
                    lowered = Shader::Ampere::DecodeProgramOverride(bytes, native);
                    if (!lowered) throw Shader::RuntimeError("Native shader override rejected: {}", lowered.error);
                    LOG_WARNING(Shader, "Native shader resumed: key={}, instructions={}", key, lowered.instructions.size());
                    break;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds{100});
            }
        }
    }
    if (!lowered) {
        const size_t failed = lowered.error_offset / sizeof(Shader::Ampere::Instruction);
        const auto words = failed < native.size() ? native[failed].words : std::array<u32, 4>{};
        throw NativeProgramRefused(
            refused_size, "Native shader at {:#x}, instruction {:#x}: {} [op {:03x} {:08x} {:08x} {:08x} {:08x}]",
            program_base, lowered.error_offset, lowered.error, words[0] & 0xfff, words[0],
            words[1], words[2], words[3]);
    }
    auto result = std::make_shared<LoweredNativeCode>();
    result->texture_bound = lowered.required_texture_buffer;
    result->source_size = native_header_size + lowered.source_size;
    auto& lowered_code = result->code;
    lowered_code.resize(sizeof(sph) / sizeof(u64));
    std::memcpy(lowered_code.data(), &sph, sizeof(sph));
    for (const u64 instruction : lowered.instructions) {
        if ((lowered_code.size() * sizeof(u64)) % 32 == 0) {
            lowered_code.push_back(0); // Maxwell scheduling word, absent from native instructions.
        }
        lowered_code.push_back(instruction);
    }
    result->instruction_words = lowered_code.size();
    // Keep the original padding ABI, then retain the native address map as
    // unreachable data. Existing disk-cache serialization carries it with code.
    lowered_code.push_back(0);
    Shader::Ampere::AppendNativeAddressMap(lowered_code, lowered.source_instruction_offsets,
                                           lowered.indirect_barred);
    // Kept for the session (lowered_native, its environments): not at the push_back growth's
    // capacity (MKW: 48 MiB of these vectors after 24 min, up to half of it unused).
    lowered_code.shrink_to_fit();
    LOG_DEBUG(Shader, "Lowered native shader at {:#x}: {} source bytes, {} instructions",
              program_base, result->source_size, lowered.instructions.size());
    return result;
}

// SET_MESH_INIT_SHADER describes the task program's output region, which is the mesh program's
// input region. Without a task program (the mesh program is in the vertex slot, the tessellation
// slot is empty) the register still holds the last one's (2 or 25 lines in OoT), and a mesh
// program translated with it got a pipeline per leftover value (17 of OoT's 25 such programs were
// built twice). Such a program's input region is one line (128 bytes, what its control section in
// the game files says): only its first word, the workgroup index, is defined, and that one is not
// read from the payload (EmitIsbeRead). 0 gives that line.
// Never inlined: its callers keep the control flow their PGO profiles match.
[[gnu::noinline]] u32 MeshInitRegister(const Maxwell& regs) noexcept {
    return regs.IsShaderConfigEnabled(Maxwell::ShaderType::Tessellation)
               ? regs.reg_array[Maxwell::MeshInitShader]
               : 0;
}

GraphicsEnvironment::GraphicsEnvironment(Tegra::Engines::Maxwell3D& maxwell3d_,
                                         Tegra::MemoryManager& gpu_memory_,
                                         Maxwell::ShaderType program, GPUVAddr program_base_,
                                         u32 start_address_,
                                         std::shared_ptr<const LoweredNativeCode> lowered_native_)
    : GenericEnvironment{gpu_memory_, program_base_, start_address_}, maxwell3d{&maxwell3d_} {
    gpu_memory->ReadBlock(program_base + start_address, &sph, sizeof(sph));
    initial_offset = sizeof(sph);
    texture_bound = maxwell3d->regs.bindless_texture_const_buffer_slot;
    gp_passthrough_mask = maxwell3d->regs.post_vtg_shader_attrib_skip_mask;
    switch (program) {
    case Maxwell::ShaderType::VertexA:
        stage = Shader::Stage::VertexA;
        stage_index = 0;
        break;
    case Maxwell::ShaderType::VertexB:
        stage = Shader::Stage::VertexB;
        stage_index = 0;
        break;
    case Maxwell::ShaderType::TessellationInit:
        stage = Shader::Stage::TessellationControl;
        stage_index = 1;
        break;
    case Maxwell::ShaderType::Tessellation:
        stage = Shader::Stage::TessellationEval;
        stage_index = 2;
        break;
    case Maxwell::ShaderType::Geometry:
        stage = Shader::Stage::Geometry;
        stage_index = 3;
        break;
    case Maxwell::ShaderType::Pixel:
        stage = Shader::Stage::Fragment;
        stage_index = 4;
        break;
    default:
        ASSERT_MSG(false, "Invalid program={}", program);
        break;
    }
    const auto& regs{maxwell3d->regs};
    const bool native{maxwell3d->GetNativeMacroEngine().native_turing};
    // Task and mesh programs: the task in the vertex slot, its mesh program in the tessellation
    // slot (without a task, the mesh program is in the vertex slot). The stage is set before the
    // lowering below.
    const bool mesh_slot{native && regs.IsMeshEnabled() &&
                         (program == Maxwell::ShaderType::VertexB ||
                          program == Maxwell::ShaderType::Tessellation)};
    if (mesh_slot) {
        const bool has_task{regs.IsShaderConfigEnabled(Maxwell::ShaderType::Tessellation)};
        stage = program == Maxwell::ShaderType::VertexB && has_task ? Shader::Stage::Task
                                                                    : Shader::Stage::Mesh;
        mesh_registers = {regs.reg_array[Maxwell::MeshShaderA], regs.reg_array[Maxwell::MeshShaderB],
                          MeshInitRegister(regs)};
        if (stage == Shader::Stage::Mesh && regs.IsShaderConfigEnabled(Maxwell::ShaderType::Geometry)) {
            const auto& geometry{regs.pipelines[static_cast<size_t>(Maxwell::ShaderType::Geometry)]};
            const GPUVAddr address{(static_cast<u64>(geometry.reserved[0] & 0xff) << 32) |
                                   geometry.reserved[1]};
            gpu_memory->ReadBlock(address, &mesh_primitive_header, sizeof(mesh_primitive_header));
        }
    }
    if (native) {
        const bool tessellation = (program == Maxwell::ShaderType::TessellationInit ||
                                   program == Maxwell::ShaderType::Tessellation) &&
                                  sph.common0.shader_type == static_cast<u32>(program);
        if (program != Maxwell::ShaderType::VertexB && program != Maxwell::ShaderType::Geometry &&
            program != Maxwell::ShaderType::Pixel && !mesh_slot && !tessellation) {
            if (std::getenv("EDEN_NX2_SHADER_DUMP")) {
                InitializeNativeCode(nullptr);
            }
            throw NativeProgramRefused(sizeof(sph), "Unsupported native graphics shader stage {}", static_cast<u32>(program));
        }
        if (std::getenv("EDEN_NATIVE_DRAW_DIAGNOSTICS")) {
            const u32 native_stage = program == Maxwell::ShaderType::Pixel ? 4 :
                                     program == Maxwell::ShaderType::Geometry ? 3 : 0;
            const auto& table = maxwell3d->state.shader_stages[native_stage].const_buffers[1];
            if (table.enabled && table.size && table.size <= Tegra::Engines::Maxwell3D::Regs::MaxConstBufferSize) {
                std::vector<u8> bytes(table.size);
                gpu_memory->ReadBlock(table.address, bytes.data(), bytes.size());
                std::ofstream dump(fmt::format("native-graphics-cbuf-{}-1.bin", static_cast<u32>(program)), std::ios::binary);
                dump.write(reinterpret_cast<const char*>(bytes.data()), bytes.size());
            }
        }
        if (program == Maxwell::ShaderType::Pixel && std::getenv("EDEN_NX2_SHADER_DUMP")) {
            static u32 gather_probes{};
            const auto mapped = [&](GPUVAddr address, u64 size) {
                return size != 0 && size - 1 <= std::numeric_limits<GPUVAddr>::max() - address &&
                       gpu_memory->IsWithinGPUAddressRange(address) &&
                       gpu_memory->IsWithinGPUAddressRange(address + size - 1) &&
                       gpu_memory->IsFullyMappedRange(address, size);
            };
            if (gather_probes < 8 && mapped(program_base, 0xc0)) {
                Shader::Ampere::Instruction gather;
                gpu_memory->ReadBlock(program_base + 0xb0, &gather, sizeof(gather));
                if (gather.Bits(0, 12) == 0xb63 && gather.Bits(79, 2) == 1) {
                    ++gather_probes;
                    const u32 bank = gather.Bits(54, 5);
                    const auto& regs = maxwell3d->regs;
                    const auto& buffers = maxwell3d->state.shader_stages[4].const_buffers;
                    LOG_WARNING(Shader, "Native gather provenance: program={:#x} stage=4 "
                                "bound_bank={} encoded_bank={} words={:08x} {:08x} {:08x} {:08x}",
                                program_base, texture_bound, bank, gather.words[0], gather.words[1],
                                gather.words[2], gather.words[3]);
                    if (bank >= buffers.size()) {
                        LOG_WARNING(Shader, "Native gather provenance: invalid bank {}", bank);
                    } else {
                        const auto& buffer = buffers[bank];
                        for (const u32 offset : {gather.Bits(40, 14) * 4, 0x170U}) {
                            if (!buffer.enabled || offset > buffer.size || buffer.size - offset < 4 ||
                                !mapped(buffer.address, u64{offset} + 4)) {
                                LOG_WARNING(Shader, "Native gather provenance: program={:#x} "
                                            "bank={} offset={:#x} unavailable enabled={} base={:#x} size={:#x}",
                                            program_base, bank, offset, buffer.enabled,
                                            buffer.address, buffer.size);
                                continue;
                            }
                            const u32 raw = gpu_memory->Read<u32>(buffer.address + offset);
                            const auto pair = Tegra::Texture::TexturePair(
                                raw, regs.sampler_binding == Maxwell::SamplerBinding::ViaHeaderBinding);
                            const GPUVAddr pool = regs.tex_header.Address();
                            const u64 descriptor_offset = u64{pair.first} * sizeof(Tegra::Texture::TICEntry);
                            if (pair.first > regs.tex_header.limit ||
                                descriptor_offset > std::numeric_limits<GPUVAddr>::max() - pool ||
                                !mapped(pool + descriptor_offset, sizeof(Tegra::Texture::TICEntry))) {
                                LOG_WARNING(Shader, "Native gather provenance: program={:#x} "
                                            "bank={} offset={:#x} handle={:#x} tic={} tsc={} "
                                            "unavailable pool={:#x} limit={}", program_base, bank,
                                            offset, raw, pair.first, pair.second, pool, regs.tex_header.limit);
                                continue;
                            }
                            Tegra::Texture::TICEntry entry;
                            gpu_memory->ReadBlock(pool + descriptor_offset, &entry, sizeof(entry));
                            LOG_WARNING(Shader, "Native gather provenance: program={:#x} bank={} "
                                        "base={:#x} size={:#x} offset={:#x} handle={:#x} tic={} tsc={} "
                                        "pool={:#x} limit={} raw={:016x} {:016x} {:016x} {:016x} "
                                        "format={} types={},{},{},{} swizzles={},{},{},{} srgb={} "
                                        "type={} header={} dimensions={}x{} texture={:#x}",
                                        program_base, bank, buffer.address, buffer.size, offset, raw,
                                        pair.first, pair.second, pool, regs.tex_header.limit,
                                        entry.raw[0], entry.raw[1], entry.raw[2], entry.raw[3],
                                        static_cast<u32>(entry.format.Value()), static_cast<u32>(entry.r_type.Value()),
                                        static_cast<u32>(entry.g_type.Value()), static_cast<u32>(entry.b_type.Value()),
                                        static_cast<u32>(entry.a_type.Value()), static_cast<u32>(entry.x_source.Value()),
                                        static_cast<u32>(entry.y_source.Value()), static_cast<u32>(entry.z_source.Value()),
                                        static_cast<u32>(entry.w_source.Value()), entry.srgb_conversion.Value(),
                                        static_cast<u32>(entry.texture_type.Value()), static_cast<u32>(entry.header_version.Value()),
                                        entry.Width(), entry.Height(), entry.Address());
                        }
                    }
                }
            }
        }
        InitializeNativeCode(std::move(lowered_native_));
    }
    const u64 local_size{sph.LocalMemorySize()};
    ASSERT(local_size <= (std::numeric_limits<u32>::max)());
    local_memory_size = static_cast<u32>(local_size) + sph.common3.shader_local_memory_crs_size;
    is_proprietary_driver = maxwell3d->GetNativeMacroEngine().native_turing || texture_bound == 2;
    has_hle_engine_state =
        maxwell3d->engine_state != Tegra::Engines::Maxwell3D::EngineHint::None;
}

u32 GraphicsEnvironment::ReadCbufValue(u32 cbuf_index, u32 cbuf_offset) {
    using RootTables = Tegra::Engines::Maxwell3D::RootTables;
    if (cbuf_index == RootTables::Bank &&
        !(snapshot ? snapshot->const_buffers[cbuf_index].enabled
                   : maxwell3d->state.shader_stages[stage_index].const_buffers[cbuf_index].enabled)) {
        // A detached stage owns the same table bytes the draw streams, never a live engine.
        std::optional<u32> word;
        if (snapshot) {
            const auto& bytes = snapshot->const_buffers[cbuf_index].bytes;
            if (!bytes.empty() && cbuf_offset % 4 == 0 && cbuf_offset <= bytes.size() - 4) {
                std::memcpy(&word.emplace(), bytes.data() + cbuf_offset, sizeof(u32));
            }
        } else if (Tegra::Nx2RootTables::on) {
            word = ReadRootTable<u32>(maxwell3d->root_tables, cbuf_offset);
        }
        // Before the first upload (or with root tables off), table 0 translated as the
        // ordinary disabled bank: an empty detached copy, or its prior live word in range.
        if (!word && cbuf_offset < RootTables::TableBytes) {
            if (snapshot && snapshot->const_buffers[cbuf_index].bytes.empty()) {
                word = 0;
            } else if (!snapshot && (!Tegra::Nx2RootTables::on || !maxwell3d->root_tables.loaded)) {
                const auto& cbuf = maxwell3d->state.shader_stages[stage_index].const_buffers[cbuf_index];
                word = cbuf_offset < cbuf.size ? gpu_memory->Read<u32>(cbuf.address + cbuf_offset) : 0;
            }
        }
        if (!word) {
            throw Shader::RuntimeError("Unloaded or invalid root-table word at {:#x}", cbuf_offset);
        }
        cbuf_values.emplace(MakeCbufKey(cbuf_index, cbuf_offset), *word);
        return *word;
    }
    u32 value{};
    if (snapshot) {
        const auto& cbuf{snapshot->const_buffers[cbuf_index]};
        ASSERT(cbuf.enabled);
        if (cbuf_offset < cbuf.size) {
            std::memcpy(&value, cbuf.bytes.data() + cbuf_offset, sizeof(value));
        }
    } else {
        const auto& cbuf{maxwell3d->state.shader_stages[stage_index].const_buffers[cbuf_index]};
        ASSERT(cbuf.enabled);
        if (cbuf_offset < cbuf.size) {
            value = gpu_memory->Read<u32>(cbuf.address + cbuf_offset);
        }
    }
    cbuf_values.emplace(MakeCbufKey(cbuf_index, cbuf_offset), value);
    return value;
}

std::optional<Shader::ReplaceConstant> GraphicsEnvironment::GetReplaceConstBuffer(u32 bank,
                                                                                  u32 offset) {
    if (!has_hle_engine_state) {
        return std::nullopt;
    }
    const u64 key = (static_cast<u64>(bank) << 32) | static_cast<u64>(offset);
    const auto& replace_table{snapshot ? snapshot->replace_table : maxwell3d->replace_table};
    auto it = replace_table.find(key);
    if (it == replace_table.end()) {
        return std::nullopt;
    }
    const auto converted_value = [](Tegra::Engines::Maxwell3D::HLEReplacementAttributeType name) {
        switch (name) {
        case Tegra::Engines::Maxwell3D::HLEReplacementAttributeType::BaseVertex:
            return Shader::ReplaceConstant::BaseVertex;
        case Tegra::Engines::Maxwell3D::HLEReplacementAttributeType::BaseInstance:
            return Shader::ReplaceConstant::BaseInstance;
        case Tegra::Engines::Maxwell3D::HLEReplacementAttributeType::DrawID:
            return Shader::ReplaceConstant::DrawID;
        default:
            UNREACHABLE();
        }
    }(it->second);
    cbuf_replacements.emplace(key, converted_value);
    return converted_value;
}

Shader::TextureType GraphicsEnvironment::ReadTextureType(u32 handle) {
    const auto entry{ReadTextureDescriptor(handle)};
    const Shader::TextureType result{ConvertTextureType(entry)};
    texture_types.emplace(handle, result);
    return result;
}

Shader::TexturePixelFormat GraphicsEnvironment::ReadTexturePixelFormat(u32 handle) {
    const auto entry{ReadTextureDescriptor(handle)};
    const Shader::TexturePixelFormat result(ConvertTexturePixelFormat(entry));
    texture_pixel_formats.emplace(handle, result);
    return result;
}

bool GraphicsEnvironment::IsTexturePixelFormatInteger(u32 handle) {
    return VideoCore::Surface::IsPixelFormatInteger(
        static_cast<VideoCore::Surface::PixelFormat>(ReadTexturePixelFormat(handle)));
}

u32 GraphicsEnvironment::ReadViewportTransformState() {
    viewport_transform_state = snapshot ? snapshot->viewport_scale_offset_enabled
                                        : maxwell3d->regs.viewport_scale_offset_enabled;
    return viewport_transform_state;
}

Tegra::Texture::TICEntry GraphicsEnvironment::ReadTextureDescriptor(u32 handle) {
    if (!snapshot) {
        const auto& regs{maxwell3d->regs};
        const bool via_header_index{regs.sampler_binding ==
                                    Maxwell::SamplerBinding::ViaHeaderBinding};
        return ReadTextureInfo(regs.tex_header.Address(), regs.tex_header.limit,
                               via_header_index, handle);
    }
    const u32 index{Tegra::Texture::TextureHeaderIndex(
        Tegra::Texture::TexturePair(handle, snapshot->via_header_index).first,
        static_cast<u32>(snapshot->texture_pool->size() - 1), snapshot->native_tiling)};
    // Past the pool or empty: what the attached environment answers (ReadTextureInfo).
    if (index >= snapshot->texture_pool->size()) {
        return NullTexture2D();
    }
    return TextureInfoOrNull2D((*snapshot->texture_pool)[index]);
}

// Runs on the GPU thread, before the environment is handed to a translation worker.
// - Constant buffers are copied whole: translation folds some of their values into the shader
//   (driver constants in bank 1, texture handles, indirect branch tables), and games reuse
//   uniform memory once the GPU is past the draw, so a later read could see another draw's data.
// - The texture pool is copied up to its limit, read like the attached path reads entries.
// - The viewport transform flag and the HLE macro replacements are copied.
bool GraphicsEnvironment::Detach(std::shared_ptr<const TexturePool>* late_pool) {
    // 8 MiB for a late translation: Ocarina of Time's pool has 33,068 entries, Mario Kart
    // World's 131,372; Orbitals' (524,288) costs about as much to copy as a translation.
    const u32 MaxTexturePoolEntries = late_pool != nullptr ? 1U << 18 : 1U << 15;
    const auto& regs{maxwell3d->regs};
    // Why a stage could not be detached, once per reason (GPU thread only).
    static bool logged_limit = false, logged_unmapped = false;
    if (regs.tex_header.limit >= MaxTexturePoolEntries) {
        if (!std::exchange(logged_limit, true)) {
            LOG_INFO(HW_GPU, "Shader stage not detached: texture pool limit {} >= {} entries",
                     regs.tex_header.limit, MaxTexturePoolEntries);
        }
        return false;
    }
    const GPUVAddr pool_address{regs.tex_header.Address()};
    const size_t pool_entries{size_t{regs.tex_header.limit} + 1};
    const size_t pool_size{pool_entries * sizeof(Tegra::Texture::TICEntry)};
    if (!gpu_memory->IsFullyMappedRange(pool_address, pool_size)) {
        if (!std::exchange(logged_unmapped, true)) {
            LOG_INFO(HW_GPU,
                     "Shader stage not detached: texture pool {:#x}+{:#x} ({} entries) is not "
                     "fully mapped",
                     pool_address, pool_size, pool_entries);
        }
        return false;
    }
    if (late_pool != nullptr && !*late_pool &&
        gpu_memory->IsMemoryDirty(pool_address, pool_size, VideoCommon::CacheType::All)) {
        return false;
    }
    const auto& live_buffers{maxwell3d->state.shader_stages[stage_index].const_buffers};
    if (late_pool != nullptr && std::ranges::any_of(live_buffers, [this](const auto& live) {
            return live.enabled && live.size != 0 &&
                   gpu_memory->IsMemoryDirty(
                       live.address,
                       (std::min)(live.size, static_cast<u32>(Maxwell::MaxConstBufferSize)) +
                           sizeof(u32),
                       VideoCommon::CacheType::All);
        })) {
        // Copying it could wait for the GPU, also for a buffer translation never reads.
        return false;
    }
    EngineSnapshot copy;
    copy.late = late_pool != nullptr;
    if (copy.late && *late_pool) {
        copy.texture_pool = *late_pool;
    } else {
        auto pool{std::make_shared<TexturePool>(pool_entries)};
        if (copy.late) {
            // No flush: ReadBlock would write back an image that lies over unused entries.
            gpu_memory->ReadBlockUnsafe(pool_address, pool->data(), pool_size);
        } else {
            gpu_memory->ReadBlock(pool_address, pool->data(), pool_size);
        }
        copy.texture_pool = std::move(pool);
        if (copy.late) {
            *late_pool = copy.texture_pool;
        }
    }
    for (size_t index = 0; index < live_buffers.size(); ++index) {
        const auto& live{live_buffers[index]};
        auto& copied{copy.const_buffers[index]};
        copied.enabled = live.enabled;
        if (!live.enabled || live.size == 0) {
            continue;
        }
        // The size register can exceed what a constant buffer holds; never copy more than that.
        copied.size = (std::min)(live.size, static_cast<u32>(Maxwell::MaxConstBufferSize));
        copied.bytes.resize(copied.size + sizeof(u32));
        gpu_memory->ReadBlockUnsafe(live.address, copied.bytes.data(), copied.bytes.size());
    }
    auto& bank = copy.const_buffers[Tegra::Engines::Maxwell3D::RootTables::Bank];
    if (!bank.enabled && Tegra::Nx2RootTables::on && maxwell3d->root_tables.loaded) {
        const auto& words = maxwell3d->root_tables.words;
        bank.bytes.resize(sizeof(words));
        std::memcpy(bank.bytes.data(), words.data(), sizeof(words));
    }
    copy.native_tiling = gpu_memory->UsesNativeTiling();
    copy.via_header_index = regs.sampler_binding == Maxwell::SamplerBinding::ViaHeaderBinding;
    copy.viewport_scale_offset_enabled = regs.viewport_scale_offset_enabled;
    if (has_hle_engine_state) {
        copy.replace_table = maxwell3d->replace_table;
    }
    snapshot = std::move(copy);
    maxwell3d = nullptr;
    return true;
}

size_t GraphicsEnvironment::SnapshotSizeBytes() const noexcept {
    if (!snapshot) {
        return 0;
    }
    size_t total{};
    for (const auto& cbuf : snapshot->const_buffers) {
        total += cbuf.bytes.size();
    }
    return total + snapshot->texture_pool->size() * sizeof(Tegra::Texture::TICEntry);
}

bool GraphicsEnvironment::IsCbufIndirectStorageBufferPointer(u32 index, u32 offset, u32 indirect) {
    if (snapshot && snapshot->late) {
        throw Shader::RuntimeError("Pointer table read by a late translation");
    }
    return GenericEnvironment::IsCbufIndirectStorageBufferPointer(index, offset, indirect);
}

ComputeEnvironment::ComputeEnvironment(Tegra::Engines::KeplerCompute& kepler_compute_,
                                       Tegra::MemoryManager& gpu_memory_, GPUVAddr program_base_,
                                       u32 start_address_,
                                       std::shared_ptr<const LoweredNativeCode> lowered_native_)
    : GenericEnvironment{gpu_memory_, program_base_, start_address_}, kepler_compute{
                                                                          &kepler_compute_} {
    const auto& qmd{kepler_compute->launch_description};
    stage = Shader::Stage::Compute;
    local_memory_size = qmd.local_pos_alloc + qmd.local_crs_alloc;
    texture_bound = kepler_compute->regs.tex_cb_index;
    is_proprietary_driver = texture_bound == 2;
    shared_memory_size = qmd.shared_alloc;
    workgroup_size = {qmd.block_dim_x, qmd.block_dim_y, qmd.block_dim_z};
    if (kepler_compute->IsNativeMode()) {
        initial_offset = sizeof(sph);
        // QMD word 50 is native high local allocation, not the Maxwell call/return stack.
        local_memory_high_size = qmd.local_crs_alloc;
        is_proprietary_driver = true;
        InitializeNativeCode(std::move(lowered_native_), 0);
        start_address = sizeof(sph);
    }
}

void CheckComputeHandleBanks(const Shader::Info& info) {
    constexpr u32 banks{static_cast<u32>(Tegra::Engines::KeplerCompute::NumConstBuffers)};
    const auto check{[](const auto& descriptors) {
        for (const auto& desc : descriptors) {
            // A handle program reads its words through the bounded constant buffer addresses.
            if (desc.handle_program != ~0U) {
                continue;
            }
            u32 bank{desc.cbuf_index};
            if constexpr (requires { desc.has_secondary; }) {
                if (desc.has_secondary) {
                    bank = (std::max)(bank, desc.secondary_cbuf_index);
                }
            }
            if (bank >= banks) {
                throw Shader::RuntimeError("Compute program reads a handle from constant buffer {}",
                                           bank);
            }
        }
    }};
    check(info.texture_buffer_descriptors);
    check(info.image_buffer_descriptors);
    check(info.texture_descriptors);
    check(info.image_descriptors);
}

u32 ComputeEnvironment::TextureBoundBuffer() const {
    // This accessor is used only for a bound texture, before the descriptor can be folded.
    // An explicit native bank is part of the program and cannot change with the register.
    const u32 bank{GenericEnvironment::TextureBoundBuffer()};
    if (bank >= Tegra::Engines::KeplerCompute::NumConstBuffers) {
        if (!lowered_native || lowered_native->texture_bound == ~0U) {
            refused_bound_buffer = bank;
        }
        throw Shader::RuntimeError("Compute program reads a bound handle from bank {}", bank);
    }
    return bank;
}

bool RetryComputeHandleBankRefusal(u32 refused, u32 current, u32 retries) {
    constexpr u32 MaxRetries = 4;
    return current != refused && current < Tegra::Engines::KeplerCompute::NumConstBuffers &&
           retries < MaxRetries;
}

u32 ComputeEnvironment::ReadCbufValue(u32 cbuf_index, u32 cbuf_offset) {
    const auto& qmd{kepler_compute->launch_description};
    if (cbuf_index >= qmd.const_buffer_config.size()) {
        // Banks 24-31 (the root tables, lowered to bank 17) exist on the 3D engine only.
        throw Shader::RuntimeError("Compute program reads constant buffer {}", cbuf_index);
    }
    ASSERT(((qmd.const_buffer_enable_mask.Value() >> cbuf_index) & 1) != 0);
    const auto& cbuf{qmd.const_buffer_config[cbuf_index]};
    u32 value{};
    if (cbuf_offset < cbuf.size) {
        value = gpu_memory->Read<u32>(cbuf.Address() + cbuf_offset);
    }
    cbuf_values.emplace(MakeCbufKey(cbuf_index, cbuf_offset), value);
    return value;
}

Shader::TextureType ComputeEnvironment::ReadTextureType(u32 handle) {
    const auto& regs{kepler_compute->regs};
    const auto& qmd{kepler_compute->launch_description};
    auto entry = ReadTextureInfo(regs.tic.Address(), regs.tic.limit, qmd.linked_tsc != 0, handle);
    const Shader::TextureType result{ConvertTextureType(entry)};
    texture_types.emplace(handle, result);
    return result;
}

Shader::TexturePixelFormat ComputeEnvironment::ReadTexturePixelFormat(u32 handle) {
    const auto& regs{kepler_compute->regs};
    const auto& qmd{kepler_compute->launch_description};
    auto entry = ReadTextureInfo(regs.tic.Address(), regs.tic.limit, qmd.linked_tsc != 0, handle);
    const Shader::TexturePixelFormat result(ConvertTexturePixelFormat(entry));
    texture_pixel_formats.emplace(handle, result);
    return result;
}

bool ComputeEnvironment::IsTexturePixelFormatInteger(u32 handle) {
    return VideoCore::Surface::IsPixelFormatInteger(
        static_cast<VideoCore::Surface::PixelFormat>(ReadTexturePixelFormat(handle)));
}

u32 ComputeEnvironment::ReadViewportTransformState() {
    return viewport_transform_state;
}

void FileEnvironment::Deserialize(std::ifstream& file, std::streamoff end) {
    u64 code_size{};
    u64 num_texture_types{};
    u64 num_texture_pixel_formats{};
    u64 num_cbuf_values{};
    u64 num_storage_pointer_types{};
    u64 num_cbuf_replacement_values{};
    file.read(reinterpret_cast<char*>(&code_size), sizeof(code_size))
        .read(reinterpret_cast<char*>(&num_texture_types), sizeof(num_texture_types))
        .read(reinterpret_cast<char*>(&num_texture_pixel_formats),
              sizeof(num_texture_pixel_formats))
        .read(reinterpret_cast<char*>(&num_cbuf_values), sizeof(num_cbuf_values))
        .read(reinterpret_cast<char*>(&num_storage_pointer_types),
              sizeof(num_storage_pointer_types))
        .read(reinterpret_cast<char*>(&num_cbuf_replacement_values),
              sizeof(num_cbuf_replacement_values))
        .read(reinterpret_cast<char*>(&local_memory_size), sizeof(local_memory_size))
        .read(reinterpret_cast<char*>(&texture_bound), sizeof(texture_bound))
        .read(reinterpret_cast<char*>(&start_address), sizeof(start_address))
        .read(reinterpret_cast<char*>(&read_lowest), sizeof(read_lowest))
        .read(reinterpret_cast<char*>(&read_highest), sizeof(read_highest))
        .read(reinterpret_cast<char*>(&viewport_transform_state), sizeof(viewport_transform_state))
        .read(reinterpret_cast<char*>(&stage), sizeof(stage));
    {
        // Every count and size must fit in the bytes left in the file, so a torn or garbage
        // record can't allocate for them (each entry is at least its key and value).
        const std::streamoff position{file.tellg()};
        const u64 left{position < end ? static_cast<u64>(end - position) : 0};
        const auto fits = [left](u64 count, u64 entry_bytes) {
            return count <= left / entry_bytes;
        };
        if (!fits(code_size, 1) ||
            !fits(num_texture_types, sizeof(u32) + sizeof(Shader::TextureType)) ||
            !fits(num_texture_pixel_formats, sizeof(u32) + sizeof(Shader::TexturePixelFormat)) ||
            !fits(num_cbuf_values, sizeof(u64) + sizeof(u32)) ||
            !fits(num_storage_pointer_types, sizeof(u64) + sizeof(u8)) ||
            !fits(num_cbuf_replacement_values, sizeof(u64) + sizeof(Shader::ReplaceConstant))) {
            throw std::ios_base::failure("Damaged pipeline cache record: a count past the file");
        }
    }
    code.resize(Common::DivCeil(code_size, sizeof(u64)));
    file.read(reinterpret_cast<char*>(code.data()), code_size);
    for (size_t i = 0; i < num_texture_types; ++i) {
        u32 key;
        Shader::TextureType type;
        file.read(reinterpret_cast<char*>(&key), sizeof(key))
            .read(reinterpret_cast<char*>(&type), sizeof(type));
        texture_types.emplace(key, type);
    }
    for (size_t i = 0; i < num_texture_pixel_formats; ++i) {
        u32 key;
        Shader::TexturePixelFormat format;
        file.read(reinterpret_cast<char*>(&key), sizeof(key))
            .read(reinterpret_cast<char*>(&format), sizeof(format));
        texture_pixel_formats.emplace(key, format);
    }
    for (size_t i = 0; i < num_cbuf_values; ++i) {
        u64 key;
        u32 value;
        file.read(reinterpret_cast<char*>(&key), sizeof(key))
            .read(reinterpret_cast<char*>(&value), sizeof(value));
        if (key == LocalMemoryHighKey) {
            if (local_memory_high_size || value > local_memory_size || value >= (1U << 20) ||
                local_memory_size - value >= (1U << 20)) {
                throw std::ios_base::failure("Invalid native local memory layout");
            }
            local_memory_high_size = value;
        } else {
            cbuf_values.emplace(key, value);
        }
    }
    for (size_t i = 0; i < num_storage_pointer_types; ++i) {
        u64 key;
        u8 value;
        file.read(reinterpret_cast<char*>(&key), sizeof(key))
            .read(reinterpret_cast<char*>(&value), sizeof(value));
        storage_pointer_types.emplace(key, value);
    }
    for (size_t i = 0; i < num_cbuf_replacement_values; ++i) {
        u64 key;
        Shader::ReplaceConstant value;
        file.read(reinterpret_cast<char*>(&key), sizeof(key))
            .read(reinterpret_cast<char*>(&value), sizeof(value));
        cbuf_replacements.emplace(key, value);
    }
    if (stage == Shader::Stage::Compute) {
        file.read(reinterpret_cast<char*>(&workgroup_size), sizeof(workgroup_size))
            .read(reinterpret_cast<char*>(&shared_memory_size), sizeof(shared_memory_size));
        initial_offset = Shader::Ampere::HasNativeAddressMap(code) ? sizeof(sph) : 0;
    } else {
        file.read(reinterpret_cast<char*>(&sph), sizeof(sph));
        initial_offset = sizeof(sph);
        if (stage == Shader::Stage::Geometry) {
            file.read(reinterpret_cast<char*>(&gp_passthrough_mask), sizeof(gp_passthrough_mask));
        }
        if (stage == Shader::Stage::Task || stage == Shader::Stage::Mesh) {
            file.read(reinterpret_cast<char*>(&mesh_registers), sizeof(mesh_registers))
                .read(reinterpret_cast<char*>(&mesh_primitive_header),
                      sizeof(mesh_primitive_header));
        }
    }
    // Native programs fold bank 1 reads as they did when they were built.
    is_proprietary_driver = texture_bound == 2 || Shader::Ampere::HasNativeAddressMap(code);
}

void FileEnvironment::Dump(u64 pipeline_hash, u64 shader_hash) {
    DumpImpl(pipeline_hash, shader_hash, code, read_highest, read_lowest, initial_offset, stage);
}

u32 FileEnvironment::TranslateProgramAddress(u32 address) const {
    if (const auto translated = Shader::Ampere::NativeProgramAddress(code, address)) return *translated;
    if (Shader::Ampere::HasNativeAddressMap(code))
        throw Shader::RuntimeError("Invalid cached native indirect branch address {:#x}", address);
    return address;
}

bool FileEnvironment::IsNativeProgram() const {
    return Shader::Ampere::HasNativeAddressMap(code);
}

std::vector<Shader::StoragePointerSlot> FileEnvironment::UnboundStoragePointerSlots() const {
    return UnboundStoragePointerSlotsOf(cbuf_values, storage_pointer_types);
}

std::vector<u64> FileEnvironment::MappedStoragePointerKeys() const {
    return MappedStoragePointerKeysOf(storage_pointer_types);
}

bool FileEnvironment::IsCbufStorageBufferPointer(u32 index, u32 offset) {
    const auto it = storage_pointer_types.find(MakeCbufKey(index, offset));
    if (it == storage_pointer_types.end()) {
        throw Shader::LogicError("Uncached storage pointer classification");
    }
    return it->second != 0;
}

bool FileEnvironment::HasNativeInstructions() const {
    return Shader::Ampere::HasNativeAddressMap(code);
}

bool FileEnvironment::IsCbufIndirectStorageBufferPointer(u32 index, u32 offset, u32 indirect) {
    const auto it = storage_pointer_types.find(MakeIndirectCbufKey(index, offset, indirect));
    if (it == storage_pointer_types.end()) {
        throw Shader::LogicError("Uncached storage pointer table classification");
    }
    return it->second != 0;
}

u64 FileEnvironment::ReadInstruction(u32 address) {
    if (address < read_lowest || address > read_highest) {
        throw Shader::LogicError("Out of bounds address {}", address);
    }
    return code[(address - read_lowest) / sizeof(u64)];
}

u32 FileEnvironment::ReadCbufValue(u32 cbuf_index, u32 cbuf_offset) {
    const auto it{cbuf_values.find(MakeCbufKey(cbuf_index, cbuf_offset))};
    if (it == cbuf_values.end()) {
        throw Shader::LogicError("Uncached read texture type");
    }
    return it->second;
}

Shader::TextureType FileEnvironment::ReadTextureType(u32 handle) {
    const auto it{texture_types.find(handle)};
    if (it == texture_types.end()) {
        throw Shader::LogicError("Uncached read texture type");
    }
    return it->second;
}

Shader::TexturePixelFormat FileEnvironment::ReadTexturePixelFormat(u32 handle) {
    const auto it{texture_pixel_formats.find(handle)};
    if (it == texture_pixel_formats.end()) {
        throw Shader::LogicError("Uncached read texture pixel format");
    }
    return it->second;
}

bool FileEnvironment::IsTexturePixelFormatInteger(u32 handle) {
    return VideoCore::Surface::IsPixelFormatInteger(
        static_cast<VideoCore::Surface::PixelFormat>(ReadTexturePixelFormat(handle)));
}

u32 FileEnvironment::ReadViewportTransformState() {
    return viewport_transform_state;
}

u32 FileEnvironment::LocalMemorySize() const {
    return local_memory_size;
}

u32 FileEnvironment::SharedMemorySize() const {
    return shared_memory_size;
}

u32 FileEnvironment::TextureBoundBuffer() const {
    return texture_bound;
}

std::array<u32, 3> FileEnvironment::WorkgroupSize() const {
    return workgroup_size;
}

std::optional<Shader::ReplaceConstant> FileEnvironment::GetReplaceConstBuffer(u32 bank,
                                                                              u32 offset) {
    const u64 key = (static_cast<u64>(bank) << 32) | static_cast<u64>(offset);
    auto it = cbuf_replacements.find(key);
    if (it == cbuf_replacements.end()) {
        return std::nullopt;
    }
    return it->second;
}

void SerializePipeline(std::span<const char> key, std::span<const GenericEnvironment* const> envs,
                       const std::filesystem::path& filename, u32 cache_version) {
    std::ofstream file;
    SerializePipeline(file, key, envs, filename, cache_version);
}

void SerializePipeline(std::ofstream& file, std::span<const char> key,
                       std::span<const GenericEnvironment* const> envs,
                       const std::filesystem::path& filename, u32 cache_version) {
    if (!file.is_open()) {
        file.clear();
        file.exceptions(std::ios::goodbit);
        file.open(filename, std::ios::binary | std::ios::ate | std::ios::app);
    }
    if (!file.is_open()) {
        // The records already in the file stay.
        LOG_ERROR(Common_Filesystem, "Failed to open pipeline cache file {}",
                  Common::FS::PathToUTF8String(filename));
        return;
    }
    // A record that could not be written whole is cut off; the ones before it stay.
    std::streamoff record_start{-1};
    try {
        file.exceptions(std::ofstream::failbit | std::ofstream::badbit);
        record_start = file.tellp();
        if (record_start == 0) {
            // Write header
            file.write(MAGIC_NUMBER.data(), MAGIC_NUMBER.size())
                .write(reinterpret_cast<const char*>(&cache_version), sizeof(cache_version));
        }
        if (!std::ranges::all_of(envs, &GenericEnvironment::CanBeSerialized)) {
            return;
        }
        record_start = file.tellp();
        const u32 num_envs{static_cast<u32>(envs.size())};
        file.write(reinterpret_cast<const char*>(&num_envs), sizeof(num_envs));
        for (const GenericEnvironment* const env : envs) {
            env->Serialize(file);
        }
        file.write(key.data(), key.size_bytes());
        file.flush();
    } catch (const std::ios_base::failure& e) {
        LOG_ERROR(Common_Filesystem, "{}", e.what());
        file.exceptions(std::ios::goodbit);
        file.close();
        std::error_code ec;
        if (record_start >= 0) {
            std::filesystem::resize_file(filename, static_cast<std::uintmax_t>(record_start), ec);
        }
        if (record_start < 0 || ec) {
            LOG_ERROR(Common_Filesystem, "Failed to cut a partial record off pipeline cache file {}",
                      Common::FS::PathToUTF8String(filename));
        }
    }
}

bool IsPipelineCacheHeader(const std::filesystem::path& filename, u32 oldest_cache_version,
                           u32 cache_version) {
    std::ifstream file(filename, std::ios::binary);
    std::array<char, 8> magic_number{};
    u32 file_version{};
    file.read(magic_number.data(), magic_number.size())
        .read(reinterpret_cast<char*>(&file_version), sizeof(file_version));
    return file && magic_number == MAGIC_NUMBER &&
           IsPipelineCacheVersionKept(file_version, oldest_cache_version, cache_version);
}

void LoadPipelines(
    std::stop_token stop_loading, const std::filesystem::path& filename, u32 oldest_cache_version,
    u32 expected_cache_version,
    Common::UniqueFunction<void, std::ifstream&, FileEnvironment> load_compute,
    Common::UniqueFunction<void, std::ifstream&, std::vector<FileEnvironment>> load_graphics,
    bool* unusable_file_left) {
    std::ifstream file(filename, std::ios::binary | std::ios::ate);
    if (!file.is_open()) {
        return;
    }
    // End of the last complete record: a damaged record (a crash or a full disk while it was
    // appended) and everything after it are cut off, the records before it stay.
    std::streamoff good_end{-1};
    const auto cut_back{[&](const char* what) {
        LOG_ERROR(Common_Filesystem, "Pipeline cache file {}: {}",
                  Common::FS::PathToUTF8String(filename), what);
        file.exceptions(std::ios::goodbit);
        file.close();
        std::error_code ec;
        if (good_end >= 0) {
            std::filesystem::resize_file(filename, static_cast<std::uintmax_t>(good_end), ec);
            if (!ec) {
                LOG_WARNING(Common_Filesystem,
                            "Pipeline cache cut back to its last complete record ({} bytes)",
                            good_end);
                return;
            }
        }
        if (!Common::FS::RemoveFile(filename)) {
            LOG_ERROR(Common_Filesystem, "Failed to delete pipeline cache file {}",
                      Common::FS::PathToUTF8String(filename));
        }
    }};
    try {
        file.exceptions(std::ifstream::failbit);
        const auto end{file.tellg()};
        file.seekg(0, std::ios::beg);

        std::array<char, 8> magic_number;
        u32 cache_version;
        file.read(magic_number.data(), magic_number.size())
            .read(reinterpret_cast<char*>(&cache_version), sizeof(cache_version));
        bool kept{magic_number == MAGIC_NUMBER &&
                  IsPipelineCacheVersionKept(cache_version, oldest_cache_version,
                                             expected_cache_version)};
        if (kept && cache_version != expected_cache_version) {
            // This build appends its records to the file, and an older build must not read
            // those (the kept range only promises that a newer build reads older records):
            // the header takes this build's version, which an older build deletes the file
            // for. A file that cannot take the stamp is not kept.
            std::fstream stamp(filename, std::ios::binary | std::ios::in | std::ios::out);
            stamp.seekp(static_cast<std::streamoff>(magic_number.size()));
            stamp.write(reinterpret_cast<const char*>(&expected_cache_version),
                        sizeof(expected_cache_version));
            stamp.flush();
            kept = static_cast<bool>(stamp);
            if (kept) {
                LOG_INFO(Common_Filesystem,
                         "Pipeline cache of version {} kept (now {}): its records are "
                         "translated again",
                         cache_version, expected_cache_version);
            } else {
                LOG_WARNING(Common_Filesystem,
                            "Pipeline cache {} could not be stamped with version {}",
                            Common::FS::PathToUTF8String(filename), expected_cache_version);
            }
        }
        if (!kept) {
            file.close();
            if (Common::FS::RemoveFile(filename)) {
                if (magic_number != MAGIC_NUMBER) {
                    LOG_ERROR(Common_Filesystem, "Invalid pipeline cache file");
                } else {
                    LOG_INFO(Common_Filesystem,
                             "Deleting pipeline cache of version {} (kept: {} to {})",
                             cache_version, oldest_cache_version, expected_cache_version);
                }
            } else {
                LOG_ERROR(Common_Filesystem,
                          "Invalid pipeline cache file and failed to delete it in \"{}\"",
                          Common::FS::PathToUTF8String(filename));
                if (unusable_file_left != nullptr) {
                    *unusable_file_left = true;
                }
            }
            return;
        }
        good_end = file.tellg();
        while (file.tellg() != end) {
            if (stop_loading.stop_requested()) {
                return;
            }
            u32 num_envs{};
            file.read(reinterpret_cast<char*>(&num_envs), sizeof(num_envs));
            // A graphics record holds at most Maxwell's 6 programs (VertexA and the 5 stages).
            if (num_envs == 0 || num_envs > 6) {
                throw std::ios_base::failure("Damaged pipeline cache record");
            }
            std::vector<FileEnvironment> envs(num_envs);
            try {
                for (FileEnvironment& env : envs) {
                    env.Deserialize(file, end);
                }
            } catch (const std::bad_alloc&) {
                // Counts within the file that still don't fit in memory: the record can't load.
                throw std::ios_base::failure("Pipeline cache record too large to load");
            }
            if (envs.front().ShaderStage() == Shader::Stage::Compute) {
                load_compute(file, std::move(envs.front()));
            } else {
                load_graphics(file, std::move(envs));
            }
            good_end = file.tellg();
        }
    } catch (const std::ios_base::failure& e) {
        // A record past the end of the file, or a count or size no record has. Exceptions from
        // the load callbacks (other than their reads past the end) are not a damaged record.
        cut_back(e.what());
    }
}

} // namespace VideoCommon
