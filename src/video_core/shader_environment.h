// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2021 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <array>
#include <cstring>
#include <filesystem>
#include <iosfwd>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <type_traits>
#include "common/container/unordered_map.h"
#include <vector>

#include "common/common_types.h"
#include "common/polyfill_thread.h"
#include "common/unique_function.h"
#include "shader_recompiler/environment.h"
#include "video_core/engines/maxwell_3d.h"
#include "video_core/host1x/gpu_device_memory_manager.h"

namespace Tegra {
class Memorymanager;
}

namespace VideoCommon {

/// Root-table words are engine state, not guest addresses. The caller first checks that
/// bank 17 is unbound. Slots are word-aligned, not necessarily qword-aligned.
template <typename T>
[[nodiscard]] std::optional<T> ReadRootTable(const Tegra::Engines::Maxwell3D::RootTables& tables,
                                             u32 offset) noexcept {
    static_assert(std::is_same_v<T, u32> || std::is_same_v<T, u64>);
    if (!tables.loaded || offset % sizeof(u32) || offset > sizeof(tables.words) - sizeof(T)) {
        return std::nullopt;
    }
    T value;
    std::memcpy(&value, tables.words.data() + offset / sizeof(u32), sizeof(value));
    return value;
}

/// A native (Switch 2) program after capture and lowering to Maxwell code. The shader cache keeps
/// it so the environments built for the program's pipelines don't capture and lower it again.
struct LoweredNativeCode {
    /// Shader header, lowered instructions with Maxwell scheduling words, then the native
    /// address map (what the environment's `code` used to be filled with).
    std::vector<u64> code;
    /// Words of `code` up to the end of the lowered instructions (the address map follows).
    size_t instruction_words{};
    /// Bytes of the native program that were read, header included.
    size_t source_size{};
    /// Constant buffer holding the texture handles if the program requires one, otherwise ~0U
    /// (the engine's register value is used).
    u32 texture_bound = ~0U;
};

/// A native compute program read from a game file (shader precache), lowered as
/// GenericEnvironment::LowerNativeCode lowers one captured from guest memory: no dumps, no
/// overrides, and its own address, which a captured program knows, is 0. Null when the bytes
/// are no complete program or the lowering rejects it.
[[nodiscard]] std::shared_ptr<const LoweredNativeCode> LowerNativeComputeFile(
    std::span<const u8> native_code);

/// Bytes before the instructions of a native graphics program: the program header, then padding.
inline constexpr size_t NativeGraphicsHeaderBytes = 128;

/// A native task, mesh or fragment program read from a game file (shader precache), lowered as
/// GraphicsEnvironment lowers one captured from guest memory, with the same differences as
/// LowerNativeComputeFile. `native_program`: its header (NativeGraphicsHeaderBytes), then its
/// instructions.
[[nodiscard]] std::shared_ptr<const LoweredNativeCode> LowerNativeGraphicsFile(
    std::span<const u8> native_program);

/// The program hash GenericEnvironment::Analyze gives a native program with this lowered code.
[[nodiscard]] u64 NativeProgramHash(const LoweredNativeCode& lowered);

/// SET_MESH_INIT_SHADER as task and mesh programs are translated and keyed with it: the register
/// while a task program is bound, 0 for a mesh program without one.
[[nodiscard]] u32 MeshInitRegister(const Tegra::Engines::Maxwell3D::Regs& regs) noexcept;

/// The lowering refused a native program for what its own bytes say: the same bytes, address and slot are refused again (ShaderCache::Refused).
class NativeProgramRefused : public Shader::RuntimeError {
public:
    template <typename... Args>
    explicit NativeProgramRefused(size_t source_size_, const char* message, Args&&... args)
        : Shader::RuntimeError{message, std::forward<Args>(args)...}, source_size{source_size_} {}
    size_t source_size; ///< Bytes read from its first one. 0: they do not say it alone (the capture met the end of a mapping)
};

class GenericEnvironment : public Shader::Environment {
public:
    explicit GenericEnvironment() = default;
    explicit GenericEnvironment(Tegra::MemoryManager& gpu_memory_, GPUVAddr program_base_,
                                u32 start_address_);

    ~GenericEnvironment() override;

    [[nodiscard]] u32 TextureBoundBuffer() const override;

    [[nodiscard]] u32 LocalMemorySize() const final;
    [[nodiscard]] std::optional<u32> LocalMemoryHighSize() const final {
        return local_memory_high_size;
    }

    [[nodiscard]] u32 SharedMemorySize() const final;

    [[nodiscard]] std::array<u32, 3> WorkgroupSize() const final;

    [[nodiscard]] u64 ReadInstruction(u32 address) final;

    [[nodiscard]] u32 TranslateProgramAddress(u32 address) const override;

    [[nodiscard]] bool IsNativeProgram() const override;

    [[nodiscard]] bool IsCbufStorageBufferPointer(u32 index, u32 offset) override;

    [[nodiscard]] bool HasNativeInstructions() const override;

    [[nodiscard]] bool IsCbufIndirectStorageBufferPointer(u32 index, u32 offset,
                                                          u32 indirect) override;

    [[nodiscard]] std::vector<Shader::StoragePointerSlot> UnboundStoragePointerSlots() const override;

    [[nodiscard]] std::vector<u64> MappedStoragePointerKeys() const override;

    /// Whether no mapping change since `generation` reached a storage pointer translation
    /// classified: its answers are then those of that moment, whenever a worker asked. False
    /// with a pointer table entry, or when the changes are not known any more. GPU thread.
    [[nodiscard]] bool StoragePointersUnchangedSince(u64 generation) const;

    /// Answers the classification of these keys (see MappedStoragePointerKeys) as storage buffer
    /// pointers, whatever the slots hold now; called before the program is translated
    void KeepStoragePointers(std::span<const u64> keys);

    [[nodiscard]] std::optional<u64> Analyze();

    /// Draw prep (store-free proof): the program's instructions as Analyze or the lowering found
    /// them, addresses [begin, end) (header excluded, scheduling words included), `code[0]` at
    /// address `base`. Nullopt when neither did.
    struct InstructionWords {
        std::span<const u64> code;
        u32 base;
        u32 begin;
        u32 end;
    };
    [[nodiscard]] std::optional<InstructionWords> AnalyzedInstructions() const;

    void SetCachedSize(size_t size_bytes);

    [[nodiscard]] size_t CachedSizeWords() const noexcept;

    [[nodiscard]] size_t CachedSizeBytes() const noexcept;

    [[nodiscard]] size_t ReadSizeBytes() const noexcept;

    [[nodiscard]] size_t SourceSizeBytes() const noexcept {
        return native_source_size;
    }

    [[nodiscard]] const std::shared_ptr<const LoweredNativeCode>& LoweredNative() const noexcept {
        return lowered_native;
    }

    [[nodiscard]] bool CanBeSerialized() const noexcept;

    [[nodiscard]] u64 CalculateHash() const;

    void Dump(u64 pipeline_hash, u64 shader_hash) override;

    void Serialize(std::ofstream& file) const;

    bool HasHLEMacroState() const override {
        return has_hle_engine_state;
    }

protected:
    std::optional<u64> TryFindSize();

    /// Adopts an already lowered native program, or captures and lowers it when there is none.
    void InitializeNativeCode(std::shared_ptr<const LoweredNativeCode> lowered,
                              u32 source_header_size = 128);
    std::shared_ptr<const LoweredNativeCode> LowerNativeCode(u32 source_header_size);
    size_t native_source_size{};
    std::shared_ptr<const LoweredNativeCode> lowered_native;

    Tegra::Texture::TICEntry ReadTextureInfo(GPUVAddr tic_addr, u32 tic_limit,
                                             bool via_header_index, u32 raw);

    Tegra::MemoryManager* gpu_memory{};
    GPUVAddr program_base{};

    std::vector<u64> code;
    ::Common::unordered_map<u32, Shader::TextureType> texture_types;
    ::Common::unordered_map<u32, Shader::TexturePixelFormat> texture_pixel_formats;
    ::Common::unordered_map<u64, u32> cbuf_values;
    ::Common::unordered_map<u64, u8> storage_pointer_types; ///< IsCbufStorageBufferPointer answers
    ::Common::unordered_map<u64, Shader::ReplaceConstant> cbuf_replacements;

    u32 local_memory_size{};
    u32 local_memory_high_size{};
    u32 texture_bound{};
    u32 shared_memory_size{};
    std::array<u32, 3> workgroup_size{};

    u32 read_lowest = (std::numeric_limits<u32>::max)();
    u32 read_highest = 0;

    u32 cached_lowest = (std::numeric_limits<u32>::max)();
    u32 cached_highest = 0;
    u32 initial_offset = 0;

    u32 viewport_transform_state = 1;

    bool has_unbound_instructions = false;
    bool has_hle_engine_state = false;
};

class GraphicsEnvironment final : public GenericEnvironment {
public:
    explicit GraphicsEnvironment() = default;
    explicit GraphicsEnvironment(Tegra::Engines::Maxwell3D& maxwell3d_,
                                 Tegra::MemoryManager& gpu_memory_,
                                 Tegra::Engines::Maxwell3D::Regs::ShaderType program,
                                 GPUVAddr program_base_, u32 start_address_,
                                 std::shared_ptr<const LoweredNativeCode> lowered_native_ = {});

    ~GraphicsEnvironment() override = default;

    u32 ReadCbufValue(u32 cbuf_index, u32 cbuf_offset) override;

    Shader::TextureType ReadTextureType(u32 handle) override;

    Shader::TexturePixelFormat ReadTexturePixelFormat(u32 handle) override;

    bool IsTexturePixelFormatInteger(u32 handle) override;

    u32 ReadViewportTransformState() override;

    std::optional<Shader::ReplaceConstant> GetReplaceConstBuffer(u32 bank, u32 offset) override;

    using TexturePool = std::vector<Tegra::Texture::TICEntry>;

    /// Copies what translation reads from the 3D engine and stops using the engine, so the
    /// program can be translated on a worker thread while the GPU thread waits. Returns
    /// false, leaving the environment unchanged, when the texture pool is larger than the copy
    /// bound or not fully mapped.
    /// `late_pool`: the GPU thread will not wait. The pipeline's stages share one copy of the
    /// pool (made for the first, null before), which may be larger. Neither the pool nor
    /// a constant buffer may have GPU writes pending (the copy never flushes or waits), and a pointer table, whose entries are in guest
    /// memory, throws.
    [[nodiscard]] bool Detach(std::shared_ptr<const TexturePool>* late_pool = nullptr);

    /// Frees the copies Detach made: the translation is over, only Serialize may follow.
    void ReleaseSnapshot() noexcept {
        snapshot.reset();
    }

    [[nodiscard]] bool IsCbufIndirectStorageBufferPointer(u32 index, u32 offset,
                                                          u32 indirect) override;

    /// Bytes of constant buffer and texture descriptor contents copied by Detach (0 if not
    /// detached).
    [[nodiscard]] size_t SnapshotSizeBytes() const noexcept;

private:
    /// The 3D engine state a detached environment reads instead of the engine.
    struct EngineSnapshot {
        struct ConstBuffer {
            bool enabled{};
            u32 size{};
            /// Contents when the environment was detached, one word longer than `size` so a
            /// read at any offset below `size` stays inside the copy.
            std::vector<u8> bytes;
        };
        std::array<ConstBuffer, Tegra::Engines::Maxwell3D::Regs::MaxConstBuffers> const_buffers;

        /// Texture descriptors (TIC entries 0 to the pool limit) when the environment was
        /// detached.
        std::shared_ptr<const TexturePool> texture_pool;
        bool late{};
        bool native_tiling{};
        bool via_header_index{};

        u32 viewport_scale_offset_enabled{};
        ::Common::unordered_map<u64, Tegra::Engines::Maxwell3D::HLEReplacementAttributeType>
            replace_table;
    };

    /// Texture descriptor (TIC entry) of a texture handle, from the engine or the snapshot.
    Tegra::Texture::TICEntry ReadTextureDescriptor(u32 handle);

    Tegra::Engines::Maxwell3D* maxwell3d{};
    size_t stage_index{};
    std::optional<EngineSnapshot> snapshot;
};

class ComputeEnvironment final : public GenericEnvironment {
public:
    explicit ComputeEnvironment() = default;
    explicit ComputeEnvironment(Tegra::Engines::KeplerCompute& kepler_compute_,
                                Tegra::MemoryManager& gpu_memory_, GPUVAddr program_base_,
                                u32 start_address_,
                                std::shared_ptr<const LoweredNativeCode> lowered_native_ = {});

    ~ComputeEnvironment() override = default;

    [[nodiscard]] u32 TextureBoundBuffer() const override;
    [[nodiscard]] std::optional<u32> RefusedBoundBuffer() const {
        return refused_bound_buffer;
    }

    u32 ReadCbufValue(u32 cbuf_index, u32 cbuf_offset) override;

    Shader::TextureType ReadTextureType(u32 handle) override;

    Shader::TexturePixelFormat ReadTexturePixelFormat(u32 handle) override;

    bool IsTexturePixelFormatInteger(u32 handle) override;

    u32 ReadViewportTransformState() override;

    std::optional<Shader::ReplaceConstant> GetReplaceConstBuffer(
        [[maybe_unused]] u32 bank, [[maybe_unused]] u32 offset) override {
        return std::nullopt;
    }

private:
    Tegra::Engines::KeplerCompute* kepler_compute{};
    // Set only by a bound handle read, never by a bindless or secondary descriptor.
    mutable std::optional<u32> refused_bound_buffer;
};

/// Refuse descriptor banks outside compute's smaller set before dispatch reads their handles.
void CheckComputeHandleBanks(const Shader::Info& info);

[[nodiscard]] bool RetryComputeHandleBankRefusal(u32 refused, u32 current, u32 retries);

class FileEnvironment final : public Shader::Environment {
public:
    FileEnvironment() = default;
    ~FileEnvironment() override = default;

    FileEnvironment& operator=(FileEnvironment&&) noexcept = default;
    FileEnvironment(FileEnvironment&&) noexcept = default;

    FileEnvironment& operator=(const FileEnvironment&) = delete;
    FileEnvironment(const FileEnvironment&) = delete;

    /// Reads one environment of a pipeline cache record. `end`: the file's end; a count or size
    /// that can't fit in the bytes left throws std::ios_base::failure (a damaged record).
    void Deserialize(std::ifstream& file, std::streamoff end);

    [[nodiscard]] u64 ReadInstruction(u32 address) override;

    [[nodiscard]] u32 TranslateProgramAddress(u32 address) const override;

    [[nodiscard]] bool IsNativeProgram() const override;

    [[nodiscard]] bool IsCbufStorageBufferPointer(u32 index, u32 offset) override;

    [[nodiscard]] bool HasNativeInstructions() const override;

    [[nodiscard]] bool IsCbufIndirectStorageBufferPointer(u32 index, u32 offset,
                                                          u32 indirect) override;

    [[nodiscard]] std::vector<Shader::StoragePointerSlot> UnboundStoragePointerSlots() const override;

    [[nodiscard]] std::vector<u64> MappedStoragePointerKeys() const override;

    [[nodiscard]] u32 ReadCbufValue(u32 cbuf_index, u32 cbuf_offset) override;

    [[nodiscard]] Shader::TextureType ReadTextureType(u32 handle) override;

    [[nodiscard]] Shader::TexturePixelFormat ReadTexturePixelFormat(u32 handle) override;

    [[nodiscard]] bool IsTexturePixelFormatInteger(u32 handle) override;

    [[nodiscard]] u32 ReadViewportTransformState() override;

    [[nodiscard]] u32 LocalMemorySize() const override;
    [[nodiscard]] std::optional<u32> LocalMemoryHighSize() const override {
        return IsNativeProgram() ? local_memory_high_size : std::optional<u32>{0};
    }

    [[nodiscard]] u32 SharedMemorySize() const override;

    [[nodiscard]] u32 TextureBoundBuffer() const override;

    [[nodiscard]] std::array<u32, 3> WorkgroupSize() const override;

    [[nodiscard]] std::optional<Shader::ReplaceConstant> GetReplaceConstBuffer(u32 bank,
                                                                               u32 offset) override;

    [[nodiscard]] bool HasHLEMacroState() const override {
        return cbuf_replacements.size() != 0;
    }

    void Dump(u64 pipeline_hash, u64 shader_hash) override;

private:
    std::vector<u64> code;
    ::Common::unordered_map<u32, Shader::TextureType> texture_types;
    ::Common::unordered_map<u32, Shader::TexturePixelFormat> texture_pixel_formats;
    ::Common::unordered_map<u64, u32> cbuf_values;
    ::Common::unordered_map<u64, u8> storage_pointer_types;
    ::Common::unordered_map<u64, Shader::ReplaceConstant> cbuf_replacements;
    std::array<u32, 3> workgroup_size{};
    u32 local_memory_size{};
    std::optional<u32> local_memory_high_size;
    u32 shared_memory_size{};
    u32 texture_bound{};
    u32 read_lowest{};
    u32 read_highest{};
    u32 initial_offset{};
    u32 viewport_transform_state = 1;
};

void SerializePipeline(std::span<const char> key, std::span<const GenericEnvironment* const> envs,
                       const std::filesystem::path& filename, u32 cache_version);
/// `file` stays open for the next record (opened here when it is not): opening it for every
/// record took a loaded machine about a minute at shutdown. Every record is flushed.
void SerializePipeline(std::ofstream& file, std::span<const char> key,
                       std::span<const GenericEnvironment* const> envs,
                       const std::filesystem::path& filename, u32 cache_version);

template <typename Key, typename Envs>
    requires std::is_trivially_copyable_v<Key>
        && std::has_unique_object_representations_v<Key>
void SerializePipeline(const Key& key, const Envs& envs, const std::filesystem::path& filename, u32 cache_version) {
    SerializePipeline(std::span(reinterpret_cast<const char*>(&key), sizeof(key)), std::span(envs.data(), envs.size()), filename, cache_version);
}

template <typename Key, typename Envs>
    requires std::is_trivially_copyable_v<Key>
        && std::has_unique_object_representations_v<Key>
void SerializePipeline(std::ofstream& file, const Key& key, const Envs& envs, const std::filesystem::path& filename, u32 cache_version) {
    SerializePipeline(file, std::span(reinterpret_cast<const char*>(&key), sizeof(key)), std::span(envs.data(), envs.size()), filename, cache_version);
}

/// A pipeline cache file is kept when its version lies in [oldest, current]: `oldest` is the
/// first version that wrote records a build of `current` reads and uses as it would its own
/// (the caller's rule for raising it is at its version constants). A file of an older or of
/// a newer version is deleted. LoadPipelines stamps a kept file with `current`, so the header
/// is the newest version that loaded (and may have appended to) the file.
[[nodiscard]] constexpr bool IsPipelineCacheVersionKept(u32 file_version, u32 oldest_cache_version,
                                                        u32 cache_version) noexcept {
    return file_version >= oldest_cache_version && file_version <= cache_version;
}

/// The file starts with a complete pipeline cache header (magic number, version) of a version
/// LoadPipelines keeps.
[[nodiscard]] bool IsPipelineCacheHeader(const std::filesystem::path& filename,
                                         u32 oldest_cache_version, u32 cache_version);

/// Loads the records of a pipeline cache file. A file whose version is not kept
/// (IsPipelineCacheVersionKept) is deleted; the records of an older kept one are loaded like
/// the build's own. `unusable_file_left` is set when a file that is not kept could not be
/// deleted: the caller must not append records to it.
void LoadPipelines(std::stop_token stop_loading, const std::filesystem::path& filename,
                   u32 oldest_cache_version, u32 expected_cache_version,
    Common::UniqueFunction<void, std::ifstream&, FileEnvironment> load_compute,
    Common::UniqueFunction<void, std::ifstream&, std::vector<FileEnvironment>> load_graphics,
    bool* unusable_file_left = nullptr);

} // namespace VideoCommon
