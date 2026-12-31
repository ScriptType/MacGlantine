// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdlib>
#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "common/alignment.h"
#include "common/common_types.h"
#include "common/logging.h"
#include "shader_recompiler/shader_info.h"
#include "video_core/memory_manager.h"
#include "video_core/storage_table.h"

namespace VideoCommon {

/// Graphics root-aware programs supply a word reader. Other callers only need a guest base.
template <typename T, typename CbufAddress>
T ReadHandleConstant(Tegra::MemoryManager& memory, CbufAddress& source, u32 index, u32 offset) {
    if constexpr (requires { source(index, offset, T{}); }) {
        return source(index, offset, T{});
    } else {
        const GPUVAddr base = source(index);
        return base ? memory.Read<T>(base + offset) : T{};
    }
}

/// The address storage buffer `binding` of a shader has (its pointer word, through the table
/// entry for an indirect one); 0 when it has none. cbuf_address(index) is the bound constant
/// buffer's address, 0 when none is bound.
template <typename CbufAddress>
GPUVAddr StorageBufferPointer(const Shader::Info& info, u32 binding,
                              Tegra::MemoryManager& gpu_memory, CbufAddress& cbuf_address) {
    if (binding >= info.storage_buffers_descriptors.size()) {
        return 0;
    }
    const auto& descriptor{info.storage_buffers_descriptors[binding]};
    GPUVAddr base = ReadHandleConstant<u64>(gpu_memory, cbuf_address, descriptor.cbuf_index,
                                            descriptor.cbuf_offset);
    if (descriptor.indirect_offset == Shader::INDIRECT_CBUF_DESCRIPTOR) {
        return Shader::CbufDescriptorAddress(base);
    }
    if (base != 0 && descriptor.indirect_offset != ~0U) {
        const u64 entry = StorageTableEntry(gpu_memory, base, descriptor.indirect_offset);
        base = entry ? gpu_memory.Read<u64>(entry) : 0;
    }
    return base;
}

/// The texture handle a shader reads from a storage buffer, computed from the current constant
/// buffer and storage buffer words (Shader::Info::handle_programs). cbuf_address(index) is the
/// bound constant buffer's address, 0 when none is bound. Storage offsets are relative to the
/// buffer's address aligned down to ssbo_alignment, as the storage buffer pass makes them and
/// the buffer cache binds the buffer. element is the descriptor array element, for a program
/// computing one handle per element (HandleOp::Index).
template <typename CbufAddress>
u32 EvaluateTextureHandle(const Shader::Info& info, u32 program, Tegra::MemoryManager& gpu_memory,
                          u64 ssbo_alignment, CbufAddress&& cbuf_address, u32 element = 0) {
    return Shader::EvaluateHandleProgram(
               info.handle_programs[program],
               [&](u32 index, u32 offset) -> u32 {
                   return ReadHandleConstant<u32>(gpu_memory, cbuf_address, index, offset);
               },
               [&](u32 binding, u32 offset) -> u32 {
                   const GPUVAddr base{
                       StorageBufferPointer(info, binding, gpu_memory, cbuf_address)};
                   return base != 0
                              ? gpu_memory.Read<u32>(Common::AlignDown(base, ssbo_alignment) + offset)
                              : 0U;
               },
               element)
        .value_or(0U);
}

/// The handles of elements 0 to count - 1 of a descriptor array of handle program results (a
/// light table), as EvaluateTextureHandle computes each, passed to
/// output(element, handle). The constant buffer words and storage buffer bases the program reads
/// are read once for all the elements.
template <typename CbufAddress, typename Output>
void EvaluateTextureHandles(const Shader::Info& info, u32 program, Tegra::MemoryManager& gpu_memory,
                            u64 ssbo_alignment, CbufAddress&& cbuf_address, u32 count,
                            Output&& output) {
    struct CbufWord {
        u32 index;
        u32 offset;
        u32 value;
    };
    std::array<CbufWord, 16> words;
    size_t num_words{};
    std::array<GPUVAddr, Shader::Info::MAX_SSBOS> bases;
    static_assert(Shader::Info::MAX_SSBOS <= 64);
    u64 known_bases{}; // one bit per binding read so far
    const auto read_cbuf = [&](u32 index, u32 offset) -> u32 {
        for (size_t word = 0; word < num_words; ++word) {
            if (words[word].index == index && words[word].offset == offset) {
                return words[word].value;
            }
        }
        const u32 value = ReadHandleConstant<u32>(gpu_memory, cbuf_address, index, offset);
        if (num_words < words.size()) {
            words[num_words++] = {index, offset, value};
        }
        return value;
    };
    const auto read_storage = [&](u32 binding, u32 offset) -> u32 {
        if (binding >= bases.size()) {
            return 0U;
        }
        if ((known_bases & (u64{1} << binding)) == 0) {
            bases[binding] = StorageBufferPointer(info, binding, gpu_memory, cbuf_address);
            known_bases |= u64{1} << binding;
        }
        return bases[binding] != 0
                   ? gpu_memory.Read<u32>(Common::AlignDown(bases[binding], ssbo_alignment) +
                                          offset)
                   : 0U;
    };
    for (u32 element = 0; element < count; ++element) {
        output(element, Shader::EvaluateHandleProgram(info.handle_programs[program], read_cbuf,
                                                      read_storage, element)
                            .value_or(0U));
    }
}

/// Whether a texture descriptor is a handle table: an array of handle program results the shader
/// indexes per invocation (only with handle table arrays), also when the descriptor limits cut
/// it to one element (is_descriptor_array).
[[nodiscard]] inline bool IsHandleTable(const Shader::TextureDescriptor& desc) {
    return desc.handle_program != ~0U && (desc.count > 1 || desc.is_descriptor_array);
}

/// Logs what the elements of a handle table bind, whenever that changes, for the first lines
/// (the binding oracle of light tables): how many distinct textures and, for each, the
/// TIC index with the first element holding it and what it binds (format, size, depth-comparable
/// or nulled). Off unless EDEN_NX2_HANDLE_TABLE_NOTES is set (to the line budget, a number; 256
/// otherwise), so draws don't gather the tables.
class HandleTableNotes {
public:
    struct Element {
        u32 tic;
        std::string what;
    };

    [[nodiscard]] static bool Wanted() noexcept {
        return max_lines > 0 && lines.load(std::memory_order_relaxed) < max_lines;
    }

    static void Note(u64 key, std::span<const Element> elements) {
        std::vector<std::pair<u32, u32>> distinct; // (tic, first element)
        for (u32 element = 0; element < elements.size(); ++element) {
            if (std::ranges::none_of(distinct, [&](const auto& entry) {
                    return entry.first == elements[element].tic;
                })) {
                distinct.emplace_back(elements[element].tic, element);
            }
        }
        std::string signature;
        for (const auto& [tic, element] : distinct) {
            signature += fmt::format("{}:{};", tic, elements[element].what);
        }
        {
            std::scoped_lock lock{mutex};
            auto& last{seen[key]};
            if (last == signature) {
                return;
            }
            last = std::move(signature);
        }
        if (lines.fetch_add(1, std::memory_order_relaxed) >= max_lines) {
            return;
        }
        std::string list;
        for (size_t i = 0; i < distinct.size() && i < 16; ++i) {
            list += fmt::format(" tic{}@{} {}", distinct[i].first, distinct[i].second,
                                elements[distinct[i].second].what);
        }
        LOG_INFO(Render_Vulkan, "Handle table {:016x}: {} elements, {} distinct:{}{}", key,
                 elements.size(), distinct.size(), list, distinct.size() > 16 ? " ..." : "");
    }

private:
    inline static const int max_lines{[] {
        const char* const value = std::getenv("EDEN_NX2_HANDLE_TABLE_NOTES");
        if (value == nullptr) {
            return 0;
        }
        const int lines = std::atoi(value);
        return lines > 1 ? lines : 256;
    }()};
    inline static std::atomic<int> lines{};
    inline static std::mutex mutex;
    inline static std::unordered_map<u64, std::string> seen;
};

/// Whether texture descriptor `desc`'s handle word (element `index`) is where a storage buffer of
/// the same program keeps its address. The translation falls back to such a word when the shader
/// loads the handle per invocation, which no draw-time evaluation can give (a light's texture
/// read in a clustered light loop: OoT's water, c0[0x520]). Its low bits then name an unrelated
/// texture, a different one whenever the game moves the buffer (every frame for a
/// double-buffered one, so the surface flickers). Such a handle binds no texture.
[[nodiscard]] inline bool HandleIsStoragePointer(const Shader::Info& info,
                                                 const Shader::TextureDescriptor& desc,
                                                 u32 index) {
    if (desc.handle_program != ~0U) {
        return false;
    }
    if (desc.handle_is_pointer_word) {
        // The translation saw the word dereferenced, also when no storage buffer binds it (a
        // capture that saw the pointer null). Only set with handle table arrays.
        return true;
    }
    if (desc.has_secondary) {
        return false;
    }
    const u32 offset = desc.cbuf_offset + (index << desc.size_shift);
    return std::ranges::any_of(info.storage_buffers_descriptors, [&](const auto& storage) {
        return storage.cbuf_index == desc.cbuf_index && offset >= storage.cbuf_offset &&
               offset - storage.cbuf_offset < sizeof(u64);
    });
}

/// Whether any texture handle of the program is a storage buffer's address word
/// (HandleIsStoragePointer). Pipelines compute it once, so draws check one flag per stage.
[[nodiscard]] inline bool HasStoragePointerHandle(const Shader::Info& info) {
    return std::ranges::any_of(info.texture_descriptors, [&](const auto& desc) {
        for (u32 index = 0; index < desc.count; ++index) {
            if (HandleIsStoragePointer(info, desc, index)) {
                return true;
            }
        }
        return false;
    });
}

/// A texture handle no table holds: the texture cache binds its null view and sampler.
inline constexpr std::pair<u32, u32> NULL_TEXTURE_HANDLE{~0U, ~0U};

} // namespace VideoCommon
