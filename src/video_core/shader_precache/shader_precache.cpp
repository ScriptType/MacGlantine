// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <mutex>
#include <optional>
#include <unordered_map>
#include <unordered_set>

#include "common/cityhash.h"
#include "common/logging.h"
#include "core/file_sys/romfs.h"
#include "core/file_sys/vfs/vfs.h"
#include "shader_recompiler/exception.h"
#include "shader_recompiler/frontend/ampere/program_address_map.h"
#include "video_core/shader_environment.h"
#include "video_core/shader_precache/shader_archives.h"
#include "video_core/shader_precache/shader_precache.h"

namespace VideoCommon::ShaderPrecache {
namespace {

std::mutex mutex;
std::function<GameFiles()> game_files;
std::atomic<bool> skip_requested{false};

// 4: task/mesh sections of 3 could hold pipelines as failed that had only been in flight next
// to a compile that took the compiler service down (before the size rule kept that one away).
// 5: more file formats and the add-on packages are read. A new reader needs a new number: a
// complete marker keeps the step from ever looking at the files again.
// 6: NDSR packs and the shader archives of The Duskbloods are read, and compute programs are built with their own constants.
constexpr std::array<char, 8> MarkerMagic{'n', 'x', '2', 'p', 'r', 'e', 'c', '6'};
// Lists longer than these are a damaged marker.
constexpr u32 MaxMarkerEntries = 1U << 20;
constexpr u32 MaxMarkerMeshStates = 64;
// A constant block larger than this is a control section read wrong (seen: up to 768 bytes).
constexpr u32 MaxConstantBytes = 1U << 16;
// A shader container larger than this is not read (a damaged RomFS entry must not take the
// memory of the start); the largest seen is 0.2 GB.
constexpr u64 MaxGameFileBytes = 1ULL << 30;

// The programs of all files kept for the builds take at most this much (the most seen: 62 MiB).
constexpr u64 MaxProgramBytes = 512ULL << 20;
// Reasons for unread parts that are logged, the most frequent first.
constexpr size_t MaxLoggedReasons = 3;

struct Cancelled {};

void ListFiles(const FileSys::VirtualDir& dir, const std::string& prefix,
               std::vector<GameFile>& out) {
    for (const auto& file : dir->GetFiles()) {
        std::string path = prefix + file->GetName();
        const GameFileKind kind = ClassifyGameFile(path);
        if (kind == GameFileKind::Other) {
            continue;
        }
        out.push_back(GameFile{.path = std::move(path),
                               .file = file,
                               .dictionaries = kind == GameFileKind::ZstdDictionaries,
                               .effect = kind == GameFileKind::Effect});
    }
    for (const auto& sub : dir->GetSubdirectories()) {
        ListFiles(sub, prefix + sub->GetName() + '/', out);
    }
}

/// The stored part of a compute program's own constants: apart from the code (BAHS) or in it.
std::span<const u8> ComputeConstants(const ShaderRecord& record) {
    std::array<u32, 2> extent; // size, offset
    std::memcpy(extent.data(), record.control.data() + 60, sizeof(extent));
    const auto [size, offset] = extent;
    if (size > MaxConstantBytes) {
        return {};
    }
    const std::span<const u8> stored{!record.constants.empty() ? record.constants
                                     : offset < record.code.size() ? record.code.subspan(offset)
                                                                   : std::span<const u8>{}};
    return stored.first((std::min<size_t>)(size, stored.size()));
}

} // Anonymous namespace

bool Enabled() {
    static const bool on = [] {
        // On unless EDEN_NX2_PRECACHE=0.
        const char* const value = std::getenv("EDEN_NX2_PRECACHE");
        return value == nullptr || value[0] != '0';
    }();
    return on;
}

void SetGameFiles(std::function<GameFiles()> open) {
    std::scoped_lock lock{mutex};
    game_files = std::move(open);
}

GameFiles OpenGameFiles() {
    std::function<GameFiles()> open;
    {
        std::scoped_lock lock{mutex};
        open = game_files;
    }
    return open ? open() : GameFiles{};
}

void RequestSkip() {
    skip_requested.store(true, std::memory_order_relaxed);
}

bool SkipRequested() {
    return skip_requested.load(std::memory_order_relaxed);
}

void BeginStep() {
    skip_requested.store(false, std::memory_order_relaxed);
}

std::vector<GameFile> ListShaderFiles(const GameFiles& game) {
    std::vector<GameFile> files;
    const auto list_package = [&files](const FileSys::VirtualFile& romfs, const std::string& prefix) {
        const auto root = romfs ? FileSys::ExtractRomFS(romfs) : nullptr;
        if (!root) {
            return;
        }
        std::vector<GameFile> package;
        ListFiles(root, {}, package);
        // Switch 2 Editions hold the Switch 1 variant of a file beside the native one.
        constexpr std::string_view Switch1Variant{".Nin_NX_NVN."};
        std::unordered_set<std::string> paths;
        for (const GameFile& file : package) {
            paths.insert(file.path);
        }
        const size_t skipped = std::erase_if(package, [&](const GameFile& file) {
            const size_t at = file.path.find(Switch1Variant);
            return at != std::string::npos &&
                   paths.contains(std::string{file.path}.replace(at, Switch1Variant.size(),
                                                                 ".Nin_Ounce_NVN2."));
        });
        if (skipped != 0) {
            LOG_INFO(HW_GPU, "Shader precache: {} Switch 1 variants of native files skipped", skipped);
        }
        for (GameFile& file : package) {
            file.path.insert(0, prefix);
            files.push_back(std::move(file));
        }
    };
    list_package(game.romfs, {});
    for (const auto& [id, romfs] : game.add_ons) {
        list_package(romfs, fmt::format("{:016x}/", id));
    }
    // The dictionaries first, the effect sets last (as upstream's builder reads them).
    std::ranges::stable_sort(files, [](const GameFile& a, const GameFile& b) {
        const auto rank = [](const GameFile& f) { return f.dictionaries ? 0 : f.effect ? 2 : 1; };
        return rank(a) < rank(b);
    });
    return files;
}

GamePrograms ExtractPrograms(std::span<const GameFile> files, std::stop_token stop,
                             u32& errors) {
    // Control section of a native compute program: the workgroup size at bytes 88, 92 and 96,
    // the shared memory size at 100 (the dispatch rounds it up to 256) and the local memory at
    // 104.
    constexpr size_t ComputeControlBytes = 108;
    // Of a native task, mesh or fragment program: GraphicsProgram's fields.
    constexpr size_t GraphicsControlBytes = 100;
    GamePrograms programs;
    std::unordered_set<u64> seen_compute;
    std::unordered_map<u64, u32> graphics_index;
    std::unordered_set<u64> seen_variations;
    u64 kept_bytes{};
    bool full{};
    const auto keep = [&](size_t bytes) {
        full = bytes > MaxProgramBytes - kept_bytes;
        if (full) {
            throw Cancelled{};
        }
        kept_bytes += bytes;
    };
    // Null: the program is not one the builder can use (its variation is left out).
    const auto read_graphics = [](const ShaderRecord& record) -> std::optional<GraphicsProgram> {
        if (record.control.size() < GraphicsControlBytes ||
            record.code.size() <= NativeGraphicsHeaderBytes) {
            return std::nullopt;
        }
        GraphicsProgram program;
        std::array<u32, 2> ends;
        std::memcpy(ends.data(), record.control.data() + 0x40, sizeof(ends));
        if (ends[0] >= NativeGraphicsHeaderBytes && ends[0] <= ends[1] &&
            ends[1] - ends[0] <= MaxConstantBytes) {
            program.constants_begin = ends[0];
            program.constants_end = ends[1];
        }
        if (record.stage != ProgramStage::Fragment) {
            std::array<u16, 6> fields;
            std::memcpy(fields.data(), record.control.data() + 88, sizeof(fields));
            program.threads = fields[0];
            program.payload_bytes = fields[1];
            program.max_vertices = fields[4];
            program.max_primitives = fields[5];
        }
        const std::array<u32, 6> words{program.constants_begin, program.constants_end,
                                       program.threads,         program.payload_bytes,
                                       program.max_vertices,    program.max_primitives};
        program.code.assign(record.code.begin(), record.code.end());
        if (program.constants_begin == record.code.size()) {
            // A constant block the container keeps apart goes where the others have it.
            program.code.insert(program.code.end(), record.constants.begin(),
                                record.constants.end());
        }
        program.identity = Common::CityHash64WithSeed(
            reinterpret_cast<const char*>(program.code.data()), program.code.size(),
            Common::CityHash64(reinterpret_cast<const char*>(words.data()), sizeof(words)));
        return program;
    };
    const auto intern = [&](GraphicsProgram& program) {
        const auto [it, is_new] = graphics_index.try_emplace(
            program.identity, static_cast<u32>(programs.graphics.size()));
        if (is_new) {
            keep(program.code.size());
            programs.graphics.push_back(std::move(program));
        }
        return it->second;
    };
    // A task/mesh variation's programs follow each other (the containers list a variation's
    // programs by stage: vertex to fragment, compute, task, mesh): the fragment program, the
    // task program if it has one, then the mesh program. A fragment program after a vertex
    // program is that one's. Nothing carries over from one file to the next.
    bool vertex_open{};
    std::optional<GraphicsProgram> fragment;
    std::optional<GraphicsProgram> task;
    bool has_fragment{};
    bool has_task{};
    const auto on_graphics = [&](const ShaderRecord& record) {
        if (record.single_stage) {
            vertex_open = has_fragment = has_task = false;
            return;
        }
        switch (record.stage) {
        case ProgramStage::Vertex:
            vertex_open = true;
            has_fragment = has_task = false;
            break;
        case ProgramStage::Fragment:
            if (vertex_open) {
                vertex_open = false;
            } else {
                fragment = read_graphics(record);
                has_fragment = true;
                has_task = false;
            }
            break;
        case ProgramStage::Task:
            task = read_graphics(record);
            has_task = true;
            break;
        case ProgramStage::TessControl:
        case ProgramStage::TessEval:
        case ProgramStage::Geometry:
            break;
        case ProgramStage::Mesh:
            if (has_fragment) {
                std::optional<GraphicsProgram> mesh{read_graphics(record)};
                if (mesh && fragment && (!has_task || task)) {
                    const std::array<u64, 3> ids{has_task ? task->identity : 0, mesh->identity,
                                                 fragment->identity};
                    const u64 identity{Common::CityHash64(
                        reinterpret_cast<const char*>(ids.data()), sizeof(ids))};
                    if (seen_variations.insert(identity).second) {
                        programs.mesh.push_back(MeshVariation{
                            .task = has_task ? intern(*task) : MeshVariation::None,
                            .mesh = intern(*mesh),
                            .fragment = intern(*fragment),
                            .identity = identity,
                        });
                    }
                }
                has_fragment = has_task = false;
                break;
            }
            [[fallthrough]];
        default:
            vertex_open = false;
            break;
        }
    };
    ZstdDictionaries dictionaries;
    errors = 0;
    struct Rejects {
        u32 count{};
        std::string first;
    };
    std::map<std::string, Rejects> reasons;
    const auto on_error = [&](const std::string& name, const std::string& reason) {
        ++errors;
        Rejects& rejects = reasons[reason];
        if (rejects.count++ == 0) {
            rejects.first = name;
        }
    };
    for (const GameFile& game_file : files) {
        if (stop.stop_requested() || SkipRequested()) {
            break;
        }
        if (game_file.file->GetSize() > MaxGameFileBytes) {
            on_error(game_file.path, "file too large");
            continue;
        }
        vertex_open = has_fragment = has_task = false;
        try {
            const std::vector<u8> data = game_file.file->ReadAllBytes();
            if (game_file.dictionaries) {
                dictionaries.Load(data);
                continue;
            }
            WalkArchive(
                data, game_file.path, dictionaries.Count() != 0 ? &dictionaries : nullptr,
                [&](const ShaderRecord& record) {
                    if (record.stage != ProgramStage::Compute) {
                        on_graphics(record);
                        return;
                    }
                    vertex_open = false;
                    if (record.control.size() < ComputeControlBytes || record.code.empty()) {
                        return;
                    }
                    std::array<u32, 5> fields;
                    std::memcpy(fields.data(), record.control.data() + 88, sizeof(fields));
                    const std::span<const u8> constants{ComputeConstants(record)};
                    const std::array<u64, 2> seeds{
                        Common::CityHash64(reinterpret_cast<const char*>(fields.data()),
                                           sizeof(fields)),
                        Common::CityHash64(reinterpret_cast<const char*>(constants.data()),
                                           constants.size())};
                    const u64 identity = Common::CityHash64WithSeeds(
                        reinterpret_cast<const char*>(record.code.data()), record.code.size(),
                        seeds[0], seeds[1]);
                    if (!seen_compute.insert(identity).second) {
                        return;
                    }
                    keep(record.code.size() + constants.size());
                    programs.compute.push_back(ComputeProgram{
                        .code{record.code.begin(), record.code.end()},
                        .constants{constants.begin(), constants.end()},
                        .workgroup_size{fields[0], fields[1], fields[2]},
                        .shared_memory_size = (fields[3] + 255U) & ~255U,
                        .local_memory_size = fields[4],
                    });
                },
                on_error,
                [&stop] {
                    if (stop.stop_requested() || SkipRequested()) {
                        throw Cancelled{};
                    }
                });
        } catch (const Cancelled&) {
            break;
        } catch (const std::exception& error) {
            // ArchiveError, or a damaged file the readers did not foresee (bad_alloc, length
            // errors): that file is skipped.
            on_error(game_file.path, error.what());
        }
    }
    if (full) {
        LOG_WARNING(HW_GPU, "Shader precache: over {} MiB of programs, the other files are not read",
                    MaxProgramBytes >> 20);
    }
    std::vector<std::pair<std::string, Rejects>> sorted{reasons.begin(), reasons.end()};
    std::ranges::stable_sort(sorted, std::ranges::greater{},
                             [](const auto& entry) { return entry.second.count; });
    for (size_t i = 0; i < (std::min)(sorted.size(), MaxLoggedReasons); ++i) {
        const auto& [reason, rejects] = sorted[i];
        LOG_INFO(HW_GPU, "Shader precache: {} parts not read: {} (first: {}; reason {} of {})",
                 rejects.count, reason, rejects.first, i + 1, sorted.size());
    }
    return programs;
}

std::array<u32, 3> MeshRegisters(const GraphicsProgram* task, const GraphicsProgram& mesh) {
    // SET_MESH_SHADER_A: topology 3:0 (4: triangles), max vertex 12:4, max primitive 22:13;
    // SET_MESH_SHADER_B: mesh threads 25:20; SET_MESH_INIT_SHADER: task threads 5:0, local
    // buffer lines 20:12, lines passed to the mesh stage 30:22 (as translation reads them).
    std::array<u32, 3> registers{
        4U | (mesh.max_vertices & 0x1ffU) << 4 | (mesh.max_primitives & 0x3ffU) << 13,
        (mesh.threads & 0x3fU) << 20,
        0,
    };
    if (task != nullptr) {
        const u32 lines{(std::min)(task->payload_bytes / 128U, 0x1ffU)};
        registers[2] = (task->threads & 0x3fU) | lines << 12 | lines << 22;
    }
    return registers;
}

std::optional<Marker> ReadMarker(const std::filesystem::path& path) {
    std::ifstream file{path, std::ios::binary};
    std::error_code ec;
    const u64 file_size{std::filesystem::file_size(path, ec)};
    // A count that the bytes left cannot hold is a damaged marker: fails the stream.
    const auto read_list = [&](std::vector<u64>& list, u32 count) {
        const auto position{file.tellg()};
        if (ec || position < 0 ||
            u64{count} * sizeof(u64) > file_size - (std::min)(file_size, static_cast<u64>(position))) {
            file.setstate(std::ios::failbit);
            return;
        }
        list.resize(count);
        file.read(reinterpret_cast<char*>(list.data()),
                  static_cast<std::streamsize>(count * sizeof(u64)));
    };
    std::array<char, 8> magic{};
    Marker marker;
    u32 complete{}, count{}, failed{}, mesh_states{};
    file.read(magic.data(), magic.size())
        .read(reinterpret_cast<char*>(&marker.game), sizeof(marker.game))
        .read(reinterpret_cast<char*>(&marker.driver), sizeof(marker.driver))
        .read(reinterpret_cast<char*>(&marker.cache_version), sizeof(marker.cache_version))
        .read(reinterpret_cast<char*>(&complete), sizeof(complete))
        .read(reinterpret_cast<char*>(&count), sizeof(count))
        .read(reinterpret_cast<char*>(&failed), sizeof(failed));
    if (!file || magic != MarkerMagic || count > MaxMarkerEntries || failed > MaxMarkerEntries) {
        return std::nullopt;
    }
    marker.complete = complete != 0;
    read_list(marker.built, count);
    read_list(marker.failed, failed);
    file.read(reinterpret_cast<char*>(&mesh_states), sizeof(mesh_states));
    if (!file || mesh_states > MaxMarkerMeshStates) {
        return std::nullopt;
    }
    marker.mesh.resize(mesh_states);
    for (Marker::MeshState& state : marker.mesh) {
        file.read(reinterpret_cast<char*>(&state.state), sizeof(state.state))
            .read(reinterpret_cast<char*>(&complete), sizeof(complete))
            .read(reinterpret_cast<char*>(&count), sizeof(count))
            .read(reinterpret_cast<char*>(&failed), sizeof(failed));
        if (!file || count > MaxMarkerEntries || failed > MaxMarkerEntries) {
            return std::nullopt;
        }
        state.complete = complete != 0;
        read_list(state.built, count);
        read_list(state.failed, failed);
    }
    if (!file) {
        return std::nullopt;
    }
    return marker;
}

bool WriteMarker(const std::filesystem::path& path, const Marker& marker) {
    // Beside the file and renamed over it: a marker is whole or absent.
    auto temp = path;
    temp += ".tmp";
    {
        std::ofstream file{temp, std::ios::binary | std::ios::trunc};
        const auto write_lists = [&file](bool complete_, const std::vector<u64>& built,
                                         const std::vector<u64>& failed_) {
            const u32 complete = complete_ ? 1 : 0;
            const u32 count = static_cast<u32>(built.size());
            const u32 failed = static_cast<u32>(failed_.size());
            file.write(reinterpret_cast<const char*>(&complete), sizeof(complete))
                .write(reinterpret_cast<const char*>(&count), sizeof(count))
                .write(reinterpret_cast<const char*>(&failed), sizeof(failed))
                .write(reinterpret_cast<const char*>(built.data()),
                       static_cast<std::streamsize>(count * sizeof(u64)))
                .write(reinterpret_cast<const char*>(failed_.data()),
                       static_cast<std::streamsize>(failed * sizeof(u64)));
        };
        file.write(MarkerMagic.data(), MarkerMagic.size())
            .write(reinterpret_cast<const char*>(&marker.game), sizeof(marker.game))
            .write(reinterpret_cast<const char*>(&marker.driver), sizeof(marker.driver))
            .write(reinterpret_cast<const char*>(&marker.cache_version),
                   sizeof(marker.cache_version));
        write_lists(marker.complete, marker.built, marker.failed);
        const u32 mesh_states = static_cast<u32>(marker.mesh.size());
        file.write(reinterpret_cast<const char*>(&mesh_states), sizeof(mesh_states));
        for (const Marker::MeshState& state : marker.mesh) {
            file.write(reinterpret_cast<const char*>(&state.state), sizeof(state.state));
            write_lists(state.complete, state.built, state.failed);
        }
        file.close();
        if (!file) {
            std::error_code ec;
            std::filesystem::remove(temp, ec);
            return false;
        }
    }
    std::error_code ec;
    std::filesystem::rename(temp, path, ec);
    return !ec;
}

GuessEnvironment::GuessEnvironment(std::shared_ptr<const LoweredNativeCode> lowered_,
                                   const ComputeProgram& program)
    : lowered{std::move(lowered_)}, constants{program.constants},
      workgroup_size{program.workgroup_size},
      local_memory_size{program.local_memory_size},
      shared_memory_size{program.shared_memory_size},
      // The buffer the lowering names for the texture handles, else the dispatch's register,
      // which is 0 in the recorded programs.
      texture_bound{lowered->texture_bound != ~0U ? lowered->texture_bound : 0U} {
    stage = Shader::Stage::Compute;
    // As ComputeEnvironment sets a native program up.
    start_address = sizeof(sph);
    is_proprietary_driver = true;
}

GuessEnvironment::GuessEnvironment(std::shared_ptr<const LoweredNativeCode> lowered_,
                                   const GraphicsProgram& program, Shader::Stage stage_,
                                   const std::array<u32, 3>& mesh_registers_)
    : lowered{std::move(lowered_)},
      texture_bound{lowered->texture_bound != ~0U ? lowered->texture_bound : 0U} {
    // As GraphicsEnvironment sets a native program up. The pass-through geometry program a mesh
    // program may be bound with (its per-primitive outputs) is not known: none.
    stage = stage_;
    mesh_registers = mesh_registers_;
    std::memcpy(&sph, program.code.data(), sizeof(sph));
    local_memory_size =
        static_cast<u32>(sph.LocalMemorySize()) + sph.common3.shader_local_memory_crs_size;
    is_proprietary_driver = true;
    const size_t stored_end{(std::min<size_t>)(program.constants_end, program.code.size())};
    if (program.constants_begin < stored_end) {
        constants = std::span{program.code}.subspan(program.constants_begin,
                                                    stored_end - program.constants_begin);
    }
}

u32 GuessEnvironment::ReadCbufValue(u32 cbuf_index, u32 cbuf_offset) {
    if (cbuf_index == 1) {
        u32 value{};
        if (cbuf_offset < constants.size() && constants.size() - cbuf_offset >= sizeof(u32)) {
            std::memcpy(&value, constants.data() + cbuf_offset, sizeof(value));
        }
        return value;
    }
    if (stage != Shader::Stage::Compute && cbuf_index == 17 && cbuf_offset >= 256) {
        // As GraphicsEnvironment: a resource behind root tables 1-7 is not resolved.
        throw Shader::RuntimeError("Root table {} offset {:#x} resolves a resource (unsupported)",
                                   cbuf_offset / 256, cbuf_offset % 256);
    }
    return cbuf_index == 0 ? 0x10000000U : 0U;
}

u64 GuessEnvironment::ReadInstruction(u32 address) {
    const size_t index = address / sizeof(u64);
    if (address % sizeof(u64) != 0 || index >= lowered->code.size()) {
        throw Shader::LogicError("Out of bounds address {}", address);
    }
    return lowered->code[index];
}

// The three below as FileEnvironment answers them for a recorded native program.
u32 GuessEnvironment::TranslateProgramAddress(u32 address) const {
    if (const auto translated = Shader::Ampere::NativeProgramAddress(lowered->code, address)) {
        return *translated;
    }
    if (Shader::Ampere::HasNativeAddressMap(lowered->code)) {
        throw Shader::RuntimeError("Invalid native indirect branch address {:#x}", address);
    }
    return address;
}

bool GuessEnvironment::IsNativeProgram() const {
    return Shader::Ampere::HasNativeAddressMap(lowered->code);
}

bool GuessEnvironment::HasNativeInstructions() const {
    return Shader::Ampere::HasNativeAddressMap(lowered->code);
}

} // namespace VideoCommon::ShaderPrecache
