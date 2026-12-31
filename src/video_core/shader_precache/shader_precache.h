// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <array>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <stop_token>
#include <string>
#include <utility>
#include <vector>

#include "common/common_types.h"
#include "core/file_sys/vfs/vfs_types.h"
#include "shader_recompiler/environment.h"

namespace VideoCommon {
struct LoweredNativeCode;
}

/// Compute programs and task/mesh pipelines prebuilt from the game's own files.
///
/// A compute program is translated and compiled by the driver when the game first dispatches
/// it, and the dispatch waits for that (a cold scene: 4-5 s of such waits). The programs sit in
/// the game's shader containers, so at a title's first start they are read from its RomFS,
/// translated with guessed answers for what translation asks the guest state (GuessEnvironment)
/// and built once; the pipelines are thrown away, the driver's disk cache keeps them. In play a
/// program whose real answers give the same SPIR-V is then a driver cache hit. A marker in the
/// title's shader folder makes this run once per game files, cache version and driver.
///
/// Task/mesh pipelines (a cold scene entry builds them in bursts of 20-30) are built the same
/// way after the compute programs: the files list which task, mesh and fragment programs go
/// together (MeshVariation), their control sections hold what the mesh registers would
/// (MeshRegisters) and the constant block translation reads as constant buffer 1. What the files
/// cannot tell is the fixed pipeline state, the render targets above all: the builder gets a
/// list of states and builds every variation once per state.
///
/// Frontends: progress arrives through the disk load callback as
/// VideoCore::LoadCallbackStage::Precache (done, total); RequestSkip() ends the step early (the
/// next start goes on with the rest); the load's stop token cancels it.
namespace VideoCommon::ShaderPrecache {

/// On by default; EDEN_NX2_PRECACHE=0 switches it off.
[[nodiscard]] bool Enabled();

/// The running title's game files as the precache reads them.
struct GameFiles {
    FileSys::VirtualFile romfs; ///< RomFS image as the game opens it (update and mods applied)
    std::vector<std::pair<u64, FileSys::VirtualFile>> add_ons; ///< RomFS images of its add-on
                                                               ///< packages, by add-on ID
    u64 program_id{};           ///< The title the RomFS belongs to
    u64 mods{};                 ///< Identity of its mod folders, add-ons and disabled add-ons
};
/// Set by core when a title has been loaded (opened when asked), with an empty function when
/// there is none.
void SetGameFiles(std::function<GameFiles()> open);
[[nodiscard]] GameFiles OpenGameFiles();

/// Ends the running step after the builds in flight (any thread). Cleared when a step begins.
void RequestSkip();
[[nodiscard]] bool SkipRequested();

struct Result {
    bool ran{};       ///< False: switched off, no game files, or the marker says done
    bool complete{};  ///< Every program found was tried (built now or before, or failed); false
                      ///< after a skip or stop
    u32 files{};      ///< Shader files read
    u32 programs{};   ///< Distinct compute programs found, plus the task/mesh pipelines (each
                      ///< variation with each state) this step was to build
    u32 known{};      ///< Of those, in the title's cache already or built by an earlier step
    u32 built{};      ///< Built by this step
    u32 failed{};     ///< Not lowered, not translated or not compiled (not tried again)
    u32 left{};       ///< Not reached (skip or stop)
    double seconds{}; ///< The whole step
};
/// Starts a step: clears the skip request.
void BeginStep();

/// A shader container of the game.
struct GameFile {
    std::string path; ///< In the RomFS, '/' separated; add-ons: after the add-on ID
    FileSys::VirtualFile file;
    bool dictionaries{}; ///< The zstd dictionary pack, read before the others
    bool effect{};       ///< An effect set, read after the shader archives
};
/// Of the game's RomFS and its add-ons, without the Switch 1 variants of native files.
[[nodiscard]] std::vector<GameFile> ListShaderFiles(const GameFiles& game);

/// A native compute program as the game files hold it.
struct ComputeProgram {
    std::vector<u8> code;
    /// The program's own constants (jump tables, literals), which the game binds as constant
    /// buffer 1: size and place in the control section at 60 and 64
    std::vector<u8> constants;
    std::array<u32, 3> workgroup_size{};
    u32 shared_memory_size{};
    u32 local_memory_size{};
};

/// A native task, mesh or fragment program as the game files hold it, with what its control
/// section says.
struct GraphicsProgram {
    std::vector<u8> code; ///< Native header, instructions, then the constant block (if held)
    u64 identity{};       ///< Of the code and the control fields below
    /// The constant block, bytes [begin, end) of the program (control words at 0x40 and 0x44:
    /// the end of the code and the end of the block). The game binds it as constant buffer 1
    /// (branch tables). It may lie past `code` (a block of zeros is not stored).
    u32 constants_begin{};
    u32 constants_end{};
    u16 threads{};        ///< Task, mesh: threads of a workgroup (control word at 88)
    u16 payload_bytes{};  ///< Task: its output region; mesh: its input region (at 90)
    u16 max_vertices{};   ///< Mesh (at 96)
    u16 max_primitives{}; ///< Mesh (at 98)
};

/// Programs the files list as one task/mesh pipeline: indices into GamePrograms::graphics.
struct MeshVariation {
    static constexpr u32 None = ~0U;
    u32 task{None};
    u32 mesh{};
    u32 fragment{};
    u64 identity{}; ///< Of the three programs
};

struct GamePrograms {
    std::vector<ComputeProgram> compute;    ///< Every distinct compute program
    std::vector<GraphicsProgram> graphics;  ///< The distinct programs of `mesh`
    std::vector<MeshVariation> mesh;        ///< Every distinct task/mesh variation
};
/// The programs of the files. `errors`: archives or members that hold or may hold shaders and
/// were not read (the distinct reasons are logged). Ends early (also inside
/// a file) on `stop` or a skip request.
[[nodiscard]] GamePrograms ExtractPrograms(std::span<const GameFile> files, std::stop_token stop,
                                           u32& errors);

/// SET_MESH_SHADER_A, SET_MESH_SHADER_B and SET_MESH_INIT_SHADER as the game sets them for
/// these programs (`task` null: a mesh program without one), from the control sections: the
/// vertex and primitive limits and the threads of the mesh program, the threads of the task
/// program and its output region in 128-byte lines (kept and passed on). The output topology is
/// not in the fields read: triangles.
[[nodiscard]] std::array<u32, 3> MeshRegisters(const GraphicsProgram* task,
                                               const GraphicsProgram& mesh);

/// What a finished or interrupted step leaves in the title's shader folder.
struct Marker {
    /// The task/mesh pipelines of one fixed pipeline state.
    struct MeshState {
        u64 state{};      ///< Identity of the state
        bool complete{};  ///< Every variation was tried with it
        std::vector<u64> built;  ///< Variation identities built so far
        std::vector<u64> failed; ///< Variation identities that failed (not tried again)
    };

    u64 game{};           ///< Identity of the game files (title, RomFS image size, mods)
    u64 driver{};         ///< Identity of the driver, its cache and the SPIR-V profile
    u32 cache_version{};  ///< The pipeline cache version (changes with translation output)
    bool complete{};      ///< Every compute program was tried
    std::vector<u64> built;  ///< Program identities built so far (an interrupted step)
    std::vector<u64> failed; ///< Program identities that failed (not tried again)
    std::vector<MeshState> mesh;

    [[nodiscard]] bool Matches(const Marker& other) const noexcept {
        return game == other.game && driver == other.driver &&
               cache_version == other.cache_version;
    }
};
[[nodiscard]] std::optional<Marker> ReadMarker(const std::filesystem::path& path);
bool WriteMarker(const std::filesystem::path& path, const Marker& marker);

/// A program from the game files for translation: every question about guest state gets the
/// answer that fits most programs (measured on recorded programs: constant buffer 0 holds
/// handles and storage pointers, the others plain values; textures have a float format and are
/// 2D arrays in compute programs, 2D in the others). Constant buffer 1 is the program's own
/// constant block. `program` outlives the environment.
class GuessEnvironment final : public Shader::Environment {
public:
    GuessEnvironment(std::shared_ptr<const LoweredNativeCode> lowered,
                     const ComputeProgram& program);
    /// `mesh_registers`: MeshRegisters (task and mesh programs).
    GuessEnvironment(std::shared_ptr<const LoweredNativeCode> lowered,
                     const GraphicsProgram& program, Shader::Stage stage,
                     const std::array<u32, 3>& mesh_registers);

    [[nodiscard]] u64 ReadInstruction(u32 address) override;
    [[nodiscard]] u32 TranslateProgramAddress(u32 address) const override;
    [[nodiscard]] bool IsNativeProgram() const override;
    [[nodiscard]] bool HasNativeInstructions() const override;
    [[nodiscard]] bool IsCbufStorageBufferPointer(u32 index, u32) override {
        return IsPointerBank(index);
    }
    [[nodiscard]] bool IsCbufIndirectStorageBufferPointer(u32 index, u32, u32) override {
        return IsPointerBank(index);
    }
    [[nodiscard]] bool GuessMorePointers() override {
        return stage == Shader::Stage::Compute && refused_pointer && !std::exchange(all_banks, true);
    }
    [[nodiscard]] u32 ReadCbufValue(u32 cbuf_index, u32 cbuf_offset) override;
    [[nodiscard]] Shader::TextureType ReadTextureType(u32) override {
        return stage == Shader::Stage::Compute ? Shader::TextureType::ColorArray2D
                                               : Shader::TextureType::Color2D;
    }
    [[nodiscard]] Shader::TexturePixelFormat ReadTexturePixelFormat(u32) override {
        return Shader::TexturePixelFormat::R16G16B16A16_FLOAT;
    }
    [[nodiscard]] bool IsTexturePixelFormatInteger(u32) override {
        return false;
    }
    [[nodiscard]] u32 ReadViewportTransformState() override {
        return 1;
    }
    [[nodiscard]] u32 TextureBoundBuffer() const override {
        return texture_bound;
    }
    [[nodiscard]] u32 LocalMemorySize() const override {
        return local_memory_size;
    }
    /// The dispatch says how local memory is split, the files do not: all of it low, as the
    /// recorded dispatches of game-file programs have it.
    [[nodiscard]] std::optional<u32> LocalMemoryHighSize() const override {
        return 0;
    }
    [[nodiscard]] u32 SharedMemorySize() const override {
        return shared_memory_size;
    }
    [[nodiscard]] std::array<u32, 3> WorkgroupSize() const override {
        return workgroup_size;
    }
    [[nodiscard]] bool HasHLEMacroState() const override {
        return false;
    }
    [[nodiscard]] std::optional<Shader::ReplaceConstant> GetReplaceConstBuffer(u32, u32) override {
        return std::nullopt;
    }
    void Dump(u64, u64) override {}

private:
    /// Pointers stand in buffer 0; with `all_banks` in every buffer but the program's constants
    /// (The Duskbloods keeps tables of pointers in buffer 3).
    [[nodiscard]] bool IsPointerBank(u32 index) {
        if (index == 0 || (all_banks && index != 1)) {
            return true;
        }
        refused_pointer |= index != 1;
        return false;
    }

    std::shared_ptr<const LoweredNativeCode> lowered;
    std::span<const u8> constants; ///< The stored part of the constant block
    std::array<u32, 3> workgroup_size{};
    u32 local_memory_size{};
    u32 shared_memory_size{};
    u32 texture_bound{};
    bool refused_pointer{}; ///< A word of another buffer than 0 was asked for
    bool all_banks{};
};

} // namespace VideoCommon::ShaderPrecache
