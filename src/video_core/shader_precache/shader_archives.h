// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// From upstream's shader precache (zortos293/Lichii, src/video_core/shader_warm/shader_archives.h).

#pragma once

#include <functional>
#include <memory>
#include <span>
#include <stdexcept>
#include <stop_token>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "common/common_types.h"

struct ZSTD_DDict_s;

namespace VideoCommon::ShaderPrecache {

/// Readers for the NVN2 shader containers found in Switch 2 game files. Port of the
/// Python extractor of the upstream project
/// (its PR #214): every check and every error case is kept, so both find the same
/// programs.

class ArchiveError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

enum class ProgramStage : u8 {
    Vertex,
    TessControl,
    TessEval,
    Geometry,
    Fragment,
    Compute,
    Task,
    Mesh,
    Other,
};

/// One shader program inside a container. The spans are only valid during the callback.
struct ShaderRecord {
    ProgramStage stage{};
    std::span<const u8> code;
    std::span<const u8> control;
    /// The program's constant block where the container keeps it outside `code` (BAHS: `code`
    /// ends with the instructions), else empty (it is the end of `code`).
    std::span<const u8> constants;
    /// The container holds one stage only (CGSB): what other programs it is used with is not told.
    bool single_stage{};
};

/// The game's Zstandard dictionaries (Pack/ZsDic.pack.zs), by dictionary ID.
class ZstdDictionaries {
public:
    ZstdDictionaries();
    ~ZstdDictionaries();
    ZstdDictionaries(const ZstdDictionaries&) = delete;
    ZstdDictionaries& operator=(const ZstdDictionaries&) = delete;

    /// Reads a dictionary pack (zstd compressed or plain SARC). Throws ArchiveError.
    void Load(std::span<const u8> pack);

    [[nodiscard]] const ZSTD_DDict_s* Find(u32 id) const;
    [[nodiscard]] size_t Count() const {
        return dictionaries.size();
    }

private:
    std::unordered_map<u32, ZSTD_DDict_s*> dictionaries;
};

/// What the precache builder does with a RomFS file.
enum class GameFileKind : u8 {
    Other,            ///< Not read
    ShaderArchive,    ///< *.bfsha, *.sarc, *.bnsh, *.cgsb, *.shn or *.sharcb, raw or zstd (.zs);
                      ///< *.shaderbnd.dcx and *.shaderbdlebnd.dcx;
                      ///< *.szs in ShaderData, EffectData and SystemData
    Effect,           ///< Effect/*.vsetb.byml.zs or *.esetb.byml.zs and *.ptcl (raw or zstd), read
                      ///< after every shader archive
    ZstdDictionaries, ///< Pack/ZsDic.pack.zs
};

/// Kind of the RomFS file at `path` ('/' separated, file extensions in any case).
[[nodiscard]] GameFileKind ClassifyGameFile(std::string_view path);

/// Walks one archive file (zstd, Yaz0, DCX, SARC, BND4, BFSHA, BNSH, effect bundles, CGSB, SHN,
/// BAHS, NDSR) and calls `on_record` for every shader program found. Errors inside a SARC or BND4
/// member go to `on_member_error` (its name, the reason) and the walk goes on; other errors throw
/// ArchiveError (programs already reported stay valid, like the Python generator). Data of an
/// unknown format is an error only when it holds a native shader control section. `poll` is called
/// for every member and record and during long searches; it may throw to end the walk. A file
/// that takes too much work throws std::runtime_error.
void WalkArchive(std::span<const u8> data, const std::string& name,
                 const ZstdDictionaries* dictionaries,
                 const std::function<void(const ShaderRecord&)>& on_record,
                 const std::function<void(const std::string&, const std::string&)>&
                     on_member_error,
                 const std::function<void()>& poll);

} // namespace VideoCommon::ShaderPrecache
