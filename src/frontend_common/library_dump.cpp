// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// glantine-library-dump [--deep] [--store DIR] <file or folder>...
// One JSON line per game file: extraction time, then the cached (fingerprint only) time.
// glantine-library-dump --romfs-digest <file>: size and SHA-256 of the head/tail of the loader's
// RomFS and its display version, to compare loader builds.

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include <fmt/format.h>
#include <nlohmann/json.hpp>
#include <openssl/evp.h>

#include "common/fs/path_util.h"
#include "common/logging.h"
#include "core/core.h"
#include "core/file_sys/registered_cache.h"
#include "core/file_sys/vfs/vfs_real.h"
#include "core/hle/service/filesystem/filesystem.h"
#include "core/loader/loader.h"
#include "frontend_common/game_library.h"

namespace {

// One JSON line; invalid UTF-8 in paths is replaced instead of throwing.
void PrintJson(const nlohmann::json& line) {
    const auto text = line.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);
    std::printf("%s\n", text.c_str());
}

} // namespace

int main(int argc, char** argv) {
    namespace fs = std::filesystem;
    bool deep = false;
    bool romfs_digest = false;
    std::vector<std::string> set_title;
    fs::path store_dir = fs::temp_directory_path() / "glantine-library-dump";
    std::vector<std::string> inputs;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--deep") == 0) {
            deep = true;
        } else if (std::strcmp(argv[i], "--romfs-digest") == 0) {
            romfs_digest = true;
        } else if (std::strcmp(argv[i], "--set-title") == 0 && i + 3 < argc) {
            set_title = {argv[i + 1], argv[i + 2], argv[i + 3]};
            i += 3;
        } else if (std::strcmp(argv[i], "--store") == 0 && i + 1 < argc) {
            store_dir = argv[++i];
        } else {
            inputs.emplace_back(argv[i]);
        }
    }
    if (!set_title.empty()) {
        // --set-title <path> <title id> <name>: names a game like Edit Display Name does.
        GameLibrary::Store titles{store_dir, store_dir / "user"};
        titles.Load();
        const bool ok = titles.SetUserTitles({set_title[0]},
                                             std::strtoull(set_title[1].c_str(), nullptr, 16),
                                             set_title[2]) == GameLibrary::Store::TitleSave::Saved;
        PrintJson({{"set_title", ok}});
        return ok ? 0 : 1;
    }
    if (inputs.empty()) {
        std::fprintf(stderr, "usage: glantine-library-dump [--deep] [--store DIR] <path>...\n");
        return 2;
    }

    Common::Log::Initialize();
    Common::Log::Start();

    Core::System system;
    system.Initialize();
    system.SetContentProvider(std::make_unique<FileSys::ContentProviderUnion>());
    system.SetFilesystem(std::make_shared<FileSys::RealVfsFilesystem>());
    system.GetFileSystemController().CreateFactories(*system.GetFilesystem());

    if (romfs_digest) {
        for (const auto& input : inputs) {
            const auto begin = std::chrono::steady_clock::now();
            auto loader = Loader::GetLoader(
                system, system.GetFilesystem()->OpenFile(input, FileSys::OpenMode::Read));
            const double ctor_ms = std::chrono::duration<double, std::milli>(
                                       std::chrono::steady_clock::now() - begin)
                                       .count();
            FileSys::VirtualFile romfs;
            std::string version;
            if (loader == nullptr || loader->ReadRomFS(romfs) != Loader::ResultStatus::Success ||
                romfs == nullptr) {
                PrintJson({{"file", input}, {"romfs", nullptr}});
                continue;
            }
            loader->ReadDisplayVersion(version);
            constexpr std::size_t Head = 64ULL << 20, Tail = 16ULL << 20;
            const std::size_t size = romfs->GetSize();
            std::vector<u8> bytes = romfs->ReadBytes(std::min(size, Head), 0);
            if (size > Head) {
                const auto tail = romfs->ReadBytes(std::min(size - Head, Tail),
                                                   size - std::min(size - Head, Tail));
                bytes.insert(bytes.end(), tail.begin(), tail.end());
            }
            std::array<u8, 32> hash{};
            unsigned int length = 0;
            EVP_Digest(bytes.data(), bytes.size(), hash.data(), &length, EVP_sha256(), nullptr);
            std::string hex;
            for (const u8 b : hash) {
                hex += fmt::format("{:02x}", b);
            }
            PrintJson({{"file", input},
                       {"ctor_ms", std::round(ctor_ms * 10) / 10},
                       {"romfs_size", size},
                       {"head_tail_sha256", hex},
                       {"display_version", version}});
        }
        return 0;
    }

    GameLibrary::Store store{store_dir, store_dir / "user"};
    store.Load();

    using Clock = std::chrono::steady_clock;
    const auto ms = [](Clock::time_point begin) {
        return std::chrono::duration<double, std::milli>(Clock::now() - begin).count();
    };

    std::vector<std::string> files;
    const auto scan_begin = Clock::now();
    for (const auto& input : inputs) {
        const fs::path path = Common::FS::ToU8String(input);
        if (fs::is_directory(path)) {
            const auto result = GameLibrary::ScanDirectory(
                path, deep,
                [&](const fs::path& p) { files.push_back(Common::FS::PathToUTF8String(p)); },
                [](const fs::path&) {}, nullptr);
            PrintJson({{"root", input}, {"complete", result.complete}, {"error", result.error}});
        } else {
            files.push_back(input);
        }
    }
    PrintJson({{"scan_ms", std::round(ms(scan_begin) * 10) / 10}, {"candidates", files.size()}});

    for (const auto& file : files) {
        const auto extract_begin = Clock::now();
        auto record = GameLibrary::ExtractFile(system, system.GetFilesystem(), file, store);
        const double extract_ms = ms(extract_begin);
        store.Put(record);

        const auto cached_begin = Clock::now();
        auto cached = store.Find(file);
        const bool hit = cached && GameLibrary::ComputeFingerprint(Common::FS::ToU8String(file)) ==
                                       cached->fingerprint;
        const double cached_ms = ms(cached_begin);

        PrintJson({{"file", file},
                   {"extract_ms", std::round(extract_ms * 10) / 10},
                   {"cached_ms", std::round(cached_ms * 1000) / 1000},
                   {"cache_hit", hit},
                   {"entries", record.entries.size()}});
        for (auto& entry : cached ? cached->entries : record.entries) {
            GameLibrary::RefreshLiveFields(entry, system, nullptr);
            std::printf("%s\n", GameLibrary::ToJson(entry).c_str());
        }
    }
    store.Save();
    return 0;
}

// core pulls in video_core, whose allocator implementation lives in each executable.
#define VMA_IMPLEMENTATION
#include "video_core/vulkan_common/vma.h"
