// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <array>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include <openssl/evp.h>
#include <zstd.h>

#include "common/common_types.h"
#include "core/file_sys/program_metadata.h"
#include "core/file_sys/vfs/vfs_vector.h"

namespace Tests {

/// A minimal NPDM that ProgramMetadata::Load accepts: with the Switch 2 ACID layout (0x300-byte
/// signature area) or the Switch 1 one.
inline std::vector<u8> MakeNpdm(bool switch2, u64 title_id = 0x0400000000001000) {
    constexpr std::size_t AcidOffset = 0x80;
    const std::size_t signature_size = switch2 ? 0x300 : 0x200;
    constexpr std::size_t AcidBodySize = 0x40;
    const std::size_t fac_offset = signature_size + AcidBodySize; // relative to the ACID block
    const std::size_t aci_offset = AcidOffset + fac_offset + 0x40;
    constexpr std::size_t AciHeaderSize = 0x40;
    std::vector<u8> out(aci_offset + AciHeaderSize + 0x40);
    const auto put32 = [&](std::size_t at, u32 value) { std::memcpy(out.data() + at, &value, 4); };
    std::memcpy(out.data(), "META", 4);
    put32(0x70, static_cast<u32>(aci_offset));
    put32(0x74, AciHeaderSize);
    put32(0x78, AcidOffset);
    put32(0x7C, static_cast<u32>(fac_offset));
    const std::size_t acid_body = AcidOffset + signature_size;
    std::memcpy(out.data() + acid_body, "ACID", 4);
    put32(acid_body + 0x20, static_cast<u32>(fac_offset)); // fac_offset
    std::memcpy(out.data() + aci_offset, "ACI0", 4);
    std::memcpy(out.data() + aci_offset + 0x10, &title_id, 8);
    put32(aci_offset + 0x20, AciHeaderSize); // fah_offset, relative to the ACI block
    return out;
}

/// Builds a NUP container in memory (FileSys::NupContainer's format): one directory tree per
/// package, members stored raw or zstd-compressed.
class NupBuilder {
public:
    struct Member {
        std::string name;
        std::vector<u8> data;
        bool zstd{};
    };

    /// Adds a package whose root has an "exefs" and a "romfs" folder with these members.
    void AddPackage(u8 kind, u64 title_id, std::vector<Member> exefs, std::vector<Member> romfs) {
        packages.push_back({kind, title_id, std::move(exefs), std::move(romfs)});
    }

    FileSys::VirtualFile Build(std::string name = "test.nup") const {
        std::vector<u8> blob;
        std::string pool;
        std::vector<u32> children;
        struct Dir {
            u32 name_offset, name_length, first_child, child_count;
        };
        struct File {
            u32 name_offset, name_length;
            u64 size, extent_offset, extent_size;
            u8 codec;
        };
        std::vector<Dir> dirs;
        std::vector<File> files;
        struct Pkg {
            u64 title_id;
            u32 root, exefs, romfs;
            u8 kind;
        };
        std::vector<Pkg> pkgs;
        const auto intern = [&](const std::string& text) {
            const u32 offset = static_cast<u32>(pool.size());
            pool += text;
            return offset;
        };
        // Directory records first (children name files as dir_count + file index).
        const u32 dir_count = static_cast<u32>(packages.size() * 3);
        const auto add_files = [&](const std::vector<Member>& members) {
            const u32 first = static_cast<u32>(children.size());
            for (const auto& member : members) {
                File file{intern(member.name), static_cast<u32>(member.name.size()),
                          member.data.size(), 0, 0, static_cast<u8>(member.zstd ? 1 : 0)};
                if (!member.data.empty()) {
                    std::vector<u8> stored = member.data;
                    if (member.zstd) {
                        stored.resize(ZSTD_compressBound(member.data.size()));
                        stored.resize(ZSTD_compress(stored.data(), stored.size(),
                                                    member.data.data(), member.data.size(), 3));
                    }
                    blob.resize((blob.size() + 15) & ~std::size_t{15});
                    file.extent_offset = blob.size(); // relative, fixed up below
                    file.extent_size = stored.size();
                    blob.insert(blob.end(), stored.begin(), stored.end());
                }
                children.push_back(dir_count + static_cast<u32>(files.size()));
                files.push_back(file);
            }
            return std::pair{first, static_cast<u32>(members.size())};
        };
        for (const auto& package : packages) {
            const u32 root = static_cast<u32>(dirs.size());
            dirs.resize(dirs.size() + 3);
            const auto [exefs_first, exefs_count] = add_files(package.exefs);
            const auto [romfs_first, romfs_count] = add_files(package.romfs);
            const u32 root_first = static_cast<u32>(children.size());
            children.push_back(root + 1);
            children.push_back(root + 2);
            dirs[root] = {intern("root"), 4, root_first, 2};
            dirs[root + 1] = {intern("exefs"), 5, exefs_first, exefs_count};
            dirs[root + 2] = {intern("romfs"), 5, romfs_first, romfs_count};
            pkgs.push_back({package.title_id, root, root + 1, root + 2, package.kind});
        }

        std::vector<u8> toc;
        const auto append = [&](const void* data, std::size_t size) {
            const auto* bytes = static_cast<const u8*>(data);
            toc.insert(toc.end(), bytes, bytes + size);
        };
        const u64 records = 0x30 + pkgs.size() * 0x40 + dirs.size() * 0x18 + files.size() * 0x50;
        const u64 pool_offset = records + children.size() * 4;
        const u64 toc_size = pool_offset + pool.size();
        const u64 toc_offset = 0x80;
        const u64 blob_offset = (toc_offset + toc_size + 15) & ~u64{15};
        struct {
            u32 magic, package_count;
            u64 dir_count, file_count, pool_offset, pool_size, reserved;
        } header{0x01434F54, static_cast<u32>(pkgs.size()), dirs.size(), files.size(),
                 pool_offset, pool.size(), 0};
        append(&header, 0x30);
        for (const auto& package : pkgs) {
            std::array<u8, 0x40> record{};
            std::memcpy(record.data(), &package.title_id, 8);
            std::memcpy(record.data() + 0x08, &package.root, 4);
            std::memcpy(record.data() + 0x0C, &package.exefs, 4);
            std::memcpy(record.data() + 0x10, &package.romfs, 4);
            record[0x18] = package.kind;
            append(record.data(), record.size());
        }
        for (const auto& dir : dirs) {
            std::array<u8, 0x18> record{};
            std::memcpy(record.data(), &dir, 16);
            append(record.data(), record.size());
        }
        for (auto file : files) {
            std::array<u8, 0x50> record{};
            if (file.size != 0) {
                file.extent_offset += blob_offset;
            }
            std::memcpy(record.data(), &file.name_offset, 4);
            std::memcpy(record.data() + 0x04, &file.name_length, 4);
            std::memcpy(record.data() + 0x08, &file.size, 8);
            std::memcpy(record.data() + 0x10, &file.extent_offset, 8);
            std::memcpy(record.data() + 0x18, &file.extent_size, 8);
            record[0x40] = file.codec;
            append(record.data(), record.size());
        }
        append(children.data(), children.size() * 4);
        append(pool.data(), pool.size());

        std::vector<u8> out(blob_offset + ((blob.size() + 15) & ~std::size_t{15}));
        std::memcpy(out.data(), "NUP\x01", 4);
        const u16 header_size = 0x80;
        const u16 header_version = 1;
        const u64 file_size = out.size();
        const u32 package_count = static_cast<u32>(pkgs.size());
        std::memcpy(out.data() + 0x04, &header_size, 2);
        std::memcpy(out.data() + 0x06, &header_version, 2);
        std::memcpy(out.data() + 0x08, &toc_offset, 8);
        std::memcpy(out.data() + 0x10, &toc_size, 8);
        unsigned int hash_size = 0x20;
        EVP_Digest(toc.data(), toc.size(), out.data() + 0x18, &hash_size, EVP_sha256(), nullptr);
        std::memcpy(out.data() + 0x38, &blob_offset, 8);
        std::memcpy(out.data() + 0x40, &file_size, 8);
        std::memcpy(out.data() + 0x48, &package_count, 4);
        std::memcpy(out.data() + toc_offset, toc.data(), toc.size());
        std::memcpy(out.data() + blob_offset, blob.data(), blob.size());
        return std::make_shared<FileSys::VectorVfsFile>(std::move(out), std::move(name));
    }

private:
    struct Package {
        u8 kind;
        u64 title_id;
        std::vector<Member> exefs;
        std::vector<Member> romfs;
    };
    std::vector<Package> packages;
};

} // namespace Tests
