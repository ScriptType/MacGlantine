// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include "core/file_sys/nup_container.h"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <span>
#include <string_view>
#include <unordered_map>

#include <fcntl.h>
#include <sys/statvfs.h>
#include <unistd.h>

#include <openssl/evp.h>
#include <zstd.h>

#include "common/fs/path_util.h"
#include "common/literals.h"
#include "common/logging.h"
#include "common/string_util.h"
#include "common/swap.h"
#include "core/file_sys/common_funcs.h"
#include "core/file_sys/control_metadata.h"
#include "core/file_sys/content_archive.h"
#include "core/file_sys/program_metadata.h"
#include "core/file_sys/vfs/vfs_offset.h"

namespace FileSys {
namespace {

using namespace Common::Literals;

constexpr u32 NoDir = 0xFFFFFFFF;
constexpr std::size_t SuperblockSize = 0x80;
constexpr std::size_t PackageRecordSize = 0x40;
constexpr std::size_t DirRecordSize = 0x18;
constexpr std::size_t FileRecordSize = 0x50;
constexpr std::size_t TocHeaderSize = 0x30;
constexpr std::size_t TlvHeaderSize = 0x8;
constexpr u32 TocMagic = 0x01434F54; // "TOC\x01" little-endian
constexpr u8 CodecRaw = 0;
constexpr std::array<u8, 4> ZstdMagic{0x28, 0xB5, 0x2F, 0xFD};
constexpr u8 CodecZstd = 1;
constexpr u8 PackageFlagStandaloneUpdate = 0x01;
constexpr u32 MaxDirDepth = 128;

#pragma pack(push, 1)
struct Superblock {
    std::array<u8, 4> magic;
    u16_le header_size;
    u16_le header_version;
    u64_le toc_offset;
    u64_le toc_size;
    std::array<u8, 0x20> toc_sha256;
    u64_le blob_offset;
    u64_le file_size;
    u32_le package_count;
    u32_le flags;
    std::array<u8, 0x10> uuid;
    std::array<u8, 0x20> reserved;
};
static_assert(sizeof(Superblock) == SuperblockSize);

struct TocHeader {
    u32_le magic;
    u32_le package_count;
    u64_le dir_count;
    u64_le file_count;
    u64_le pool_offset;
    u64_le pool_size;
    u64_le reserved;
};
static_assert(sizeof(TocHeader) == TocHeaderSize);

struct PackageRecord {
    u64_le title_id; // 0x00
    u32_le root_dir; // 0x08
    u32_le exefs_dir; // 0x0C
    u32_le romfs_dir; // 0x10
    u32_le version; // 0x14
    u8 kind; // 0x18
    u8 flags; // 0x19
    u16_le reserved; // 0x1A
    u32_le reserved2; // 0x1C
    u64_le meta_offset; // 0x20
    u32_le meta_size; // 0x28
    std::array<u8, 20> reserved3; // 0x2C
};
static_assert(sizeof(PackageRecord) == PackageRecordSize);
static_assert(offsetof(PackageRecord, title_id) == 0x00);
static_assert(offsetof(PackageRecord, root_dir) == 0x08);
static_assert(offsetof(PackageRecord, exefs_dir) == 0x0C);
static_assert(offsetof(PackageRecord, romfs_dir) == 0x10);
static_assert(offsetof(PackageRecord, version) == 0x14);
static_assert(offsetof(PackageRecord, kind) == 0x18);
static_assert(offsetof(PackageRecord, flags) == 0x19);
static_assert(offsetof(PackageRecord, reserved) == 0x1A);
static_assert(offsetof(PackageRecord, reserved2) == 0x1C);
static_assert(offsetof(PackageRecord, meta_offset) == 0x20);
static_assert(offsetof(PackageRecord, meta_size) == 0x28);

struct DirRecord {
    u32_le name_offset;
    u32_le name_length;
    u32_le first_child;
    u32_le child_count;
    u64_le reserved;
};
static_assert(sizeof(DirRecord) == DirRecordSize);

struct FileRecord {
    u32_le name_offset; // 0x00
    u32_le name_length; // 0x04
    u64_le size; // 0x08
    u64_le extent_offset; // 0x10
    u64_le extent_size; // 0x18
    std::array<u8, 0x20> sha256; // 0x20
    u8 codec; // 0x40
    u8 codec_flags; // 0x41
    u16_le reserved2; // 0x42
    std::array<u8, 12> reserved3; // 0x44
};
static_assert(sizeof(FileRecord) == FileRecordSize);
static_assert(offsetof(FileRecord, name_offset) == 0x00);
static_assert(offsetof(FileRecord, name_length) == 0x04);
static_assert(offsetof(FileRecord, size) == 0x08);
static_assert(offsetof(FileRecord, extent_offset) == 0x10);
static_assert(offsetof(FileRecord, extent_size) == 0x18);
static_assert(offsetof(FileRecord, sha256) == 0x20);
static_assert(offsetof(FileRecord, codec) == 0x40);
static_assert(offsetof(FileRecord, codec_flags) == 0x41);
static_assert(offsetof(FileRecord, reserved2) == 0x42);

struct TlvHeader {
    u16_le type;
    u16_le reserved;
    u32_le size;
};
static_assert(sizeof(TlvHeader) == TlvHeaderSize);
#pragma pack(pop)

enum MetaType : u16 {
    MetaNpdm = 0x0001,
    MetaNacp = 0x0002,
    MetaIcon = 0x0003,
    MetaDisplayVersion = 0x0004,
    MetaTitleName = 0x0005,
    MetaPackageName = 0x0008,
    MetaLocalizedTitles = 0x0009,
    MetaLocalizedIcons = 0x000A,
};

bool Sha256(const u8* data, std::size_t size, std::array<u8, 0x20>& out) {
    unsigned int length = 0;
    EVP_Digest(data, size, out.data(), &length, EVP_sha256(), nullptr);
    return length == out.size();
}

/// A member file whose extent is zstd-compressed. Decompresses on first read
/// and caches the result (LRU-evicted) unless the file exceeds the cache cap.
/// A file over the cap is decompressed once into an unlinked temporary file and
/// read from there: one zstd frame has no random access, so every read would
/// otherwise decompress the whole file (Pokopia streams small reads from 0.8 and
/// 2.6 GB packs, 55 ms each, and its loading never finished).
class NupVfsFile final : public VfsFile {
public:
    NupVfsFile(VirtualFile backing_, u64 extent_offset_, u64 extent_size_, u64 uncompressed_size_,
               std::string name_, std::shared_ptr<NupDecompressCache> cache_,
               std::size_t cache_index_)
        : backing(std::move(backing_)), extent_offset(extent_offset_), extent_size(extent_size_),
          uncompressed_size(uncompressed_size_), name(std::move(name_)), cache(std::move(cache_)),
          cache_index(cache_index_), cache_enabled(uncompressed_size <= NupDecompressCache::DecompressCacheCap),
          spill(cache_enabled ? nullptr : std::make_shared<Spill>()) {}

    std::string GetName() const override {
        return name;
    }

    std::size_t GetSize() const override {
        return static_cast<std::size_t>(uncompressed_size);
    }

    bool Resize(std::size_t) override {
        return false;
    }

    VirtualDir GetContainingDirectory() const override {
        return nullptr;
    }

    bool IsWritable() const override {
        return false;
    }

    bool IsReadable() const override {
        return true;
    }

    std::size_t Read(u8* data, std::size_t length, std::size_t offset) const override {
        if (offset >= uncompressed_size) {
            return 0;
        }
        length = std::min(length, static_cast<std::size_t>(uncompressed_size) - offset);

        if (spill != nullptr) {
            std::call_once(spill->once, [this] { spill->fd = DecompressToTempFile(); });
            if (spill->fd >= 0) {
                std::size_t done = 0;
                while (done < length) {
                    // Darwin's pread fails with EINVAL above INT_MAX bytes.
                    const std::size_t want = std::min<std::size_t>(length - done, 1_GiB);
                    const auto got = pread(spill->fd, data + done, want,
                                           static_cast<off_t>(offset + done));
                    if (got < 0 && errno == EINTR) {
                        continue;
                    }
                    if (got <= 0) {
                        if (got < 0) {
                            LOG_ERROR(Loader, "NUP: reading the decompressed {} failed: {}", name,
                                      std::strerror(errno));
                        }
                        break;
                    }
                    done += static_cast<std::size_t>(got);
                }
                return done;
            }
        }

        {
            std::scoped_lock lock{cache->mutex};
            if (const auto* cached = cache->Find(cache_index)) {
                std::memcpy(data, cached->data() + offset, length);
                return length;
            }
        }

        // Miss: decompress without holding the lock, then publish and copy.
        std::vector<u8> scratch = Decompress();
        if (scratch.empty()) {
            return 0;
        }
        {
            std::scoped_lock lock{cache->mutex};
            if (cache_enabled) {
                cache->Insert(cache_index, scratch);
            }
            if (const auto* cached = cache->Find(cache_index)) {
                std::memcpy(data, cached->data() + offset, length);
                return length;
            }
        }
        std::memcpy(data, scratch.data() + offset, length);
        return length;
    }

    std::size_t Write(const u8*, std::size_t, std::size_t) override {
        return 0;
    }

    bool Rename(std::string_view new_name) override {
        name = std::string(new_name);
        return true;
    }

private:
    std::vector<u8> Decompress() const {
        if (extent_size > backing->GetSize() || extent_offset > backing->GetSize() - extent_size) {
            return {};
        }
        const auto compressed = backing->ReadBytes(static_cast<std::size_t>(extent_size),
                                                   static_cast<std::size_t>(extent_offset));
        if (compressed.size() != extent_size) {
            return {};
        }
        std::vector<u8> out(static_cast<std::size_t>(uncompressed_size));
        const std::size_t result =
            ZSTD_decompress(out.data(), out.size(), compressed.data(), compressed.size());
        if (ZSTD_isError(result) || result != out.size()) {
            LOG_ERROR(Loader, "NUP zstd decompression failed for {}", name);
            return {};
        }
        return out;
    }

    // An unlinked file in the cache directory (not TMPDIR, which is on the system volume),
    // or -1 if the member doesn't fit there with room to spare.
    int CreateTempFile() const {
        constexpr u64 FreeSpaceMargin = 2_GiB;
        const auto dir = Common::FS::GetEdenPath(Common::FS::EdenPath::CacheDir);
        struct statvfs fs {};
        if (statvfs(dir.c_str(), &fs) != 0) {
            LOG_ERROR(Loader, "NUP: cannot query free space in {}: {}", dir.string(),
                      std::strerror(errno));
            return -1;
        }
        const u64 available = u64{fs.f_bavail} * fs.f_frsize;
        if (available < uncompressed_size + FreeSpaceMargin) {
            LOG_WARNING(Loader,
                        "NUP: {} MiB free in {}, too little to decompress {} ({} MiB) to a "
                        "temporary file; each read decompresses all of it",
                        available >> 20, dir.string(), name, uncompressed_size >> 20);
            return -1;
        }
        std::string path = (dir / "nup-spill-XXXXXX").string();
        const int fd = mkstemp(path.data());
        if (fd < 0) {
            LOG_ERROR(Loader, "NUP: cannot create {}: {}", path, std::strerror(errno));
            return -1;
        }
        unlink(path.c_str());
        fcntl(fd, F_SETFD, FD_CLOEXEC);
        return fd;
    }

    static bool WriteAll(int fd, const u8* data, std::size_t size) {
        while (size > 0) {
            const auto written = write(fd, data, std::min<std::size_t>(size, 1_GiB));
            if (written < 0 && errno == EINTR) {
                continue;
            }
            if (written <= 0) {
                return false;
            }
            data += written;
            size -= static_cast<std::size_t>(written);
        }
        return true;
    }

    // Streams the extent through zstd (memory: the frame's window) into a temporary file.
    // Returns its descriptor, or -1.
    int DecompressToTempFile() const {
        const auto start = std::chrono::steady_clock::now();
        if (extent_size > backing->GetSize() || extent_offset > backing->GetSize() - extent_size) {
            return -1;
        }
        const int fd = CreateTempFile();
        if (fd < 0) {
            return -1;
        }
        std::unique_ptr<ZSTD_DCtx, decltype(&ZSTD_freeDCtx)> dctx{ZSTD_createDCtx(), ZSTD_freeDCtx};
        bool ok = dctx != nullptr;
        if (ok) {
            // As ZSTD_decompress, which the cached path uses, accept any window size.
            ZSTD_DCtx_setParameter(dctx.get(), ZSTD_d_windowLogMax,
                                   ZSTD_dParam_getBounds(ZSTD_d_windowLogMax).upperBound);
        }
        std::vector<u8> in(8_MiB);
        std::vector<u8> decoded(8_MiB);
        u64 consumed = 0;
        u64 produced = 0;
        std::size_t remaining = 1; // ZSTD_decompressStream's "frame not finished" hint
        int write_errno = 0;
        while (ok && consumed < extent_size) {
            const std::size_t chunk =
                static_cast<std::size_t>(std::min<u64>(in.size(), extent_size - consumed));
            ok = backing->Read(in.data(), chunk, static_cast<std::size_t>(extent_offset + consumed)) == chunk;
            consumed += chunk;
            ZSTD_inBuffer input{in.data(), chunk, 0};
            // Also drain what the decoder still holds once the last input is in.
            while (ok && (input.pos < input.size || (consumed == extent_size && remaining != 0))) {
                ZSTD_outBuffer output{decoded.data(), decoded.size(), 0};
                remaining = ZSTD_decompressStream(dctx.get(), &output, &input);
                ok = !ZSTD_isError(remaining);
                if (ok && !WriteAll(fd, decoded.data(), output.pos)) {
                    write_errno = errno;
                    ok = false;
                }
                produced += output.pos;
                if (ok && input.pos == input.size && output.pos == 0) {
                    break;
                }
            }
        }
        if (!ok || remaining != 0 || produced != uncompressed_size) {
            LOG_ERROR(Loader, "NUP zstd decompression to a temporary file failed for {}{}{}", name,
                      write_errno != 0 ? ": " : "",
                      write_errno != 0 ? std::strerror(write_errno) : "");
            close(fd);
            return -1;
        }
        LOG_INFO(Loader, "NUP: {} ({} MiB) is too large to cache in memory, decompressed it to a "
                         "temporary file in {} in {} ms",
                 name, uncompressed_size >> 20,
                 Common::FS::GetEdenPath(Common::FS::EdenPath::CacheDir).string(),
                 std::chrono::duration_cast<std::chrono::milliseconds>(
                     std::chrono::steady_clock::now() - start)
                     .count());
        return fd;
    }

    struct Spill {
        std::once_flag once;
        int fd = -1;

        ~Spill() {
            if (fd >= 0) {
                close(fd);
            }
        }
    };

    VirtualFile backing;
    u64 extent_offset;
    u64 extent_size;
    u64 uncompressed_size;
    std::string name;
    std::shared_ptr<NupDecompressCache> cache;
    std::size_t cache_index;
    bool cache_enabled;
    std::shared_ptr<Spill> spill;
};

} // namespace


bool NupContainer::IsNupFile(const VirtualFile& file) {
    if (file == nullptr || file->GetSize() < SuperblockSize) {
        return false;
    }
    std::array<u8, 4> magic{};
    file->ReadObject(&magic, 0);
    return magic == HeaderMagic;
}

NupContainer::NupContainer(VirtualFile file_)
    : file(std::move(file_)), cache(std::make_shared<NupDecompressCache>()) {
    if (file == nullptr) {
        return;
    }
    if (Parse()) {
        status = Loader::ResultStatus::Success;
    } else if (status == Loader::ResultStatus::ErrorNullFile) {
        status = Loader::ResultStatus::ErrorNUPBadFormat;
    }
}

NupContainer::~NupContainer() = default;

bool NupContainer::Parse() {
    if (file->GetSize() < SuperblockSize) {
        status = Loader::ResultStatus::ErrorNUPBadFormat;
        return false;
    }
    Superblock super{};
    if (file->ReadObject(&super, 0) != sizeof(Superblock)) {
        status = Loader::ResultStatus::ErrorNUPBadFormat;
        return false;
    }
    if (super.magic != HeaderMagic || super.header_size < SuperblockSize || super.flags != 0) {
        status = Loader::ResultStatus::ErrorNUPBadFormat;
        return false;
    }
    toc_offset = super.toc_offset;
    toc_size = super.toc_size;
    blob_offset = super.blob_offset;
    file_size = super.file_size;
    if (file_size != file->GetSize() || toc_offset < SuperblockSize || blob_offset > file_size ||
        toc_offset > blob_offset || toc_size > blob_offset - toc_offset ||
        blob_offset % 0x10 != 0) {
        status = Loader::ResultStatus::ErrorNUPBadFormat;
        return false;
    }

    const auto toc = file->ReadBytes(static_cast<std::size_t>(toc_size),
                                     static_cast<std::size_t>(toc_offset));
    if (toc.size() != toc_size) {
        status = Loader::ResultStatus::ErrorNUPBadFormat;
        return false;
    }
    std::array<u8, 0x20> toc_hash{};
    if (!Sha256(toc.data(), toc.size(), toc_hash) || toc_hash != super.toc_sha256) {
        LOG_ERROR(Loader, "NUP TOC SHA-256 mismatch, the file is corrupt or was modified");
        status = Loader::ResultStatus::ErrorNUPBadFormat;
        return false;
    }

    TocHeader header{};
    if (toc.size() < sizeof(header)) {
        status = Loader::ResultStatus::ErrorNUPBadFormat;
        return false;
    }
    std::memcpy(&header, toc.data(), sizeof(header));
    if (header.magic != TocMagic || header.package_count == 0 ||
        static_cast<u32>(header.package_count) != super.package_count) {
        status = Loader::ResultStatus::ErrorNUPBadFormat;
        return false;
    }

    // The counts come from the file, so bound them by the TOC size before multiplying.
    if (header.dir_count > toc.size() / DirRecordSize ||
        header.file_count > toc.size() / FileRecordSize) {
        status = Loader::ResultStatus::ErrorNUPBadFormat;
        return false;
    }
    const u64 needed = TocHeaderSize + static_cast<u64>(header.package_count) * PackageRecordSize +
                       header.dir_count * DirRecordSize + header.file_count * FileRecordSize;
    if (needed > toc.size() || header.pool_offset < needed || header.pool_offset > toc.size() ||
        header.pool_size > toc.size() - header.pool_offset ||
        (header.pool_offset - needed) % sizeof(u32) != 0) {
        status = Loader::ResultStatus::ErrorNUPBadFormat;
        return false;
    }
    const u64 children_offset = needed;
    const u64 children_bytes = header.pool_offset - needed;
    const u8* base = toc.data();

    std::size_t pos = TocHeaderSize;
    packages.reserve(header.package_count);
    for (u32 i = 0; i < header.package_count; ++i) {
        PackageRecord record{};
        std::memcpy(&record, base + pos, sizeof(record));
        pos += PackageRecordSize;
        if (record.kind > static_cast<u8>(PackageKind::Addon) ||
            (record.flags & ~PackageFlagStandaloneUpdate) != 0 ||
            record.root_dir >= header.dir_count ||
            (record.exefs_dir != NoDir && record.exefs_dir >= header.dir_count) ||
            (record.romfs_dir != NoDir && record.romfs_dir >= header.dir_count)) {
            status = Loader::ResultStatus::ErrorNUPBadFormat;
            return false;
        }
        PackageInfo package;
        package.title_id = record.title_id;
        package.version = record.version;
        package.kind = static_cast<PackageKind>(record.kind);
        package.standalone_update = (record.flags & PackageFlagStandaloneUpdate) != 0;
        package.root_dir = record.root_dir;
        package.exefs_dir = record.exefs_dir;
        package.romfs_dir = record.romfs_dir;
        if (record.meta_size > 0 && record.meta_offset != 0 && record.meta_offset <= file_size &&
            record.meta_size <= file_size - record.meta_offset) {
            package.meta_offset = record.meta_offset;
            package.meta_size = record.meta_size;
        }
        packages.push_back(std::move(package));
    }

    dirs.resize(header.dir_count);
    for (u64 i = 0; i < header.dir_count; ++i) {
        DirRecord record{};
        std::memcpy(&record, base + pos, sizeof(record));
        pos += DirRecordSize;
        if (static_cast<u64>(record.first_child) + record.child_count >
                children_bytes / sizeof(u32) ||
            static_cast<u64>(record.name_offset) + record.name_length > header.pool_size) {
            status = Loader::ResultStatus::ErrorNUPBadFormat;
            return false;
        }
        dirs[i].name = std::string(reinterpret_cast<const char*>(base) + header.pool_offset +
                                       record.name_offset,
                                   record.name_length);
        dirs[i].first_child = record.first_child;
        dirs[i].child_count = record.child_count;
    }

    files.resize(header.file_count);
    for (u64 i = 0; i < header.file_count; ++i) {
        FileRecord record{};
        std::memcpy(&record, base + pos, sizeof(record));
        pos += FileRecordSize;
        if (record.codec > CodecZstd || record.codec_flags != 0 ||
            (record.size == 0 && (record.extent_offset != 0 || record.extent_size != 0)) ||
            (record.size != 0 &&
             (record.extent_size == 0 || record.extent_offset < blob_offset ||
              record.extent_offset % 0x10 != 0 || record.extent_offset > file_size ||
              record.extent_size > file_size - record.extent_offset)) ||
            static_cast<u64>(record.name_offset) + record.name_length > header.pool_size) {
            status = Loader::ResultStatus::ErrorNUPBadFormat;
            return false;
        }
        files[i].name = std::string(reinterpret_cast<const char*>(base) + header.pool_offset +
                                        record.name_offset,
                                    record.name_length);
        files[i].size = record.size;
        files[i].sha256 = record.sha256;
        files[i].extent_offset = record.extent_offset;
        files[i].extent_size = record.extent_size;
        files[i].codec = record.codec;
    }

    children.resize(children_bytes / sizeof(u32));
    std::memcpy(children.data(), base + children_offset, children_bytes);
    for (const u32 child : children) {
        if (child >= header.dir_count + header.file_count) {
            status = Loader::ResultStatus::ErrorNUPBadFormat;
            return false;
        }
    }

    if (!ValidateDirTree()) {
        status = Loader::ResultStatus::ErrorNUPBadFormat;
        return false;
    }

    for (auto& package : packages) {
        if (!ParseMeta(package)) {
            status = Loader::ResultStatus::ErrorNUPBadFormat;
            return false;
        }
    }
    return true;
}

bool NupContainer::ValidateDirTree() const {
    enum : u8 { Unvisited, InProgress, Done };
    struct Frame {
        u32 dir;
        u32 next;
    };
    std::vector<u8> state(dirs.size(), Unvisited);
    std::vector<u32> height(dirs.size(), 0);
    std::vector<Frame> stack;
    for (u32 start = 0; start < dirs.size(); ++start) {
        if (state[start] != Unvisited) {
            continue;
        }
        state[start] = InProgress;
        stack.push_back({start, 0});
        while (!stack.empty()) {
            const Frame frame = stack.back();
            const DirNode& node = dirs[frame.dir];
            if (frame.next == node.child_count) {
                state[frame.dir] = Done;
                stack.pop_back();
                if (!stack.empty()) {
                    u32& parent_height = height[stack.back().dir];
                    parent_height = std::max(parent_height, height[frame.dir] + 1);
                }
                continue;
            }
            ++stack.back().next;
            const u32 child = children[static_cast<std::size_t>(node.first_child) + frame.next];
            if (child >= dirs.size()) {
                continue;
            }
            if (state[child] == InProgress) {
                LOG_ERROR(Loader, "NUP directory tree contains a cycle");
                return false;
            }
            if (state[child] == Done) {
                height[frame.dir] = std::max(height[frame.dir], height[child] + 1);
            } else {
                state[child] = InProgress;
                stack.push_back({child, 0});
            }
            if (stack.size() + height[child] > MaxDirDepth) {
                LOG_ERROR(Loader, "NUP directory tree is nested too deeply");
                return false;
            }
        }
    }
    return true;
}

bool NupContainer::ParseMeta(PackageInfo& package) {
    if (package.meta_offset == 0) {
        return true;
    }
    const auto block = file->ReadBytes(static_cast<std::size_t>(package.meta_size),
                                       static_cast<std::size_t>(package.meta_offset));
    if (block.size() != package.meta_size) {
        return false;
    }
    std::size_t pos = 0;
    while (pos + TlvHeaderSize <= block.size()) {
        TlvHeader header{};
        std::memcpy(&header, block.data() + pos, sizeof(header));
        pos += TlvHeaderSize;
        if (pos + header.size > block.size()) {
            return false;
        }
        const u8* payload = block.data() + pos;
        pos += header.size;
        switch (header.type) {
        case MetaNpdm:
            package.npdm.assign(payload, payload + header.size);
            break;
        case MetaNacp:
            // The authored control.nacp; any other size is not one.
            if (header.size == sizeof(RawNACP)) {
                package.nacp.assign(payload, payload + header.size);
            }
            break;
        case MetaIcon:
            package.icon.assign(payload, payload + header.size);
            break;
        case MetaTitleName:
            package.title_name = std::string(reinterpret_cast<const char*>(payload), header.size);
            break;
        case MetaDisplayVersion:
            package.display_version =
                std::string(reinterpret_cast<const char*>(payload), header.size);
            break;
        case MetaPackageName:
            package.package_name = std::string(reinterpret_cast<const char*>(payload), header.size);
            break;
        case MetaLocalizedTitles:
        case MetaLocalizedIcons: {
            const bool is_title = header.type == MetaLocalizedTitles;
            std::size_t record_pos = 0;
            while (record_pos < header.size) {
                const u8 lang_length = payload[record_pos++];
                if (record_pos + lang_length + sizeof(u32) > header.size) {
                    return false;
                }
                const std::string lang(reinterpret_cast<const char*>(payload) + record_pos,
                                       lang_length);
                record_pos += lang_length;
                u32 data_length = 0;
                std::memcpy(&data_length, payload + record_pos, sizeof(data_length));
                record_pos += sizeof(data_length);
                if (record_pos + data_length > header.size) {
                    return false;
                }
                if (is_title) {
                    package.localized_titles.emplace_back(
                        lang, std::string(reinterpret_cast<const char*>(payload) + record_pos,
                                          data_length));
                } else {
                    package.localized_icons.emplace_back(
                        lang, std::vector<u8>(payload + record_pos,
                                              payload + record_pos + data_length));
                }
                record_pos += data_length;
            }
            break;
        }
        default:
            break;
        }
    }
    return true;
}

std::optional<std::size_t> NupContainer::FindPackage(PackageKind kind,
                                                     std::optional<u64> title_id) const {
    for (std::size_t i = 0; i < packages.size(); ++i) {
        if (packages[i].kind != kind) {
            continue;
        }
        if (title_id && packages[i].title_id != *title_id) {
            continue;
        }
        return i;
    }
    return std::nullopt;
}

std::optional<std::size_t> NupContainer::FindBasePackage() const {
    return FindPackage(PackageKind::Base);
}

std::optional<std::size_t> NupContainer::FindBestUpdatePackage() const {
    std::optional<std::size_t> best;
    for (std::size_t i = 0; i < packages.size(); ++i) {
        if (packages[i].kind != PackageKind::Update) {
            continue;
        }
        if (!best || packages[i].version > packages[*best].version) {
            best = i;
        }
    }
    return best;
}

std::optional<u32> NupContainer::FindDirectory(std::size_t package, std::string_view path) const {
    u32 index = packages[package].root_dir;
    for (;;) {
        const auto separator = path.find('/');
        const auto name = path.substr(0, separator);
        const auto& node = dirs[index];
        const auto entries = std::span{children}.subspan(node.first_child, node.child_count);
        auto child = std::ranges::find_if(entries, [&](u32 id) {
            return id < dirs.size() && dirs[id].name == name;
        });
        if (child == entries.end()) {
            child = std::ranges::find_if(entries, [&](u32 id) {
                return id < dirs.size() && Common::ToLower(dirs[id].name) == name;
            });
        }
        if (child == entries.end()) {
            return std::nullopt;
        }
        index = *child;
        if (separator == std::string_view::npos) {
            return index;
        }
        path.remove_prefix(separator + 1);
    }
}

bool NupContainer::IsLegacyBase(std::size_t index, u64 guest_id) {
    const auto& pkg = packages[index];
    const auto legacy = GetSwitch1ApplicationID(pkg.title_id);
    if (pkg.kind != PackageKind::Base || !IsEditionPair(legacy, guest_id)) {
        return false;
    }
    const auto dir = GetExeFSDir(index);
    const auto npdm = dir ? dir->GetFile("main.npdm") : nullptr;
    ProgramMetadata metadata;
    return npdm && metadata.Load(npdm) == Loader::ResultStatus::Success && !metadata.IsSwitch2() &&
           metadata.GetTitleID() == legacy;
}

bool NupContainer::HasNativeExecutable(std::size_t index, u64 program_id) {
    const auto dir = GetExeFSDir(index);
    const auto npdm = dir ? dir->GetFile("main.npdm") : nullptr;
    ProgramMetadata metadata;
    return npdm && IsDirectoryExeFS(dir) && metadata.Load(npdm) == Loader::ResultStatus::Success &&
           metadata.IsSwitch2() && metadata.GetTitleID() == program_id;
}

std::optional<NupContainer::ProgramSelection> NupContainer::SelectProgram() {
    if (status != Loader::ResultStatus::Success) {
        return std::nullopt;
    }
    auto base = FindBasePackage();
    auto update = FindBestUpdatePackage();
    auto base_dir = base ? GetExeFSDir(*base) : nullptr;
    const auto identity = base_dir ? base : update;
    if (!identity) {
        return std::nullopt;
    }
    const auto read = [](const VirtualDir& dir, ProgramMetadata& meta) {
        const auto npdm = dir ? dir->GetFile("main.npdm") : nullptr;
        return npdm && meta.Load(npdm) == Loader::ResultStatus::Success;
    };
    ProgramMetadata base_meta;
    bool have_base = read(base_dir, base_meta);
    u64 base_id = have_base ? base_meta.GetTitleID() : base ? packages[*base].title_id : 0;
    const bool legacy_base = have_base && !base_meta.IsSwitch2() && (base_id >> 56) == 1 &&
                             base_id == GetSwitch1ApplicationID(packages[*identity].title_id);
    const auto edition_id = [](u64 id) {
        return 0x0400000000000000ULL | (GetBaseTitleIDWithProgramIndex(id, 1) & 0x00FFFFFFFFFFFFFFULL);
    };
    // A multi-program archive may list program 0 before its native Edition executable.
    if (base && (!have_base || !base_meta.IsSwitch2()) && (base_id >> 56) == 1 &&
        base_id == GetBaseTitleID(base_id)) {
        for (std::size_t i = 0; i < packages.size(); ++i) {
            if (i == *base || packages[i].kind != PackageKind::Base) {
                continue;
            }
            const auto dir = GetExeFSDir(i);
            ProgramMetadata sibling;
            if (read(dir, sibling) && sibling.IsSwitch2() && IsDirectoryExeFS(dir) &&
                sibling.GetTitleID() == edition_id(base_id)) {
                base = i;
                base_dir = dir;
                base_meta = std::move(sibling);
                base_id = base_meta.GetTitleID();
                have_base = true;
                break;
            }
        }
    }
    // A native multi-program package historically applies its newest overlay, even
    // when it is labelled with a sibling's ID. Keep that behaviour unless the overlay
    // would actually boot the sibling's executable, or the sibling is the legacy base
    // of this Edition. A relabelled legacy base can carry either prefix on its patch.
    // A data-only base supplies no identity: the update owns both ID and executable.
    if (base && base_dir && update) {
        const u64 target = GetProgramFromPatchId(packages[*update].title_id);
        const u64 selected_id = packages[*base].title_id;
        auto sibling = FindPackage(PackageKind::Base, target);
        if (!sibling && IsEditionPair(target, base_id)) {
            sibling = FindPackage(PackageKind::Base, GetBaseTitleID(base_id));
        }
        if (sibling && *sibling != *base && target != selected_id) {
            ProgramMetadata patch_meta;
            const bool legacy_sibling = IsLegacyBase(*sibling, base_id);
            const bool wrong_program = legacy_sibling
                ? !HasNativeExecutable(*update, base_id)
                : read(GetExeFSDir(*update), patch_meta) && patch_meta.GetTitleID() == target &&
                      target != base_id;
            if (wrong_program) {
                update.reset();
                for (std::size_t i = 0; i < packages.size(); ++i) {
                    if (packages[i].kind != PackageKind::Update ||
                        (update && packages[i].version <= packages[*update].version)) {
                        continue;
                    }
                    const u64 id = GetProgramFromPatchId(packages[i].title_id);
                    // An Edition executable can still carry the original program's label.
                    const bool original = legacy_sibling &&
                        (IsEditionPair(id, base_id) || id == GetBaseTitleID(base_id));
                    if (id == selected_id || (original && HasNativeExecutable(i, base_id))) {
                        update = i;
                    }
                }
            }
        }
    }
    const auto select_base = [&]() -> std::optional<ProgramSelection> {
        if (!have_base || !IsDirectoryExeFS(base_dir)) {
            return std::nullopt;
        }
        return ProgramSelection{*identity, base, update, base_dir, base_id,
                                base_meta.IsSwitch2(), {}, legacy_base, base};
    };
    if (!update) {
        return select_base();
    }
    const auto& patch = packages[*update];
    const auto update_dir = GetExeFSDir(*update);
    ProgramMetadata metadata;
    const bool have_update = read(update_dir, metadata);
    const u64 expected = edition_id(patch.title_id);
    const u64 legacy = GetBaseTitleID(GetSwitch1ApplicationID(expected));
    const bool compatible = (!base_dir && !base_id) || base_id == expected ||
                            (base_id == legacy && (!have_base || !base_meta.IsSwitch2()));
    if (compatible && (patch.title_id >> 56 == 1 || patch.title_id >> 56 == 4)) {
        for (const auto root : {"program1", "program/1", "program/program1"}) {
            const auto index = FindDirectory(*update, fmt::format("{}/exefs", root));
            if (!index) {
                continue;
            }
            const bool direct = *index == patch.exefs_dir;
            if (!direct && have_update && (metadata.IsSwitch2() || metadata.GetTitleID() != legacy)) {
                continue;
            }
            const auto dir = direct ? update_dir : BuildPackageDir(*index, false);
            ProgramMetadata embedded;
            if (read(dir, embedded) && IsDirectoryExeFS(dir) && embedded.IsSwitch2() &&
                embedded.GetTitleID() == expected) {
                const auto romfs = direct && patch.romfs_dir != NoDir
                                       ? std::nullopt
                                       : FindDirectory(*update, fmt::format("{}/romfs", root));
                return ProgramSelection{*identity, base, update, dir, expected, true, romfs,
                                        legacy_base, update};
            }
        }
    }
    if (!update_dir) {
        return select_base();
    }
    if (!have_update || !IsDirectoryExeFS(update_dir)) {
        return std::nullopt;
    }
    const auto id = metadata.GetTitleID();
    if (have_base && base_meta.IsSwitch2() && !metadata.IsSwitch2() &&
        IsEditionPair(id, base_id)) {
        return select_base();
    }
    const bool update_owned = !base_dir && id == GetProgramFromPatchId(patch.title_id) &&
                              GetBaseTitleID(id) == GetBaseTitleID(base_id);
    if (metadata.IsSwitch2() && base_id && id != base_id && !update_owned &&
        !IsEditionPair(base_id, id)) {
        return std::nullopt;
    }
    return ProgramSelection{*identity, base, update, update_dir, id,
                            metadata.IsSwitch2(), {}, legacy_base, update};
}

std::optional<std::size_t> NupContainer::FindUpgradePack(u64 program_id) const {
    if ((program_id >> 56) != 4) {
        return std::nullopt;
    }
    // Inspect only the table of contents. Classification must not build a RomFS or
    // probe compressed game data, including for add-ons that will not be mounted.
    const auto marked = [&](auto&& self, u32 index, bool root, bool system) -> bool {
        const auto& node = dirs[index];
        for (u32 child : std::span{children}.subspan(node.first_child, node.child_count)) {
            if (child < dirs.size()) {
                if (self(self, child, false, root && dirs[child].name == "System")) {
                    return true;
                }
            } else {
                const auto& name = files[child - dirs.size()].name;
                if ((system && name == "AoCUpgradeVersion.txt") ||
                    name.find(".Nin_Ounce") != std::string::npos) {
                    return true;
                }
            }
        }
        return false;
    };
    const u64 aoc = GetAOCBaseTitleID(GetSwitch1ApplicationID(program_id));
    std::optional<std::size_t> pack;
    for (std::size_t i = 0; i < packages.size(); ++i) {
        const auto& pkg = packages[i];
        if (pkg.kind == PackageKind::Addon && pkg.title_id >= aoc &&
            pkg.title_id <= aoc + AOC_TITLE_ID_MASK && pkg.romfs_dir != NoDir &&
            (!pack || pkg.version > packages[*pack].version) && marked(marked, pkg.romfs_dir, true, false)) {
            pack = i;
        }
    }
    return pack;
}

VirtualDir NupContainer::GetProgramRomFS(const ProgramSelection& program, bool allow_upgrade) {
    auto merged = MergeShadowDirs(program.base ? GetRomFSDir(*program.base) : nullptr,
                                  program.update ? GetRomFSDir(*program.update) : nullptr);
    if (allow_upgrade && program.switch2 == true) {
        if (const auto pack = FindUpgradePack(program.program_id)) {
            merged = MergeShadowDirs(merged, GetRomFSDir(*pack));
        }
    }
    if (program.embedded_romfs) {
        merged = MergeShadowDirs(merged, BuildPackageDir(*program.embedded_romfs, true));
    }
    return merged;
}

VirtualDir NupContainer::GetSiblingRomFS(const ProgramSelection& program, std::size_t index) {
    const auto& pkg = packages[index];
    const u64 base = GetBaseTitleID(program.program_id);
    const u64 pkg_base = GetBaseTitleID(pkg.title_id);
    const u64 offset = pkg.title_id - pkg_base;
    if (pkg.kind != PackageKind::Base || offset > 0xFF || base + offset == program.program_id ||
        (pkg_base != base && pkg_base != GetSwitch1ApplicationID(base))) {
        return nullptr;
    }
    const bool legacy_sibling = IsLegacyBase(index, program.program_id);
    const u64 original_id = legacy_sibling ? GetSwitch1ApplicationID(pkg.title_id) : pkg.title_id;
    std::optional<std::size_t> update;
    for (std::size_t i = 0; i < packages.size(); ++i) {
        const auto& patch = packages[i];
        const auto target = GetProgramFromPatchId(patch.title_id);
        if (patch.kind == PackageKind::Update && i != program.update &&
            (target == original_id || target == base + offset) &&
            (!update || patch.version > packages[*update].version) &&
            (!legacy_sibling || !HasNativeExecutable(i, program.program_id))) {
            update = i;
        }
    }
    return MergeShadowDirs(GetRomFSDir(index), update ? GetRomFSDir(*update) : nullptr);
}

VirtualFile NupContainer::OpenFile(std::size_t file_index) {
    if (file_index >= files.size()) {
        return nullptr;
    }
    return OpenFileAs(file_index, files[file_index].name);
}

VirtualFile NupContainer::OpenFileAs(std::size_t file_index, const std::string& name) {
    const FileNode& node = files[file_index];
    if (node.size == 0) {
        return std::make_shared<VectorVfsFile>(std::vector<u8>{}, name);
    }
    if (node.codec == CodecRaw) {
        return std::make_shared<OffsetVfsFile>(
            file, static_cast<std::size_t>(node.extent_size),
            static_cast<std::size_t>(node.extent_offset), name);
    }
    return std::make_shared<NupVfsFile>(file, node.extent_offset, node.extent_size, node.size,
                                        name, cache, file_index);
}


std::optional<bool> NupContainer::HasZstdMagic(std::size_t file_index) const {
    const FileNode& node = files[file_index];
    if (node.size < ZstdMagic.size()) {
        return false;
    }
    std::array<u8, 4> head{};
    if (node.codec == CodecRaw) {
        if (file->Read(head.data(), head.size(), static_cast<std::size_t>(node.extent_offset)) !=
            head.size()) {
            return std::nullopt;
        }
        return head == ZstdMagic;
    }
    // The first block decodes the first bytes, and a block takes at most 128 KiB plus headers.
    const std::size_t compressed_size =
        static_cast<std::size_t>(std::min<u64>(node.extent_size, 132 * 1024));
    const auto compressed =
        file->ReadBytes(compressed_size, static_cast<std::size_t>(node.extent_offset));
    std::unique_ptr<ZSTD_DCtx, decltype(&ZSTD_freeDCtx)> dctx{ZSTD_createDCtx(), &ZSTD_freeDCtx};
    if (compressed.size() != compressed_size || !dctx) {
        return std::nullopt;
    }
    ZSTD_DCtx_setParameter(dctx.get(), ZSTD_d_windowLogMax,
                           ZSTD_dParam_getBounds(ZSTD_d_windowLogMax).upperBound);
    ZSTD_inBuffer input{compressed.data(), compressed.size(), 0};
    ZSTD_outBuffer output{head.data(), head.size(), 0};
    while (output.pos < output.size && input.pos < input.size) {
        if (ZSTD_isError(ZSTD_decompressStream(dctx.get(), &output, &input))) {
            return std::nullopt;
        }
    }
    if (output.pos < output.size) {
        return std::nullopt;
    }
    return head == ZstdMagic;
}

std::optional<std::size_t> NupContainer::FindStandIn(std::size_t damaged,
                                                     std::span<const std::size_t> siblings) const {
    // Same directory and same last name token ("Nrm.bntx.zs"), longest common name prefix,
    // then the closest size: a texture of the same kind and, often, the same resolution.
    const std::string& name = files[damaged].name;
    const std::size_t separator = name.rfind('_');
    if (separator == std::string::npos) {
        return std::nullopt;
    }
    const std::string_view suffix = std::string_view{name}.substr(separator + 1);
    std::optional<std::size_t> best;
    std::size_t best_prefix = 0;
    u64 best_gap = 0;
    for (const std::size_t candidate : siblings) {
        const std::string& other = files[candidate].name;
        if (candidate == damaged || other.size() <= suffix.size() || !other.ends_with(suffix) ||
            other[other.size() - suffix.size() - 1] != '_') {
            continue;
        }
        const auto mismatch = std::ranges::mismatch(name, other);
        const auto prefix = static_cast<std::size_t>(mismatch.in1 - name.begin());
        const u64 size = files[candidate].size;
        const u64 gap = size > files[damaged].size ? size - files[damaged].size
                                                   : files[damaged].size - size;
        if (best && (prefix < best_prefix || (prefix == best_prefix && gap >= best_gap))) {
            continue;
        }
        if (HasZstdMagic(candidate) != true) {
            continue;
        }
        best = candidate;
        best_prefix = prefix;
        best_gap = gap;
    }
    return best;
}

void NupContainer::BuildDirTree(u32 dir_index, VectorVfsDirectory& out, bool serve_stand_ins) {
    const DirNode& node = dirs[dir_index];
    const u64 end = static_cast<u64>(node.first_child) + node.child_count;
    std::vector<std::size_t> dir_files;
    std::vector<std::size_t> damaged;
    for (u64 slot = node.first_child; slot < end; ++slot) {
        const u32 child = children[slot];
        if (child >= dirs.size()) {
            const std::size_t index = child - static_cast<u32>(dirs.size());
            dir_files.push_back(index);
            // A game .zs is already compressed, so the NUP only recompresses one that shrinks,
            // which a zeroed range does: only those members need their header checked.
            const FileNode& member = files[index];
            if (serve_stand_ins && member.codec == CodecZstd && member.name.ends_with(".zs") &&
                HasZstdMagic(index) == false) {
                damaged.push_back(index);
            } else {
                out.AddFile(OpenFile(index));
            }
        } else {
            auto sub = std::make_shared<VectorVfsDirectory>(std::vector<VirtualFile>{},
                                                            std::vector<VirtualDir>{},
                                                            dirs[child].name);
            BuildDirTree(child, *sub, serve_stand_ins);
            out.AddDirectory(sub);
        }
    }
    for (const std::size_t index : damaged) {
        const std::optional<std::size_t> stand_in = FindStandIn(index, dir_files);
        if (!stand_in) {
            LOG_WARNING(Loader,
                        "NUP: {} has no zstd header, so this dump is damaged and the game cannot "
                        "load the file. Dump the game again.",
                        files[index].name);
            out.AddFile(OpenFile(index));
            continue;
        }
        LOG_WARNING(Loader,
                    "NUP: {} has no zstd header, so this dump is damaged. Serving {} in its place, "
                    "a different texture; dump the game again to get the original.",
                    files[index].name, files[*stand_in].name);
        out.AddFile(OpenFileAs(*stand_in, files[index].name));
    }
}

VirtualDir NupContainer::BuildPackageDir(u32 dir_index, bool serve_stand_ins) {
    auto out = std::make_shared<VectorVfsDirectory>(std::vector<VirtualFile>{},
                                                    std::vector<VirtualDir>{}, dirs[dir_index].name);
    BuildDirTree(dir_index, *out, serve_stand_ins);
    return out;
}

VirtualDir NupContainer::GetExeFSDir(std::size_t package_index) {
    if (package_index >= packages.size() || packages[package_index].exefs_dir == NoDir) {
        return nullptr;
    }
    if (exefs_dir_cache.size() <= package_index) {
        exefs_dir_cache.resize(packages.size());
    }
    if (exefs_dir_cache[package_index] == nullptr) {
        // A package packed without an executable has an ExeFS folder with nothing in it.
        auto dir = BuildPackageDir(packages[package_index].exefs_dir, false);
        if (dir->GetFiles().empty() && dir->GetSubdirectories().empty()) {
            return nullptr;
        }
        exefs_dir_cache[package_index] = std::move(dir);
    }
    return exefs_dir_cache[package_index];
}

VirtualDir NupContainer::GetRomFSDir(std::size_t package_index) {
    if (package_index >= packages.size() || packages[package_index].romfs_dir == NoDir) {
        return nullptr;
    }
    if (romfs_dir_cache.size() <= package_index) {
        romfs_dir_cache.resize(packages.size());
    }
    if (romfs_dir_cache[package_index] == nullptr) {
        // Only the game sees stand-ins; other package readers get the stored bytes.
        romfs_dir_cache[package_index] = BuildPackageDir(packages[package_index].romfs_dir, true);
    }
    return romfs_dir_cache[package_index];
}

VirtualDir NupContainer::MergeShadowDirs(const VirtualDir& base, const VirtualDir& overlay) {
    if (base == nullptr) {
        return overlay;
    }
    if (overlay == nullptr) {
        return base;
    }

    std::map<std::string, VirtualFile, std::less<>> file_map;
    for (const auto& entry : base->GetFiles()) {
        file_map.insert_or_assign(entry->GetName(), entry);
    }
    for (const auto& entry : overlay->GetFiles()) {
        file_map.insert_or_assign(entry->GetName(), entry);
    }

    std::map<std::string, VirtualDir, std::less<>> dir_map;
    for (const auto& entry : base->GetSubdirectories()) {
        dir_map.insert_or_assign(entry->GetName(), entry);
    }
    for (const auto& entry : overlay->GetSubdirectories()) {
        const auto it = dir_map.find(entry->GetName());
        if (it != dir_map.end()) {
            dir_map.insert_or_assign(entry->GetName(), MergeShadowDirs(it->second, entry));
        } else {
            dir_map.insert_or_assign(entry->GetName(), entry);
        }
    }

    std::vector<VirtualFile> merged_files;
    merged_files.reserve(file_map.size());
    for (const auto& [_, entry] : file_map) {
        merged_files.push_back(entry);
    }
    std::vector<VirtualDir> merged_dirs;
    merged_dirs.reserve(dir_map.size());
    for (const auto& [_, entry] : dir_map) {
        merged_dirs.push_back(entry);
    }
    return std::make_shared<VectorVfsDirectory>(std::move(merged_files), std::move(merged_dirs),
                                                base->GetName());
}

Loader::ResultStatus NupContainer::VerifyIntegrity(
    std::function<bool(std::size_t, std::size_t)> progress_callback) const {
    // Every member is read from its extent in pieces and hashed on the way, a compressed one
    // through a decoder as DecompressToTempFile's: a whole member can be 15 GB, and a damaged
    // record can name any size.
    using Failure = std::string_view;
    std::vector<u8> in(1_MiB);
    std::vector<u8> decoded(1_MiB);
    std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)> hash{EVP_MD_CTX_new(),
                                                                 &EVP_MD_CTX_free};
    std::unique_ptr<ZSTD_DCtx, decltype(&ZSTD_freeDCtx)> dctx{ZSTD_createDCtx(), &ZSTD_freeDCtx};
    if (!hash || !dctx) {
        return Loader::ResultStatus::ErrorIntegrityVerificationFailed;
    }
    ZSTD_DCtx_setParameter(dctx.get(), ZSTD_d_windowLogMax,
                           ZSTD_dParam_getBounds(ZSTD_d_windowLogMax).upperBound);

    // Progress counts the bytes of the extents, which lie in the file (Parse).
    u64 total = 0;
    for (const FileNode& node : files) {
        total += node.extent_size;
    }
    u64 done = 0;
    bool cancelled = false;
    // Also called for output: a small extent can decode to gigabytes.
    const auto go_on = [&] {
        cancelled = progress_callback && total != 0 && !progress_callback(done, total);
        return !cancelled;
    };

    const auto verify = [&](const FileNode& node) -> Failure {
        const bool compressed = node.codec != CodecRaw && node.size != 0;
        EVP_DigestInit_ex(hash.get(), EVP_sha256(), nullptr);
        ZSTD_DCtx_reset(dctx.get(), ZSTD_reset_session_only);
        u64 produced = 0;
        std::size_t remaining = 0; // ZSTD_decompressStream's "frame not finished" hint
        for (u64 consumed = 0; consumed < node.extent_size;) {
            const std::size_t chunk =
                static_cast<std::size_t>(std::min<u64>(in.size(), node.extent_size - consumed));
            if (file->Read(in.data(), chunk,
                           static_cast<std::size_t>(node.extent_offset + consumed)) != chunk) {
                return "short read";
            }
            consumed += chunk;
            done += chunk;
            if (!compressed) {
                EVP_DigestUpdate(hash.get(), in.data(), chunk);
                produced += chunk;
                if (!go_on()) {
                    return "canceled";
                }
                continue;
            }
            ZSTD_inBuffer input{in.data(), chunk, 0};
            ZSTD_outBuffer output{};
            do { // Until the input is used and the decoder holds no more output for it.
                output = {decoded.data(), decoded.size(), 0};
                remaining = ZSTD_decompressStream(dctx.get(), &output, &input);
                if (ZSTD_isError(remaining)) {
                    return ZSTD_getErrorName(remaining);
                }
                produced += output.pos;
                if (produced > node.size) {
                    return "more data than its size";
                }
                EVP_DigestUpdate(hash.get(), decoded.data(), output.pos);
                if (!go_on()) {
                    return "canceled";
                }
            } while (input.pos < input.size || (remaining != 0 && output.pos == output.size));
        }
        if (produced != node.size || remaining != 0) {
            return "the data does not end at its size";
        }
        std::array<u8, 0x20> digest{};
        unsigned int length = 0;
        EVP_DigestFinal_ex(hash.get(), digest.data(), &length);
        return length == digest.size() && digest == node.sha256 ? "" : "SHA-256 mismatch";
    };
    for (const FileNode& node : files) {
        if (const Failure failure = verify(node); !failure.empty()) {
            if (!cancelled) {
                LOG_ERROR(Loader, "NUP integrity check failed for {}: {}", node.name, failure);
            }
            return Loader::ResultStatus::ErrorIntegrityVerificationFailed;
        }
    }
    return Loader::ResultStatus::Success;
}

} // namespace FileSys
