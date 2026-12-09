// SPDX-FileCopyrightText: Copyright 2026 MacGlantine contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// The save paths of SaveHistory (save_history.h), from the core's own path rule.

#include <algorithm>
#include <cstring>

#include <fmt/format.h>

#include "core/file_sys/savedata_factory.h"
#include "common/uuid.h"
#include "core/file_sys/vfs/vfs.h"
#include "frontend_common/save_history.h"

namespace FrontendCommon::SaveHistory {

namespace {

std::string Relative(std::string path) {
    while (!path.empty() && path.front() == '/') {
        path.erase(path.begin());
    }
    return path;
}

} // namespace

std::string AccountSavePath(const FileSys::VirtualDir& save_dir, u64 program_id, u128 user) {
    if (save_dir == nullptr) {
        return {};
    }
    return Relative(FileSys::SaveDataFactory::GetFullPath(
        {}, save_dir, FileSys::SaveDataSpaceId::User, FileSys::SaveDataType::Account, program_id,
        user, 0));
}

std::string DeviceSavePath(const FileSys::VirtualDir& save_dir, u64 program_id) {
    if (save_dir == nullptr) {
        return {};
    }
    return Relative(FileSys::SaveDataFactory::GetFullPath(
        {}, save_dir, FileSys::SaveDataSpaceId::User, FileSys::SaveDataType::Device, program_id,
        {}, 0));
}

std::vector<std::string> SavePaths(const FileSys::VirtualDir& save_dir, u64 program_id,
                                   u128 user) {
    std::vector<std::string> paths;
    if (user != u128{}) {
        paths.push_back(AccountSavePath(save_dir, program_id, user));
    }
    const std::string device = DeviceSavePath(save_dir, program_id);
    if (std::find(paths.begin(), paths.end(), device) == paths.end()) {
        paths.push_back(device);
    }
    std::erase_if(paths, [program_id](const std::string& path) { return !ValidSavePath(path, program_id); });
    return paths;
}

std::vector<std::string> AllSavePaths(u64 program_id, u128 user) {
    const u64 base = program_id & ~u64{0xFF};
    std::vector<std::string> paths;
    if (user != u128{}) {
        Common::UUID uuid;
        std::memcpy(uuid.uuid.data(), user.data(), sizeof(Common::UUID));
        paths.push_back(fmt::format("user/save/{:016X}/{:016X}{:016X}/{:016X}", 0, user[1], user[0],
                                    program_id));
        paths.push_back(fmt::format("user/save/account/{}/{:016X}/0", uuid.RawString(), base));
    }
    paths.push_back(fmt::format("user/save/{:016X}/{:016X}{:016X}/{:016X}", 0, 0, 0, program_id));
    paths.push_back(fmt::format("user/save/device/{:016X}/0", base));
    return paths;
}

} // namespace FrontendCommon::SaveHistory
