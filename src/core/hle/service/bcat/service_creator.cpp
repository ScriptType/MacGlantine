// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2018 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <fmt/format.h>

#include "core/core.h"
#include "core/file_sys/control_metadata.h"
#include "core/file_sys/patch_manager.h"
#include "core/file_sys/romfs.h"
#include "core/file_sys/vfs/vfs_layered.h"
#include "core/file_sys/vfs/vfs_offset.h"
#include "core/file_sys/vfs/vfs_vector.h"
#include "core/hle/service/bcat/bcat_service.h"
#include "core/hle/service/bcat/delivery_cache_storage_service.h"
#include "core/hle/service/bcat/service_creator.h"
#include "core/hle/service/cmif_serialization.h"
#include "core/hle/service/filesystem/filesystem.h"
#include "core/hle/service/filesystem/romfs_controller.h"
#include "core/internal_network/closed_network.h"
#include "core/loader/loader.h"

namespace Service::BCAT {

namespace {
/// What the servers would have put into the delivery cache of a game in a closed network, or nullptr. The Duskbloods
/// Network Test opens Regulation/regulation_nt_A_B.bin (A and B: the first two numbers of its version) and goes no further
/// without it; the file of that name in its own RomFS serves.
FileSys::VirtualDir ClosedNetworkDelivery(Core::System& system, u64 process_id) {
    if (!Network::ClosedNetwork::Active()) {
        return nullptr;
    }
    u64 program_id{};
    std::shared_ptr<FileSystem::SaveDataController> save_data;
    std::shared_ptr<FileSystem::RomFsController> romfs;
    if (system.GetFileSystemController()
            .OpenProcess(&program_id, &save_data, &romfs, process_id)
            .IsError()) {
        return nullptr;
    }
    const auto files = FileSys::ExtractRomFS(romfs->OpenRomFSCurrentProcess());
    const auto regulation = files ? files->GetFile("regulation_nt.bin") : nullptr;
    if (!regulation) {
        LOG_ERROR(Service_BCAT, "closed network: the game has no regulation file");
        return nullptr;
    }
    // The version the game itself is told (IApplicationFunctions::GetDisplayVersion): a package without installed control
    // data has it from its loader.
    std::string version;
    if (const auto control =
            FileSys::PatchManager::GetMetadataFromBaseOrUpdate(system, program_id).first) {
        version = control->GetVersionString();
    } else {
        system.GetAppLoader().ReadDisplayVersion(version);
    }
    const size_t first = version.find('.');
    const size_t second = first == std::string::npos ? first : version.find('.', first + 1);
    if (second == std::string::npos) {
        LOG_ERROR(Service_BCAT, "closed network: version {} has no two parts", version);
        return nullptr;
    }
    const auto name = fmt::format("regulation_nt_{}_{}.bin", version.substr(0, first),
                                  version.substr(first + 1, second - first - 1));
    LOG_INFO(Service_BCAT, "closed network: Regulation/{}, {} bytes, from the game itself", name,
             regulation->GetSize());
    const FileSys::VirtualFile file =
        std::make_shared<FileSys::OffsetVfsFile>(regulation, regulation->GetSize(), 0, name);
    const FileSys::VirtualDir directory = std::make_shared<FileSys::VectorVfsDirectory>(
        std::vector{file}, std::vector<FileSys::VirtualDir>{}, "Regulation");
    return std::make_shared<FileSys::VectorVfsDirectory>(std::vector<FileSys::VirtualFile>{},
                                                         std::vector{directory});
}
} // Anonymous namespace

std::unique_ptr<BcatBackend> CreateBackendFromSettings([[maybe_unused]] Core::System& system,
                                                       DirectoryGetter getter) {
    return std::make_unique<NullBcatBackend>(std::move(getter));
}

IServiceCreator::IServiceCreator(Core::System& system_, const char* name_)
    : ServiceFramework{system_, name_}, fsc{system.GetFileSystemController()} {
    // clang-format off
    static const FunctionInfo functions[] = {
        {0, D<&IServiceCreator::CreateBcatService>, "CreateBcatService"},
        {1, D<&IServiceCreator::CreateDeliveryCacheStorageService>, "CreateDeliveryCacheStorageService"},
        {2, D<&IServiceCreator::CreateDeliveryCacheStorageServiceWithApplicationId>, "CreateDeliveryCacheStorageServiceWithApplicationId"},
        {3, nullptr, "CreateDeliveryCacheProgressService"},
        {4, nullptr, "CreateDeliveryCacheProgressServiceWithApplicationId"},
    };
    // clang-format on

    RegisterHandlers(functions);

    backend =
        CreateBackendFromSettings(system_, [this](u64 tid) { return fsc.GetBCATDirectory(tid); });
}

IServiceCreator::~IServiceCreator() = default;

Result IServiceCreator::CreateBcatService(ClientProcessId process_id,
                                          OutInterface<IBcatService> out_interface) {
    LOG_INFO(Service_BCAT, "called, process_id={}", process_id.pid);
    *out_interface =
        std::make_shared<IBcatService>(system, *backend, system.ResolveCallerProgramId(*process_id));
    R_SUCCEED();
}

Result IServiceCreator::CreateDeliveryCacheStorageService(
    ClientProcessId process_id, OutInterface<IDeliveryCacheStorageService> out_interface) {
    LOG_INFO(Service_BCAT, "called, process_id={}", process_id.pid);

    const auto title_id = system.ResolveCallerProgramId(*process_id);
    auto root = fsc.GetBCATDirectory(title_id);
    if (const auto delivery = ClosedNetworkDelivery(system, *process_id)) {
        // A file the user put into the cache goes first.
        root = root ? FileSys::LayeredVfsDirectory::MakeLayeredDirectory({root, delivery}) : delivery;
    }
    *out_interface = std::make_shared<IDeliveryCacheStorageService>(system, std::move(root));
    R_SUCCEED();
}

Result IServiceCreator::CreateDeliveryCacheStorageServiceWithApplicationId(
    u64 application_id, OutInterface<IDeliveryCacheStorageService> out_interface) {
    LOG_DEBUG(Service_BCAT, "called, application_id={:016X}", application_id);
    *out_interface = std::make_shared<IDeliveryCacheStorageService>(
        system, fsc.GetBCATDirectory(application_id));
    R_SUCCEED();
}

} // namespace Service::BCAT
