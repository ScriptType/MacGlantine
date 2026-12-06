// SPDX-FileCopyrightText: 2023 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include "core/device_memory_manager.inc"
#include "video_core/host1x/gpu_device_memory_manager.h"
#include "video_core/nx2_direct.h"
#include "video_core/rasterizer_interface.h"

namespace Tegra {

struct MaxwellDeviceMethods {
    static inline void MarkRegionCaching(Core::Memory::Memory* interface, VAddr address,
                                         size_t size, bool caching) {
        interface->RasterizerMarkRegionCached(address, size, caching);
    }

    static inline void MarkRegionReadTrap(Core::Memory::Memory* interface, VAddr address,
                                          size_t size) {
        interface->RasterizerArmReadTraps(address, size);
    }

    static inline Common::Nx2Direct::LeaseMiss MarkRegionLeased(Core::Memory::Memory* interface,
                                                                VAddr address, size_t size,
                                                                u8 mode, u64 expected_offset) {
        return interface->RasterizerMarkRegionLeased(address, size, mode, expected_offset);
    }

    static inline u64 LeaseDomain(const Core::Memory::Memory* interface) {
        return interface->RasterizerLeaseDomain();
    }

    /// Device pages mapped to an owner no lease protects stop being direct.
    static inline void RetireDirect(DAddr address, size_t size) {
        VideoCommon::Nx2Direct::Pages::Retire(address, size);
    }

    static inline void AcknowledgeLeases(Core::Memory::Memory* interface) {
        interface->RasterizerAcknowledgeLeases();
    }
};

} // namespace Tegra

template struct Core::DeviceMemoryManagerAllocator<Tegra::MaxwellDeviceTraits>;
template class Core::DeviceMemoryManager<Tegra::MaxwellDeviceTraits>;

template const u8* Tegra::MaxwellDeviceMemoryManager::GetPointer<u8>(DAddr addr) const;
template u8* Tegra::MaxwellDeviceMemoryManager::GetPointer<u8>(DAddr addr);

template u8 Tegra::MaxwellDeviceMemoryManager::Read<u8>(DAddr addr) const;
template u16 Tegra::MaxwellDeviceMemoryManager::Read<u16>(DAddr addr) const;
template u32 Tegra::MaxwellDeviceMemoryManager::Read<u32>(DAddr addr) const;
template u64 Tegra::MaxwellDeviceMemoryManager::Read<u64>(DAddr addr) const;
template void Tegra::MaxwellDeviceMemoryManager::Write<u8>(DAddr addr, u8 data);
template void Tegra::MaxwellDeviceMemoryManager::Write<u16>(DAddr addr, u16 data);
template void Tegra::MaxwellDeviceMemoryManager::Write<u32>(DAddr addr, u32 data);
template void Tegra::MaxwellDeviceMemoryManager::Write<u64>(DAddr addr, u64 data);