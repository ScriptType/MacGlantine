// SPDX-FileCopyrightText: Copyright 2020 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include "common/nx2_direct_hook.h"
#include "common/nx2_mem_census.h"
#include "core/device_memory.h"
#include "hle/kernel/board/nintendo/nx/k_system_control.h"

namespace Core {

#ifdef HAS_NCE
constexpr size_t VirtualReserveSize = 1ULL << 38;
#else
constexpr size_t VirtualReserveSize = 1ULL << 39;
#endif

DeviceMemory::DeviceMemory()
    : buffer{Kernel::Board::Nintendo::Nx::KSystemControl::Init::GetIntendedMemorySize(),
             VirtualReserveSize, Common::HostMemory::BackingMode::Deferred} {
    const u64 pages = buffer.BackingSize() >> 12;
    map_refs = std::make_unique<std::atomic<u8>[]>(pages);
    Common::Nx2Direct::g_map_refs_pages = pages;
    Common::Nx2Direct::g_map_refs = map_refs.get();
    buffer.RegisterMemCensus();
}

DeviceMemory::~DeviceMemory() {
    if (Common::Nx2Direct::g_map_refs == map_refs.get()) {
        Common::Nx2Direct::g_map_refs = nullptr;
        Common::Nx2Direct::g_map_refs_pages = 0;
    }
    Common::MemCensus::SetGuestBacking(nullptr, 0);
    Common::MemCensus::SetGranules(nullptr, 0, 0, 0);
}

} // namespace Core
