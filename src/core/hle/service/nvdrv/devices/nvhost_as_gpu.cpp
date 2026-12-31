// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: 2021 yuzu Emulator Project
// SPDX-FileCopyrightText: 2021 Skyline Team and Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <cstring>
#include <functional>
#include <cstdlib>
#include <optional>
#include <utility>
#include <vector>

#include "common/alignment.h"
#include "common/assert.h"
#include "common/common_types.h"
#include "common/logging.h"
#include "common/scope_exit.h"
#include "core/core.h"
#include "core/device_memory.h"
#ifdef HAS_HYPERVISOR
#include "core/arm/hypervisor/hv_vm.h"
#endif
#include "core/hle/kernel/k_process.h"
#include "core/memory.h"
#include "core/hle/service/nvdrv/core/container.h"
#include "core/hle/service/nvdrv/core/heap_mapper.h"
#include "core/hle/service/nvdrv/core/nvmap.h"
#include "core/hle/service/nvdrv/devices/ioctl_serialization.h"
#include "core/hle/service/nvdrv/devices/nvhost_as_gpu.h"
#include "core/hle/service/nvdrv/devices/nvhost_gpu.h"
#include "core/hle/service/nvdrv/devices/nx2_stub_device.h"
#include "video_core/nx2.h"
#include "video_core/nx2_tile_order.h"
#include "core/hle/service/nvdrv/nvdrv.h"
#include "video_core/control/channel_state.h"
#include "video_core/draw_prep.h"
#include "video_core/gpu.h"
#include "video_core/gpu_split.h"
#include "video_core/host1x/host1x.h"
#include "video_core/nx2_perf_counters.h"
#include "video_core/memory_manager.h"
#include "video_core/rasterizer_interface.h"

namespace Service::Nvidia::Devices {

nvhost_as_gpu::nvhost_as_gpu(Core::System& system_, Module& module_, NvCore::Container& core)
    : nvdevice{system_}, module{module_}, container{core}, nvmap{core.GetNvMapFile()}, vm{},
      gmmu{} {}

nvhost_as_gpu::~nvhost_as_gpu() {
    Nx2GpuMemoryRegistry::Get().RemoveListener(this);
    // Leave shared ranges to the process's other address spaces; like this address space's own
    // ranges, one nobody else maps stays allocated.
    for (const auto& [key, range] : nx2_device_ranges) {
        if (range.shared) {
            Nx2GpuMemoryRegistry::Get().ReleaseDeviceRange(range.asid, range.shared_cpu,
                                                           range.shared_size);
        }
    }
}

NvResult nvhost_as_gpu::Ioctl1(DeviceFD fd, Ioctl command, std::span<const u8> input,
                               std::span<u8> output) {
    // After the handler (its `mutex` released): the GMMU changes it collected.
    SCOPE_EXIT {
        Nx2QueueLegacyChanges();
    };
    switch (command.group) {
    case 'A':
        switch (command.cmd) {
        case 0x1:
            return WrapFixed(this, &nvhost_as_gpu::BindChannel, input, output);
        case 0x2:
            return WrapFixed(this, &nvhost_as_gpu::AllocateSpace, input, output);
        case 0x3:
            return WrapFixed(this, &nvhost_as_gpu::FreeSpace, input, output);
        case 0x5:
            return WrapFixed(this, &nvhost_as_gpu::UnmapBuffer, input, output);
        case 0x6:
            return WrapFixed(this, &nvhost_as_gpu::MapBufferEx, input, output);
        case 0x8:
            return WrapFixed(this, &nvhost_as_gpu::GetVARegions1, input, output);
        case 0x9: {
            const auto result = WrapFixed(this, &nvhost_as_gpu::AllocAsEx, input, output);
            if (result == NvResult::Success && g_nx2_driver) {
                Nx2GpuMemoryRegistry::Get().AddListener(
                    this,
                    [this](u64 gpu_address, u64 cpu_address, u64 size) {
                        Nx2Map(gpu_address, cpu_address, size);
                    },
                    [this](u64 gpu_address, u64 size) { Nx2Unmap(gpu_address, size); },
                    [this](u64 cpu_address, u64 size) { Nx2Release(cpu_address, size); },
                    [this](u64 gpu_address, u64 size, bool create) {
                        Nx2Sparse(gpu_address, size, create);
                    },
                    [this](u64 gpu_address, u64 cpu_address, u64 size) {
                        Nx2BackSparse(gpu_address, cpu_address, size);
                    },
                    [this](u64 gpu_address, u64 size) { Nx2Reserve(gpu_address, size); },
                    [this](u64 gpu_address, u64 cpu_address, u64 size) {
                        Nx2SparseTile(gpu_address, cpu_address, size);
                    });
            }
            return result;
        }
        case 0xb:
            if (g_nx2_driver) {
                return WrapFixed(this, &nvhost_as_gpu::Nx2GetSyncpointShimInfo, input, output);
            }
            break;
        case 0xc:
            // NVGPU_AS_IOCTL_MAPPING_MODIFY: NVN changes a pool range to a compressed page kind
            // before placing a texture there. ponytail: kinds are not emulated, so accept and ignore.
            if (g_nx2_driver) {
                return NvResult::Success;
            }
            break;
        case 0x14:
            return WrapVariable(this, &nvhost_as_gpu::Remap, input, output);
        default:
            break;
        }
        break;
    default:
        break;
    }

    UNIMPLEMENTED_MSG("Unimplemented ioctl={:08X}", command.raw);
    return NvResult::NotImplemented;
}

NvResult nvhost_as_gpu::Ioctl2(DeviceFD fd, Ioctl command, std::span<const u8> input,
                               std::span<const u8> inline_input, std::span<u8> output) {
    UNIMPLEMENTED_MSG("Unimplemented ioctl={:08X}", command.raw);
    return NvResult::NotImplemented;
}

NvResult nvhost_as_gpu::Ioctl3(DeviceFD fd, Ioctl command, std::span<const u8> input,
                               std::span<u8> output, std::span<u8> inline_output) {
    switch (command.group) {
    case 'A':
        switch (command.cmd) {
        case 0x8:
            return WrapFixedInlOut(this, &nvhost_as_gpu::GetVARegions3, input, output,
                                   inline_output);
        default:
            break;
        }
        break;
    default:
        break;
    }
    UNIMPLEMENTED_MSG("Unimplemented ioctl={:08X}", command.raw);
    return NvResult::NotImplemented;
}

namespace {
// A device (SMMU) range keeps the host pages that backed its CPU range when it was mapped, and
// the ranges are reused by CPU address. When the game unmaps memory the GPU could reach and maps
// new pages at the same address, a reused device range still shows the old pages, which the
// kernel may already have given to other data (upstream 9d90f25bfe: Ocarina of Time meshes whose
// index and vertex bytes were an actor pack, white areas after area changes). Points the range at
// the pages the CPU range has now.
[[gnu::noinline]] bool Nx2RefreshBacking(Tegra::MaxwellDeviceMemoryManager& smmu,
                       Core::Memory::Memory& memory,
                       Core::Asid asid, DAddr device_address, u64 cpu_address, u64 size) {
    constexpr u64 PageSize = Core::Memory::YUZU_PAGESIZE;
    constexpr uintptr_t PageMask = static_cast<uintptr_t>(Core::Memory::YUZU_PAGEMASK);
    if ((cpu_address & Core::Memory::YUZU_PAGEMASK) != 0 ||
        (device_address & Core::Memory::YUZU_PAGEMASK) != 0) {
        return true;
    }
    u64 stale_pages = 0;
    u64 first_stale = 0;
    for (u64 offset = 0; offset < size; offset += PageSize) {
        const auto device_page =
            reinterpret_cast<uintptr_t>(smmu.GetPointer<u8>(device_address + offset));
        const auto cpu_page = reinterpret_cast<uintptr_t>(
            memory.GetPointerSilent(Common::ProcessAddress{cpu_address + offset}));
        if ((device_page & ~PageMask) != (cpu_page & ~PageMask)) {
            if (stale_pages++ == 0) {
                first_stale = offset;
            }
        }
    }
    Tegra::UpCensus::Add(Tegra::UpCensus::C::BackingCheckPages, (size + PageSize - 1) / PageSize);
    if (stale_pages == 0) {
        return true;
    }
    Tegra::UpCensus::Add(Tegra::UpCensus::C::BackingRefreshes);
    static std::atomic<u32> reports{};
    if (reports.fetch_add(1, std::memory_order_relaxed) < 256) {
        LOG_WARNING(Service_NVDRV,
                    "Switch 2 device range {:#x} of CPU {:#x}+{:#x}: {} of {} pages point at old "
                    "memory (first at +{:#x}), mapped again",
                    device_address, cpu_address, size, stale_pages,
                    (size + PageSize - 1) / PageSize, first_stale);
    }
    // Unmapping drops the old pages from the reverse map and invalidates the caches over the range.
    // On the split's back, once it ran the packets queued so far: they may read the range through
    // another GPU address, and the caches are the back's. The session may have closed meanwhile
    // (its ASID gone or given to another process): then nothing maps the range any more.
    bool accepted = false;
    const auto remap = [&smmu, &memory, &accepted, asid, device_address, cpu_address, size] {
        if (!smmu.IsProcess(asid, &memory)) return;
        smmu.PreserveDevice(device_address, size, false);
        if (!smmu.IsProcess(asid, &memory)) return;
        smmu.Unmap(device_address, size);
        smmu.Map(device_address, cpu_address, size, asid, true);
        accepted = true;
    };
    if (auto& split = VideoCommon::GpuSplit::Get(); !VideoCommon::GpuSplit::IsBackThread() && split.Active()) {
        split.Drain();
        split.Defer(remap);
        split.Drain();
    } else {
        remap();
    }
    return accepted;
}
} // Anonymous namespace

void nvhost_as_gpu::Nx2GmmuChange(u64 gpu_address, u64 size, std::function<void()>&& func) {
    // Inline still records on the GPU thread, never the caller's ioctl lock.
    std::scoped_lock lock(nx2_legacy_mutex);
    nx2_legacy_changes.push_back({gmmu, gpu_address, size, std::move(func)});
}

DAddr nvhost_as_gpu::Nx2PinHandle(u32 handle) {
    std::vector<std::pair<DAddr, size_t>> made;
    const DAddr address = nvmap.PinHandle(handle, false, made);
    std::scoped_lock lock(nx2_legacy_mutex);
    nx2_untold.insert(nx2_untold.end(), made.begin(), made.end());
    return address;
}

void nvhost_as_gpu::Nx2QueueLegacyChanges() {
    // Only ioctl threads take these: RunPageTableChange may wait for the GPU thread here.
    std::scoped_lock queue_lock(nx2_legacy_queue_mutex);
    std::vector<Nx2LegacyChange> changes;
    std::vector<std::pair<DAddr, size_t>> untold;
    {
        std::scoped_lock lock(nx2_legacy_mutex);
        changes.swap(nx2_legacy_changes);
        untold.swap(nx2_untold);
    }
    // Not under `mutex`: a landing takes it with a cache lock held (Nx2BackSparse), this takes the cache locks.
    for (const auto& [begin, size] : untold) {
        system.Host1x().MemoryManager().TellMapped(begin, size);
    }
    for (auto& change : changes) {
        system.GPU().RunPageTableChange(*change.target, change.gpu_address, change.size,
                                        std::move(change.func));
    }
}

void nvhost_as_gpu::OnOpen(NvCore::SessionId session_id, DeviceFD fd) {
    nx2_session = session_id;
    // This session's mapper, not whatever reuses the session id later (Nx2Release).
    nx2_mapper = container.GetSessionMapper(session_id);
}

// The Switch 2 address-space changes queue their GPU page table and SMMU updates with RunInOrder
// (the page tables' with RunPageTableChange), which waits for room in the GPU thread's queue. So
// they queue them after `mutex` is released: the GPU thread takes `mutex` to back a sparse block
// (Nx2BackSparse), and a full queue with `mutex` held stopped both (Mario Kart World at its first
// load screen). RemoveListener keeps the address space alive during these calls. At enqueue
// RunCommand takes ownership of the exact table the callback borrows, independent of the fd.
void nvhost_as_gpu::Nx2Map(u64 gpu_address, u64 cpu_address, u64 size) {
    Tegra::MemoryManager* target = nullptr;
    DAddr device_address{};
    bool fresh = false; ///< Mapped to the current pages just now
    std::vector<std::pair<DAddr, size_t>> made_ranges; ///< Device ranges mapped just now, not told yet
    Core::Asid asid{};
    // The process, kept alive for the check of a reused range on the GPU thread.
    std::shared_ptr<Kernel::KScopedAutoObject<Kernel::KProcess>> process;
    {
        std::scoped_lock lock(mutex);
        auto* session = container.GetSession(nx2_session);
        if (!gmmu || session == nullptr) {
            LOG_ERROR(Service_NVDRV, "Switch 2 GPU mapping {:#x}+{:#x}: no address space or session",
                      gpu_address, size);
            return;
        }
        // The same CPU range is often mapped twice (at its own address and in a sparse region), so
        // reuse its SMMU mapping.
        Nx2DeviceRange made{};
        const auto backing = std::find_if(nx2_device_ranges.begin(), nx2_device_ranges.end(),
                                          [&](const auto& entry) {
            const auto [start, length] = entry.first;
            return cpu_address >= start && cpu_address - start <= length &&
                   size <= length - (cpu_address - start);
        });
        if (backing != nx2_device_ranges.end()) {
            const auto it = backing;
            device_address = it->second.address + (cpu_address - it->first.first);
            made.heap = it->second.heap;
        } else if (const auto mapper = nx2_mapper.lock();
                   mapper && mapper->IsInBounds(cpu_address, size)) {
            // The mapper Nx2Release unmaps through (taken at OnOpen), not the session id's.
            device_address = mapper->Map(cpu_address, size, made_ranges);
            made.heap = true;
        } else {
            const auto allocate = [&]() -> u64 {
                auto& smmu = system.Host1x().MemoryManager();
                const DAddr address = smmu.Allocate(Common::AlignUp(size, 0x20000));
                if (address != 0) {
                    smmu.Map(address, cpu_address, size, session->asid, true);
                    fresh = true;
                    made_ranges.emplace_back(address, size);
                }
                return address;
            };
            // Outside the heap every address space of the process uses one device range for the
            // memory (Nx2GpuMemoryRegistry::AcquireDeviceRange). EDEN_NX2_PRIVATE_DEVICE_RANGES=1:
            // a range per address space, as before.
            static const bool private_ranges = [] {
                const char* const value = std::getenv("EDEN_NX2_PRIVATE_DEVICE_RANGES");
                return value != nullptr && !Common::Nx2EnvOff(value);
            }();
            if (private_ranges) {
                device_address = allocate();
            } else {
                const auto shared = Nx2GpuMemoryRegistry::Get().AcquireDeviceRange(
                    session->asid.id, cpu_address, size, allocate);
                device_address = shared.device_address;
                made.shared = device_address != 0;
                made.asid = session->asid.id;
                made.shared_cpu = shared.range_cpu;
                made.shared_size = shared.range_size;
            }
            if (device_address == 0) {
                LOG_CRITICAL(Service_NVDRV, "Switch 2 GPU memory {:#x}+{:#x}: out of SMMU space",
                             cpu_address, size);
                return;
            }
        }
        if (backing == nx2_device_ranges.end()) {
            made.address = device_address;
            nx2_device_ranges[{cpu_address, size}] = made;
        }
        asid = session->asid;
        if (!fresh) {
            // Taken while the session is known to be there (under `mutex`).
            process = std::make_shared<Kernel::KScopedAutoObject<Kernel::KProcess>>(
                system.Kernel(), session->process);
        }
        Nx2GpuMemoryRegistry::Get().RecordDeviceRange(cpu_address, size, device_address);
        static const bool trace_native_image = std::getenv("EDEN_NX2_IMAGE_TRACE") != nullptr;
        static u32 traced_maps{};
        if (trace_native_image && traced_maps++ < 4096) {
            auto& smmu = system.Host1x().MemoryManager();
            const auto* device_pointer = smmu.GetPointer<u8>(device_address);
            const auto* cpu_pointer = system.ApplicationMemory().GetPointerSilent(cpu_address);
            LOG_INFO(Service_NVDRV, "Native address-space map: owner={} session={} gpu={:#x} "
                     "cpu={:#x} device={:#x} size={:#x} heap={} reused={} device_physical={:#x} "
                     "cpu_physical={:#x} same_backing={}", fmt::ptr(this), nx2_session.id,
                     gpu_address, cpu_address, device_address, size, made.heap,
                     backing != nx2_device_ranges.end(),
                     device_pointer ? system.DeviceMemory().GetRawPhysicalAddr(device_pointer) : 0,
                     cpu_pointer ? system.DeviceMemory().GetRawPhysicalAddr(cpu_pointer) : 0,
                     device_pointer != nullptr && device_pointer == cpu_pointer);
        }
        nx2_gpu_views.Map(gpu_address, cpu_address, size);
        target = gmmu.get();
    }
    // Before the GPU mapping, so before anything new is drawn there. A second map of the memory can't overtake this:
    // the registry keeps the calls in order.
    for (const auto& [begin, bytes] : made_ranges) {
        system.Host1x().MemoryManager().TellMapped(begin, bytes);
    }
    // A reused range is checked on the GPU thread, in order before the GMMU map, against the
    // pages the CPU range has now (Nx2RefreshBacking).
    system.GPU().RunPageTableChange(
        *target, gpu_address, size,
        [target, &smmu = system.Host1x().MemoryManager(), process = std::move(process), asid,
         gpu_address, cpu_address, device_address, size] {
            if (process) {
                if (!Nx2RefreshBacking(smmu, process->GetPointerUnsafe()->GetMemory(), asid,
                                       device_address, cpu_address, size)) return;
            }
            target->Map(gpu_address, device_address, size, Tegra::PTEKind::PITCH, false);
        });
    LOG_DEBUG(Service_NVDRV, "Switch 2 GPU mapping {:#x}+{:#x} -> CPU {:#x}", gpu_address, size,
              cpu_address);
}

void nvhost_as_gpu::Nx2Unmap(u64 gpu_address, u64 size) {
    Tegra::MemoryManager* target = nullptr;
    {
        std::scoped_lock lock(mutex);
        if (!gmmu) {
            return;
        }
        nx2_gpu_views.Unmap(gpu_address, size);
        target = gmmu.get();
    }
    // The GPU thread may still be running command lists that use the range.
    system.GPU().RunPageTableChange(*target, gpu_address, size, [target, gpu_address, size] {
        target->Unmap(gpu_address, size);
    });
    LOG_DEBUG(Service_NVDRV, "Switch 2 GPU unmapping {:#x}+{:#x}", gpu_address, size);
}

void nvhost_as_gpu::Nx2Release(u64 cpu_address, u64 size) {
    auto& smmu = system.Host1x().MemoryManager();
    std::vector<std::function<void()>> releases;
    // An owner, not a raw pointer: the session can close (and drop its mapper and region) before
    // the queued unmaps run. Gone already: the region is freed, nothing to unmap.
    const std::shared_ptr<NvCore::HeapMapper> session_mapper = nx2_mapper.lock();
    {
        std::scoped_lock lock(mutex);
        std::erase_if(nx2_device_ranges, [&](const auto& entry) {
            const auto [start, length] = entry.first;
            if (start >= cpu_address + size || cpu_address >= start + length ||
                nx2_gpu_views.UsesBacking(start, length)) {
                return false;
            }
            const auto range = entry.second;
            if (range.shared &&
                !Nx2GpuMemoryRegistry::Get().ReleaseDeviceRange(range.asid, range.shared_cpu,
                                                                 range.shared_size)) {
                return true; // another address space of the process still maps it
            }
            auto mapper = range.heap ? session_mapper : nullptr;
            // A shared range is freed whole, from where it was allocated.
            const DAddr free_address =
                range.shared ? range.address - (start - range.shared_cpu) : range.address;
            const u64 free_size = range.shared ? range.shared_size : length;
            releases.push_back([&smmu, mapper = std::move(mapper), range,
                                start, length, free_address, free_size] {
                smmu.PreserveDevice(free_address, free_size, true);
                const u64 cpu = range.shared ? range.shared_cpu : start;
                smmu.preserves.Retire({free_address, free_size}, {cpu, free_size},
                    [&smmu, mapper, range, start, length, free_address, free_size] {
                        if (range.heap) {
                            if (mapper) mapper->Unmap(start, length);
                        } else {
                            smmu.Unmap(free_address, free_size);
                            smmu.Free(free_address, Common::AlignUp(free_size, 0x20000));
                        }
                    });
            });
            return true;
        });
    }
    for (auto& release : releases) {
        system.GPU().RunInOrder(std::move(release));
    }
    LOG_DEBUG(Service_NVDRV, "Switch 2 released backing {:#x}+{:#x}", cpu_address, size);
}

void nvhost_as_gpu::Nx2Sparse(u64 gpu_address, u64 size, bool create) {
    auto& smmu = system.Host1x().MemoryManager();
    Tegra::MemoryManager* target = nullptr;
    if (!create) {
        u64 region_size{};
        DAddr device_address{};
        {
            std::scoped_lock lock(mutex);
            const auto it = nx2_sparse_ranges.find(gpu_address);
            if (!gmmu || it == nx2_sparse_ranges.end()) {
                return;
            }
            region_size = it->second.first;
            device_address = it->second.second;
            nx2_sparse_ranges.erase(it);
            target = gmmu.get();
        }
        // After the command lists that may still use it. The SMMU range goes after the caches
        // heard of the unmap (draw prep defers those notices to the back; they need the device
        // range's CPU backing), as Nx2Release does.
        system.GPU().RunPageTableChange(*target, gpu_address, region_size,
                                        [target, gpu_address, region_size] {
            target->Unmap(gpu_address, region_size);
        });
        system.GPU().RunInOrder([&smmu, device_address, gpu_address, region_size] {
            smmu.PreserveDevice(device_address, region_size, true);
            smmu.preserves.Retire({device_address, region_size}, {}, [&smmu, device_address, region_size] {
                smmu.Unmap(device_address, region_size);
                smmu.Free(device_address, Common::AlignUp(region_size, 0x20000));
            }, {gpu_address, region_size});
        });
        return;
    }
    DAddr device_address{};
    {
        std::scoped_lock lock(mutex);
        if (!gmmu) {
            return;
        }
        device_address = smmu.Allocate(Common::AlignUp(size, 0x20000));
        if (device_address == 0) {
            LOG_CRITICAL(Service_NVDRV, "Switch 2 sparse region {:#x}+{:#x}: out of SMMU space",
                         gpu_address, size);
            return;
        }
        nx2_sparse_ranges[gpu_address] = {size, device_address};
        target = gmmu.get();
    }
    system.GPU().RunPageTableChange(*target, gpu_address, size,
                                    [target, gpu_address, device_address, size] {
        target->Map(gpu_address, device_address, size, Tegra::PTEKind::PITCH, false);
    });
    LOG_DEBUG(Service_NVDRV, "Switch 2 sparse region {:#x}+{:#x} -> device {:#x}", gpu_address,
              size, device_address);
}

void nvhost_as_gpu::Nx2BackSparse(u64 gpu_address, u64 cpu_address, u64 size) {
    std::scoped_lock lock(mutex);
    auto it = nx2_sparse_ranges.upper_bound(gpu_address);
    auto* session = container.GetSession(nx2_session);
    if (it == nx2_sparse_ranges.begin() || session == nullptr) {
        return;
    }
    --it;
    const auto& [start, range] = *it;
    const auto& [region_size, device_address] = range;
    if (gpu_address + size > start + region_size) {
        return;
    }
    system.Host1x().MemoryManager().Map(device_address + (gpu_address - start), cpu_address, size,
                                        session->asid, true);
}

void nvhost_as_gpu::Nx2SparseTile(u64 gpu_address, u64 cpu_address, u64 size) {
    DAddr device{};
    Core::Asid asid{};
    {
        std::scoped_lock lock(mutex);
        auto it = nx2_sparse_ranges.upper_bound(gpu_address);
        auto* session = container.GetSession(nx2_session);
        if (it == nx2_sparse_ranges.begin() || session == nullptr) {
            return;
        }
        --it;
        const auto& [start, range] = *it;
        const auto& [region_size, device_address] = range;
        if (size > region_size || gpu_address - start > region_size - size) {
            return;
        }
        device = device_address + (gpu_address - start);
        asid = session->asid;
    }
    // In GPU-thread order: command lists submitted before the request still see the old tile.
    // Unmapping first keeps the SMMU's reverse map right and invalidates the caches over the
    // tile, whose contents are now what the game's memory holds there.
    auto& smmu = system.Host1x().MemoryManager();
    system.GPU().RunInOrder([&smmu, &gpu = system.GPU(), gpu_address, device, cpu_address, size, asid] {
        // StartTiles also uses this packet to detach each previously backed
        // block. Service bookkeeping has changed, but the GPU mapping has not.
        gpu.PreserveTiles(gpu_address, size, true);
        smmu.PreserveDevice(device, size, false);
        smmu.Unmap(device, size);
        if (cpu_address != 0) {
            smmu.Map(device, cpu_address, size, asid, true);
        }
    });
}

void nvhost_as_gpu::Nx2Reserve(u64 gpu_address, u64 size) {
    Tegra::MemoryManager* target = nullptr;
    std::optional<DAddr> device_address;
    {
        std::scoped_lock lock(mutex);
        if (!gmmu) {
            return;
        }
        nx2_gpu_views.Unmap(gpu_address, size);
        if (auto it = nx2_sparse_ranges.upper_bound(gpu_address); it != nx2_sparse_ranges.begin()) {
            --it;
            const auto& [start, range] = *it;
            const auto& [region_size, region_device] = range;
            if (gpu_address - start < region_size && size <= region_size - (gpu_address - start)) {
                device_address = region_device + (gpu_address - start);
            }
        }
        target = gmmu.get();
    }
    if (!device_address) {
        LOG_ERROR(Service_NVDRV, "Switch 2 sparse reservation {:#x}+{:#x} outside its region",
                  gpu_address, size);
    }
    system.GPU().RunPageTableChange(*target, gpu_address, size,
                                    [target, gpu_address, device_address, size] {
        if (device_address) {
            target->Map(gpu_address, *device_address, size, Tegra::PTEKind::PITCH, false);
        } else {
            target->Unmap(gpu_address, size);
        }
    });
}

void nvhost_as_gpu::OnClose(DeviceFD fd) {}

// Switch 2 NvRm (with characteristics flag 26) asks for the read-only syncpoint shim: a GPU page
// whose u32 at id * stride reads as that syncpoint's value; NVN waits on syncpoints through it and
// asserts without one. Same scheme as changes.patch, placed on the last page of the VA range.
NvResult nvhost_as_gpu::Nx2GetSyncpointShimInfo(IoctlNx2SyncpointShimInfo& params) {
    std::scoped_lock lock(mutex);
    if (!vm.initialised || !gmmu) {
        return NvResult::NotSupported;
    }
    const u64 address = vm.va_range_end - VM::YUZU_PAGESIZE;
    if (!nx2_syncpoint_shim) {
        nx2_syncpoint_shim = true;
        gmmu->SetNativeSyncpointShim(address);
    }
    params.address = address;
    params.stride = sizeof(u32);
    params.count = Tegra::MemoryManager::NumShimSyncpoints;
    LOG_INFO(Service_NVDRV, "Switch 2 syncpoint shim at {:#x} ({} syncpoints)", address,
             params.count);
    return NvResult::Success;
}

NvResult nvhost_as_gpu::AllocAsEx(IoctlAllocAsEx& params) {
    LOG_DEBUG(Service_NVDRV, "called, flags={:#x} big_page_size={:#x} va_range_start={:#x} va_range_end={:#x} va_range_split={:#x}", params.flags, params.big_page_size, params.va_range_start, params.va_range_end, params.va_range_split);

    std::scoped_lock lock(mutex);

    if (vm.initialised) {
        ASSERT_MSG(false, "Cannot initialise an address space twice!");
        return NvResult::InvalidState;
    }

    if (params.big_page_size) {
        if (!std::has_single_bit(params.big_page_size)) {
            LOG_ERROR(Service_NVDRV, "Non power-of-2 big page size: {:#x}!", params.big_page_size);
            return NvResult::BadValue;
        }

        if ((params.big_page_size & VM::SUPPORTED_BIG_PAGE_SIZES) == 0) {
            LOG_ERROR(Service_NVDRV, "Unsupported big page size: {:#x}!", params.big_page_size);
            return NvResult::BadValue;
        }

        vm.big_page_size = params.big_page_size;
        vm.big_page_size_bits = static_cast<u32>(std::countr_zero(params.big_page_size));

        vm.va_range_start = params.big_page_size << VM::VA_START_SHIFT;
    }

    // If this is unspecified then default values should be used
    if (params.va_range_start) {
        vm.va_range_start = params.va_range_start;
        vm.va_range_split = params.va_range_split;
        vm.va_range_end = params.va_range_end;
        if (vm.va_range_split == 0) {
            // Switch 2 NvRm (flags 5, no big page size) asks for small pages over the whole range
            // and then reserves 4 KiB VA up to Nx2GpuVaEnd (768 GiB). Keep a small big-page
            // region past the end so both allocators stay valid.
            vm.va_range_split = vm.va_range_end;
            vm.va_range_end += 4ULL << 30;
            vm.absolute_big_page_limit = true;
            LOG_WARNING(Service_NVDRV, "No VA split given; small pages up to {:#x}", vm.va_range_split);
        }
    }

    // NVN allocates from the range nx2:gpu reports, past NvRm's va_range_end: the page tables
    // cover it, or a map such as 0x2109ec0000 (Nintendo GameCube - Nintendo Classics) indexed
    // off the end of entries[].
    const u64 covered_end =
        g_nx2_driver ? (std::max)(vm.va_range_end, Tegra::Nx2GpuVaEnd) : vm.va_range_end;
    const u64 max_big_page_bits = Common::Log2Ceil(covered_end);

    const auto start_pages{static_cast<u32>(vm.va_range_start >> VM::PAGE_SIZE_BITS)};
    const auto end_pages{static_cast<u32>(vm.va_range_split >> VM::PAGE_SIZE_BITS)};
    vm.small_page_allocator.emplace(start_pages, end_pages);

    const auto start_big_pages{static_cast<u32>(vm.va_range_split >> vm.big_page_size_bits)};
    // The Switch 1 layout passes the big-page region length as the limit (so the limit stays above
    // the start there); a split past the region length needs the absolute end instead.
    const auto end_big_pages{static_cast<u32>(
        (vm.absolute_big_page_limit ? vm.va_range_end : vm.va_range_end - vm.va_range_split) >>
        vm.big_page_size_bits)};
    vm.big_page_allocator.emplace(start_big_pages, end_big_pages);

    gmmu = std::make_shared<Tegra::MemoryManager>(system, max_big_page_bits, vm.va_range_split, vm.big_page_size_bits, VM::PAGE_SIZE_BITS);
#ifdef HAS_HYPERVISOR
    // Direct guest memory only over the memory of the application the hypervisor runs: its page
    // leases are what keep the guest CPU off direct bindings (an LLE applet on Dynarmic has none).
    if (const auto* session = container.GetSession(nx2_session);
        session != nullptr && session->process != nullptr && session->process->IsApplication()) {
        const auto& hv = Core::Hv::Vm::Get();
        if (hv.IsReady() && hv.IsAttached(session->process->GetPageTable().GetImpl())) {
            gmmu->AllowDirect();
        }
    }
#endif
    system.GPU().InitAddressSpace(*gmmu);
    vm.initialised = true;

    return NvResult::Success;
}

NvResult nvhost_as_gpu::AllocateSpace(IoctlAllocSpace& params) {
    LOG_DEBUG(Service_NVDRV, "called, pages={:X}, page_size={:X}, flags={:X}", params.pages,
              params.page_size, params.flags);

    std::scoped_lock lock(mutex);

    if (!vm.initialised) {
        return NvResult::BadValue;
    }

    if (params.page_size != VM::YUZU_PAGESIZE && params.page_size != vm.big_page_size) {
        return NvResult::BadValue;
    }

    if (params.page_size != vm.big_page_size &&
        ((params.flags & MappingFlags::Sparse) != MappingFlags::None)) {
        UNIMPLEMENTED_MSG("Sparse small pages are not implemented!");
        return NvResult::NotImplemented;
    }

    const u32 page_size_bits{params.page_size == VM::YUZU_PAGESIZE ? VM::PAGE_SIZE_BITS
                                                                   : vm.big_page_size_bits};

    auto& allocator{params.page_size == VM::YUZU_PAGESIZE ? *vm.small_page_allocator
                                                          : *vm.big_page_allocator};

    if ((params.flags & MappingFlags::Fixed) != MappingFlags::None) {
        allocator.AllocateFixed(static_cast<u32>(params.offset >> page_size_bits), params.pages);
    } else {
        params.offset = static_cast<u64>(allocator.Allocate(params.pages)) << page_size_bits;
        if (!params.offset) {
            ASSERT_MSG(false, "Failed to allocate free space in the GPU AS!");
            return NvResult::InsufficientMemory;
        }
    }

    u64 size{static_cast<u64>(params.pages) * params.page_size};

    if ((params.flags & MappingFlags::Sparse) != MappingFlags::None) {
        Nx2GmmuChange(params.offset, size, [target = gmmu.get(), offset = params.offset, size] {
            target->MapSparse(offset, size);
        });
    }

    allocation_map[params.offset] = {
        .mappings{},
        .size = size,
        .page_size = params.page_size,
        .sparse = (params.flags & MappingFlags::Sparse) != MappingFlags::None,
        .big_pages = params.page_size != VM::YUZU_PAGESIZE,
    };

    return NvResult::Success;
}

bool nvhost_as_gpu::FreeMappingLocked(u64 offset) noexcept {
    if (auto const it = mapping_map.find(offset); it != mapping_map.end()) {
        auto const mapping = it->second;
        if (!mapping.fixed) {
            auto& allocator{mapping.big_page ? *vm.big_page_allocator : *vm.small_page_allocator};
            u32 page_size_bits{mapping.big_page ? vm.big_page_size_bits : VM::PAGE_SIZE_BITS};
            u32 page_size{mapping.big_page ? vm.big_page_size : VM::YUZU_PAGESIZE};
            u64 aligned_size{Common::AlignUp(mapping.size, page_size)};
            allocator.Free(u32(mapping.offset >> page_size_bits), u32(aligned_size >> page_size_bits));
        }
        // Sparse mappings shouldn't be fully unmapped, just returned to their sparse state
        // Only FreeSpace can unmap them fully
        Nx2GmmuChange(offset, mapping.size, [target = gmmu.get(), offset, mapping] {
            if (mapping.sparse_alloc) {
                target->MapSparse(offset, mapping.size, mapping.big_page);
            } else {
                target->Unmap(offset, mapping.size);
            }
        });
        nvmap.UnpinHandle(mapping.handle);
        mapping_map.erase(offset);
        return true;
    }
    return false;
}

NvResult nvhost_as_gpu::FreeSpace(IoctlFreeSpace& params) {
    LOG_DEBUG(Service_NVDRV, "called, offset={:X}, pages={:X}, page_size={:X}", params.offset, params.pages, params.page_size);
    std::scoped_lock lock(mutex);
    if (!vm.initialised) {
        return NvResult::BadValue;
    }
    if (auto const it = allocation_map.find(params.offset); it != allocation_map.end()) {
        auto const allocation = it->second;
        if (allocation.page_size != params.page_size || allocation.size != (u64(params.pages) * params.page_size))
            return NvResult::BadValue;

        // A mapping UnmapBuffer freed already leaves its offset here: not an error.
        for (const auto mapping_offset : allocation.mappings) {
            void(FreeMappingLocked(mapping_offset));
        }

        // Unset sparse flag if required
        if (allocation.sparse) {
            Nx2GmmuChange(params.offset, allocation.size,
                          [target = gmmu.get(), offset = params.offset, size = allocation.size] {
                target->Unmap(offset, size);
            });
        }

        auto& allocator{params.page_size == VM::YUZU_PAGESIZE ? *vm.small_page_allocator : *vm.big_page_allocator};
        u32 page_size_bits{params.page_size == VM::YUZU_PAGESIZE ? VM::PAGE_SIZE_BITS : vm.big_page_size_bits};

        allocator.Free(u32(params.offset >> page_size_bits), u32(allocation.size >> page_size_bits));
        allocation_map.erase(params.offset);
        return NvResult::Success;
    }
    return NvResult::BadValue;
}

NvResult nvhost_as_gpu::Remap(std::span<IoctlRemapEntry> entries) {
    LOG_DEBUG(Service_NVDRV, "called, num_entries={:#x}", entries.size());

    if (!vm.initialised) {
        return NvResult::BadValue;
    }

    for (const auto& entry : entries) {
        GPUVAddr virtual_address{static_cast<u64>(entry.as_offset_big_pages)
                                 << vm.big_page_size_bits};
        u64 size{static_cast<u64>(entry.big_pages) << vm.big_page_size_bits};
        if (Tegra::g_nx2_ampere && entry.flags != 0) [[unlikely]] {
            static std::atomic<u32> lines{};
            if (lines.fetch_add(1, std::memory_order_relaxed) < 4) { // (a mode of tiled pictures could come here: Tegra::TileOrder)
                LOG_ERROR(Service_NVDRV, "coh_order: a remap entry at {:#x} has flags {:#x}, which nobody reads", virtual_address, entry.flags);
            }
        }

        auto alloc{allocation_map.upper_bound(virtual_address)};

        if (alloc-- == allocation_map.begin() ||
            (virtual_address - alloc->first) + size > alloc->second.size) {
            LOG_WARNING(Service_NVDRV, "Cannot remap into an unallocated region!");
            return NvResult::BadValue;
        }

        if (!alloc->second.sparse) {
            LOG_WARNING(Service_NVDRV, "Cannot remap a non-sparse mapping!");
            return NvResult::BadValue;
        }

        const bool use_big_pages = alloc->second.big_pages;
        if (!entry.handle) {
            Nx2GmmuChange(virtual_address, size,
                          [target = gmmu.get(), virtual_address, size, use_big_pages] {
                target->MapSparse(virtual_address, size, use_big_pages);
            });
        } else {
            auto handle{nvmap.GetHandle(entry.handle)};
            if (!handle) {
                return NvResult::BadValue;
            }

            DAddr base = Nx2PinHandle(entry.handle);
            DAddr device_address{static_cast<DAddr>(
                base + (static_cast<u64>(entry.handle_offset_big_pages) << vm.big_page_size_bits))};

            // Memory over a Switch 2 sparse region is not zero (see Tegra::Nx2SparseUnwritten).
            Tegra::Nx2SparseMarkWritten(virtual_address, size);
            Nx2GmmuChange(virtual_address, size,
                          [target = gmmu.get(), virtual_address, device_address, size,
                           kind = static_cast<Tegra::PTEKind>(entry.kind), use_big_pages] {
                target->Map(virtual_address, device_address, size, kind, use_big_pages);
            });
        }
    }

    return NvResult::Success;
}

NvResult nvhost_as_gpu::MapBufferEx(IoctlMapBufferEx& params) {
    LOG_DEBUG(Service_NVDRV,
              "called, flags={:X}, nvmap_handle={:X}, buffer_offset={}, mapping_size={}"
              ", offset={:#x}",
              params.flags, params.handle, params.buffer_offset, params.mapping_size,
              params.offset);

    std::scoped_lock lock(mutex);

    if (!vm.initialised) {
        return NvResult::BadValue;
    }

    // Remaps a subregion of an existing mapping to a different PA
    if ((params.flags & MappingFlags::Remap) != MappingFlags::None) {
        if (Tegra::g_nx2_ampere && (params.flags & MappingFlags::Raw) != MappingFlags::None) [[unlikely]] {
            static std::atomic<u32> lines{};
            if (lines.fetch_add(1, std::memory_order_relaxed) < 4) {
                LOG_ERROR(Service_NVDRV, "coh_order remap WRONG: {:#x} asks for the tiled view (flags {:#x}), which declares nothing here", params.offset, static_cast<u32>(params.flags));
            }
        }
        if (auto const it = mapping_map.find(params.offset); it != mapping_map.end()) {
            auto const mapping = it->second;
            if (mapping.size < params.mapping_size) {
                LOG_WARNING(Service_NVDRV, "Cannot remap a partially mapped GPU address space region: {:#x}", params.offset);
                return NvResult::BadValue;
            }
            u64 gpu_address = u64(params.offset + params.buffer_offset);
            VAddr device_address{mapping.ptr + params.buffer_offset};
            Tegra::Nx2SparseMarkWritten(gpu_address, params.mapping_size);
            Nx2GmmuChange(gpu_address, params.mapping_size,
                          [target = gmmu.get(), gpu_address, device_address,
                           size = u64{params.mapping_size}, kind = Tegra::PTEKind(params.kind),
                           big_page = mapping.big_page] {
                target->Map(gpu_address, device_address, size, kind, big_page);
            });
            return NvResult::Success;
        } else {
            LOG_WARNING(Service_NVDRV, "Cannot remap an unmapped GPU address space region: {:#x}", params.offset);
            return NvResult::BadValue;
        }
    }

    auto handle{nvmap.GetHandle(params.handle)};
    if (!handle) {
        return NvResult::BadValue;
    }

    DAddr device_address = DAddr(Nx2PinHandle(params.handle) + params.buffer_offset);
    u64 size{params.mapping_size ? params.mapping_size : handle->orig_size};

    bool big_page{[&]() {
        if (Common::IsAligned(handle->align, vm.big_page_size)) {
            return true;
        } else if (Common::IsAligned(handle->align, VM::YUZU_PAGESIZE)) {
            return false;
        } else {
            ASSERT(false);
            return false;
        }
    }()};

    const auto declare = [&](u64 gpu_address) { // (a Switch 2 program's)
        if (Tegra::g_nx2_ampere) {
            Tegra::TileOrder::Declare(Tegra::TileOrder::By::AddressSpace, (params.flags & MappingFlags::Raw) != MappingFlags::None ? 1 : 0, gpu_address, size);
        }
    };
    if ((params.flags & MappingFlags::Fixed) != MappingFlags::None) {
        auto alloc{allocation_map.upper_bound(params.offset)};

        if (alloc-- == allocation_map.begin() ||
            (params.offset - alloc->first) + size > alloc->second.size) {
            ASSERT_MSG(false, "Cannot perform a fixed mapping into an unallocated region!");
            return NvResult::BadValue;
        }

        const bool use_big_pages = alloc->second.big_pages && big_page;
        declare(params.offset);
        Tegra::Nx2SparseMarkWritten(params.offset, size);
        Nx2GmmuChange(params.offset, size,
                      [target = gmmu.get(), offset = static_cast<u64>(params.offset), device_address, size,
                       kind = static_cast<Tegra::PTEKind>(params.kind), use_big_pages] {
            target->Map(offset, device_address, size, kind, use_big_pages);
        });

        alloc->second.mappings.push_back(params.offset);
        mapping_map.insert_or_assign(params.offset, Mapping(params.handle, device_address, params.offset, size, true, use_big_pages, alloc->second.sparse));
    } else {
        auto& allocator{big_page ? *vm.big_page_allocator : *vm.small_page_allocator};
        u32 page_size{big_page ? vm.big_page_size : VM::YUZU_PAGESIZE};
        u32 page_size_bits{big_page ? vm.big_page_size_bits : VM::PAGE_SIZE_BITS};

        const u64 aligned_size{Common::AlignUp(size, page_size)};
        params.offset = u64(allocator.Allocate(u32(aligned_size >> page_size_bits))) << page_size_bits;
        if (!params.offset) {
            u64 buffers{};
            u64 buffer_bytes{};
            for (const auto& [offset, mapping] : mapping_map) {
                if (!mapping.fixed && mapping.big_page == big_page) {
                    ++buffers;
                    buffer_bytes += mapping.size;
                }
            }
            LOG_ERROR(Service_NVDRV,
                      "No free {} page range of {:#x} bytes; {} buffers hold {} MiB of it",
                      big_page ? "big" : "small", aligned_size, buffers, buffer_bytes >> 20);
            ASSERT_MSG(false, "Failed to allocate free space in the GPU AS!");
            return NvResult::InsufficientMemory;
        }
        declare(params.offset);
        Tegra::Nx2SparseMarkWritten(params.offset, aligned_size);
        Nx2GmmuChange(params.offset, aligned_size,
                      [target = gmmu.get(), offset = static_cast<u64>(params.offset), device_address,
                       aligned = aligned_size, kind = Tegra::PTEKind(params.kind), big_page] {
            target->Map(offset, device_address, aligned, kind, big_page);
        });
        // The aligned size: what was mapped and allocated is what a free unmaps and gives back.
        mapping_map.insert_or_assign(params.offset, Mapping(params.handle, device_address, params.offset, aligned_size, false, big_page, false));
    }

    return NvResult::Success;
}

NvResult nvhost_as_gpu::UnmapBuffer(IoctlUnmapBuffer& params) {
    LOG_DEBUG(Service_NVDRV, "called, offset={:#x}", params.offset);
    std::scoped_lock lock(mutex);
    // Through FreeMappingLocked: the aligned range goes back to the allocator (the unaligned
    // size leaked the rest of the last page) and the offset is forgotten for FreeSpace.
    void(FreeMappingLocked(params.offset));
    return NvResult::Success;
}

NvResult nvhost_as_gpu::BindChannel(IoctlBindChannel& params) {
    LOG_DEBUG(Service_NVDRV, "called, fd={:X}", params.fd);

    auto gpu_channel_device = module.GetDevice<nvhost_gpu>(params.fd);
    gpu_channel_device->channel_state->memory_manager = gmmu.get();
    if (std::getenv("EDEN_NX2_IMAGE_TRACE") != nullptr) {
        LOG_INFO(Service_NVDRV, "Native address-space bind: owner={} session={} channel={} fd={}",
                 fmt::ptr(this), nx2_session.id, gpu_channel_device->channel_state->bind_id, params.fd);
    }
    return NvResult::Success;
}

void nvhost_as_gpu::GetVARegionsImpl(IoctlGetVaRegions& params) {
    params.buf_size = 2 * sizeof(VaRegion);

    params.regions = std::array<VaRegion, 2>{
        VaRegion{
            .offset = vm.small_page_allocator->GetVAStart() << VM::PAGE_SIZE_BITS,
            .page_size = VM::YUZU_PAGESIZE,
            ._pad0_{},
            .pages = vm.small_page_allocator->GetVALimit() - vm.small_page_allocator->GetVAStart(),
        },
        VaRegion{
            .offset = vm.big_page_allocator->GetVAStart() << vm.big_page_size_bits,
            .page_size = vm.big_page_size,
            ._pad0_{},
            .pages = vm.big_page_allocator->GetVALimit() - vm.big_page_allocator->GetVAStart(),
        },
    };
}

NvResult nvhost_as_gpu::GetVARegions1(IoctlGetVaRegions& params) {
    LOG_DEBUG(Service_NVDRV, "called, buf_addr={:X}, buf_size={:X}", params.buf_addr, params.buf_size);

    std::scoped_lock lock(mutex);

    if (!vm.initialised) {
        return NvResult::BadValue;
    }

    GetVARegionsImpl(params);

    return NvResult::Success;
}

NvResult nvhost_as_gpu::GetVARegions3(IoctlGetVaRegions& params, std::span<VaRegion> regions) {
    LOG_DEBUG(Service_NVDRV, "called, buf_addr={:X}, buf_size={:X}", params.buf_addr,
              params.buf_size);

    std::scoped_lock lock(mutex);

    if (!vm.initialised) {
        return NvResult::BadValue;
    }

    GetVARegionsImpl(params);

    const size_t num_regions = (std::min)(params.regions.size(), regions.size());
    for (size_t i = 0; i < num_regions; i++) {
        regions[i] = params.regions[i];
    }

    return NvResult::Success;
}

Kernel::KEvent* nvhost_as_gpu::QueryEvent(u32 event_id) {
    LOG_CRITICAL(Service_NVDRV, "Unknown AS GPU Event {}", event_id);
    return nullptr;
}

} // namespace Service::Nvidia::Devices
