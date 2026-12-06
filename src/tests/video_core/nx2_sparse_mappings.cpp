// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "core/hle/service/nvdrv/devices/nx2_stub_device.h"

using Service::Nvidia::Devices::Nx2GpuMemoryRegistry;

namespace {

struct Event {
    char kind;
    u64 gpu;
    u64 cpu;
    u64 size;

    bool operator==(const Event&) const = default;
};

class Recorder {
public:
    explicit Recorder(std::vector<Event>& events_) : events{events_} {
        Nx2GpuMemoryRegistry::Get().AddListener(
            this, [this](u64 gpu, u64 cpu, u64 size) { events.push_back({'m', gpu, cpu, size}); },
            [this](u64 gpu, u64 size) { events.push_back({'u', gpu, 0, size}); },
            [this](u64 cpu, u64 size) { events.push_back({'r', 0, cpu, size}); },
            [this](u64 gpu, u64 size, bool create) {
                events.push_back({create ? 's' : 'd', gpu, 0, size});
            },
            [this](u64 gpu, u64 cpu, u64 size) { events.push_back({'b', gpu, cpu, size}); },
            [this](u64 gpu, u64 size) { events.push_back({'v', gpu, 0, size}); },
            [this](u64 gpu, u64 cpu, u64 size) { events.push_back({'t', gpu, cpu, size}); });
    }

    ~Recorder() {
        Nx2GpuMemoryRegistry::Get().RemoveListener(this);
    }

    Recorder(const Recorder&) = delete;
    Recorder& operator=(const Recorder&) = delete;

private:
    std::vector<Event>& events;
};

struct CleanRegistry {
    CleanRegistry() {
        Nx2GpuMemoryRegistry::Get().Reset();
    }
    ~CleanRegistry() {
        Nx2GpuMemoryRegistry::Get().Reset();
    }
};

} // Anonymous namespace

TEST_CASE("Nx2 destroyed memory retires its backing before the CPU address is registered again",
          "[nx2_mapping]") {
    CleanRegistry clean;
    auto& registry = Nx2GpuMemoryRegistry::Get();
    std::vector<Event> events;
    Recorder recorder{events};

    registry.Register(0x1200000, 0x3000);
    registry.RecordDeviceRange(0x1200000, 0x3000, 0x8000000);
    events.clear();
    registry.Unregister(0x1200000, 0x3000);
    CHECK(events == std::vector<Event>{{'u', 0x1200000, 0, 0x3000},
                                       {'r', 0, 0x1200000, 0x3000}});
    CHECK_FALSE(registry.DeviceAddressOf(0x1200000));

    events.clear();
    registry.Register(0x1200000, 0x1000);
    CHECK(events == std::vector<Event>{{'m', 0x1200000, 0x1200000, 0x1000}});
    registry.RecordDeviceRange(0x1200000, 0x1000, 0x9000000);
    CHECK(registry.DeviceAddressOf(0x1200000) == u64{0x9000000});
}

TEST_CASE("Nx2 destroyed memory leaves no GPU alias mapped into it and retains backing until its "
          "image lease retires",
          "[nx2_mapping]") {
    CleanRegistry clean;
    auto& registry = Nx2GpuMemoryRegistry::Get();
    std::vector<Event> events;
    Recorder recorder{events};

    registry.Register(0x1300000, 0x3000);
    registry.MapAt(0x1400000, 0x1301000, 0x1000);
    const auto lease = registry.AcquireNative(0x1302000, 0x1000);
    REQUIRE(lease);
    registry.RecordDeviceRange(0x1300000, 0x3000, 0xa000000);
    events.clear();
    // The alias at another GPU address goes with the memory (upstream bcb37c49f7: the game reuses
    // the memory as heap at once); the lease keeps its page and the backing.
    std::vector<std::pair<u64, u64>> others;
    registry.Unregister(0x1300000, 0x3000, &others);
    CHECK(events == std::vector<Event>{{'u', 0x1300000, 0, 0x2000}, {'u', 0x1400000, 0, 0x1000}});
    CHECK(others == std::vector<std::pair<u64, u64>>{{0x1400000, 0x1000}});
    CHECK(registry.DeviceAddressOf(0x1300000) == u64{0xa000000});

    events.clear();
    registry.Unmap(0x1400000, 0x1000);
    CHECK(events.empty());
    events.clear();
    registry.ReleaseNative(*lease);
    CHECK(events == std::vector<Event>{{'u', 0x1302000, 0, 0x1000},
                                       {'r', 0, 0x1300000, 0x3000}});
    CHECK_FALSE(registry.DeviceAddressOf(0x1300000));
}

TEST_CASE("Nx2 sparse reservations sit under explicit overlays", "[nx2_mapping]") {
    CleanRegistry clean;
    auto& registry = Nx2GpuMemoryRegistry::Get();
    std::vector<Event> events;
    Recorder recorder{events};

    registry.MapAt(0x104000, 0x900000, 0x1000);
    events.clear();
    REQUIRE(registry.CreateSparse(0x100000, 0x10000));
    CHECK(events ==
          std::vector<Event>{{'s', 0x100000, 0, 0x10000}, {'m', 0x104000, 0x900000, 0x1000}});

    events.clear();
    registry.Unmap(0x104000, 0x1000);
    CHECK(events == std::vector<Event>{{'v', 0x104000, 0, 0x1000}});

    registry.MapAt(0x10f000, 0x910000, 0x2000);
    events.clear();
    registry.Unmap(0x10f000, 0x2000);
    CHECK(events == std::vector<Event>{{'v', 0x10f000, 0, 0x1000}, {'u', 0x110000, 0, 0x1000}});
}

TEST_CASE("Nx2 sparse regions reject overlaps and mismatched destroys", "[nx2_mapping]") {
    CleanRegistry clean;
    auto& registry = Nx2GpuMemoryRegistry::Get();

    REQUIRE(registry.CreateSparse(0x200000, 0x10000));
    CHECK_FALSE(registry.CreateSparse(0x200000, 0x10000));
    CHECK_FALSE(registry.CreateSparse(0x208000, 0x10000));
    CHECK_FALSE(registry.CreateSparse(0x1f8000, 0x9000));
    CHECK_FALSE(registry.CreateSparse(0x300000, 0));
    CHECK_FALSE(registry.DestroySparse(0x200000, 0x8000));
    CHECK_FALSE(registry.DestroySparse(0x204000, 0x10000));
    CHECK(registry.DestroySparse(0x200000, 0x10000));
    CHECK_FALSE(registry.DestroySparse(0x200000, 0x10000));

    const auto lease = registry.AcquireNative(0x300000, 0x1000);
    REQUIRE(lease);
    CHECK_FALSE(registry.CreateSparse(0x2ff000, 0x2000));
    REQUIRE(registry.CreateSparse(0x400000, 0x10000));
    CHECK_FALSE(registry.AcquireNative(0x40f000, 0x2000));
    registry.ReleaseNative(*lease);
}

TEST_CASE("Nx2 late listeners replay reservations, resident blocks, then overlays", "[nx2_mapping]") {
    CleanRegistry clean;
    auto& registry = Nx2GpuMemoryRegistry::Get();

    REQUIRE(registry.CreateSparse(0x400000, 0x800000));
    registry.BackSparse(0x400000, 0xa00000, 0x400000);
    registry.BackSparse(0xc00000, 0xe00000, 0x1000);
    registry.BackSparse(0xbff000, 0xf00000, 0x2000);
    registry.MapAt(0x900000, 0xb00000, 0x1000);

    std::vector<Event> events;
    Recorder recorder{events};
    CHECK(events == std::vector<Event>{{'s', 0x400000, 0, 0x800000},
                                       {'b', 0x400000, 0xa00000, 0x400000},
                                       {'m', 0x900000, 0xb00000, 0x1000}});
}

TEST_CASE("Nx2 sparse destroys drop their overlays and resident blocks", "[nx2_mapping]") {
    CleanRegistry clean;
    auto& registry = Nx2GpuMemoryRegistry::Get();
    std::vector<Event> events;
    Recorder recorder{events};

    REQUIRE(registry.CreateSparse(0x400000, 0x800000));
    registry.BackSparse(0x400000, 0xa00000, 0x400000);
    registry.MapAt(0x900000, 0xb00000, 0x1000);
    events.clear();
    REQUIRE(registry.DestroySparse(0x400000, 0x800000));
    CHECK(events == std::vector<Event>{{'d', 0x400000, 0, 0x800000}, {'u', 0x900000, 0, 0x1000}});

    std::vector<Event> late_events;
    Recorder late{late_events};
    CHECK(late_events.empty());
}

TEST_CASE("Nx2 retained backing completes only after its last user retires", "[nx2_mapping]") {
    CleanRegistry clean;
    auto& registry = Nx2GpuMemoryRegistry::Get();
    std::vector<Event> events;
    Recorder recorder{events};
    const auto retired = [&events](u64 cpu, u64 size) {
        return [&events, cpu, size] { events.push_back({'c', 0, cpu, size}); };
    };

    registry.MapAt(0x600000, 0xd00000, 0x2000);
    events.clear();
    registry.ReleaseBacking(0xd00000, 0x2000, retired(0xd00000, 0x2000));
    CHECK(events.empty());
    registry.Unmap(0x600000, 0x2000);
    CHECK(events == std::vector<Event>{{'u', 0x600000, 0, 0x2000},
                                       {'r', 0, 0xd00000, 0x2000},
                                       {'c', 0, 0xd00000, 0x2000}});

    const auto lease = registry.AcquireNative(0xe00000, 0x1000);
    REQUIRE(lease);
    events.clear();
    registry.ReleaseBacking(0xe00000, 0x1000, retired(0xe00000, 0x1000));
    CHECK(events.empty());
    registry.ReleaseNative(*lease);
    CHECK(events == std::vector<Event>{{'u', 0xe00000, 0, 0x1000},
                                       {'r', 0, 0xe00000, 0x1000},
                                       {'c', 0, 0xe00000, 0x1000}});

    events.clear();
    registry.ReleaseBacking(0xf00000, 0x1000, retired(0xf00000, 0x1000));
    CHECK(events == std::vector<Event>{{'r', 0, 0xf00000, 0x1000}, {'c', 0, 0xf00000, 0x1000}});
}

TEST_CASE("Nx2 remapped GPU ranges replace their backing", "[nx2_mapping]") {
    CleanRegistry clean;
    auto& registry = Nx2GpuMemoryRegistry::Get();
    std::vector<Event> events;
    Recorder recorder{events};

    registry.MapAt(0x700000, 0x1000000, 0x1000);
    events.clear();
    registry.MapAt(0x700000, 0x1100000, 0x1000);
    CHECK(events == std::vector<Event>{{'m', 0x700000, 0x1100000, 0x1000}});

    events.clear();
    registry.ReleaseBacking(0x1000000, 0x1000);
    CHECK(events == std::vector<Event>{{'r', 0, 0x1000000, 0x1000}});
    events.clear();
    registry.ReleaseBacking(0x1100000, 0x1000);
    CHECK(events.empty());
}

TEST_CASE("Nx2 sparse tiles re-point a region's pages and are replayed as they are now",
          "[nx2_mapping]") {
    CleanRegistry clean;
    auto& registry = Nx2GpuMemoryRegistry::Get();
    std::vector<Event> events;
    {
        Recorder recorder{events};
        REQUIRE(registry.CreateSparse(0x400000, 0x40000));
        // A block the GPU wrote, then the game starts mapping tiles: the block gives its memory up.
        registry.BackSparse(0x400000, 0x9000000, 0x10000);
        events.clear();
        REQUIRE(registry.MapSparseTile(0x400000, 0, 0x10000));
        CHECK(events == std::vector<Event>{{'t', 0x400000, 0, 0x10000}});

        events.clear();
        REQUIRE(registry.MapSparseTile(0x404000, 0x1200000, 0x8000));
        REQUIRE(registry.MapSparseTile(0x420000, 0x1300000, 0x4000));
        // An unmap in the middle of the first tile leaves its two ends.
        REQUIRE(registry.MapSparseTile(0x406000, 0, 0x2000));
        CHECK(events == std::vector<Event>{{'t', 0x404000, 0x1200000, 0x8000},
                                           {'t', 0x420000, 0x1300000, 0x4000},
                                           {'t', 0x406000, 0, 0x2000}});
        // Outside any region: refused, nothing told.
        events.clear();
        CHECK_FALSE(registry.MapSparseTile(0x500000, 0x1400000, 0x1000));
        CHECK_FALSE(registry.MapSparseTile(0x43f000, 0x1400000, 0x2000));
        CHECK(events.empty());
    }
    // A later address space gets the region and the tiles as they are now, and no block.
    events.clear();
    Recorder late{events};
    CHECK(events == std::vector<Event>{{'s', 0x400000, 0, 0x40000},
                                       {'t', 0x404000, 0x1200000, 0x2000},
                                       {'t', 0x408000, 0x1204000, 0x4000},
                                       {'t', 0x420000, 0x1300000, 0x4000}});
}

TEST_CASE("Nx2 destroyed memory leaves no sparse tile mapped into it", "[nx2_mapping]") {
    CleanRegistry clean;
    auto& registry = Nx2GpuMemoryRegistry::Get();
    std::vector<Event> events;
    Recorder recorder{events};
    REQUIRE(registry.CreateSparse(0x400000, 0x40000));
    registry.Register(0x1200000, 0x10000);
    registry.Register(0x1300000, 0x10000);
    // Two tiles of the first memory (its middle and its end), one of the second.
    REQUIRE(registry.MapSparseTile(0x404000, 0x1204000, 0x8000));
    REQUIRE(registry.MapSparseTile(0x410000, 0x120e000, 0x2000));
    REQUIRE(registry.MapSparseTile(0x420000, 0x1300000, 0x4000));

    events.clear();
    std::vector<std::pair<u64, u64>> others;
    registry.Unregister(0x1200000, 0x10000, &others);
    CHECK(std::ranges::count(events, Event{'t', 0x404000, 0, 0x8000}) == 1);
    CHECK(std::ranges::count(events, Event{'t', 0x410000, 0, 0x2000}) == 1);
    CHECK(std::ranges::count_if(events, [](const Event& event) {
              return event.kind == 't' && event.gpu == 0x420000;
          }) == 0);
    CHECK(std::ranges::count(others, std::pair<u64, u64>{0x404000, 0x8000}) == 1);
    CHECK(std::ranges::count(others, std::pair<u64, u64>{0x410000, 0x2000}) == 1);

    // A later address space gets only the tile that is left.
    events.clear();
    Recorder late{events};
    CHECK(std::ranges::count_if(events, [](const Event& event) { return event.kind == 't'; }) == 1);
    CHECK(std::ranges::count(events, Event{'t', 0x420000, 0x1300000, 0x4000}) == 1);
}
