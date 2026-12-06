// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <array>
#include <filesystem>
#include <memory>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <system_error>

#include "common/fs/path_util.h"
#include "common/page_table.h"
#include "common/settings.h"
#include "core/core.h"
#include "core/core_timing.h"
#include "core/hle/kernel/k_process.h"
#include "core/hle/kernel/k_thread.h"
#include "core/hle/kernel/kernel.h"
#include "core/memory.h"

namespace Tests {

/// A NAND and SD card folder of their own in the temporary directory while a test makes a
/// Core::System (its profile manager and reporter read and write there); put back afterwards.
class ScopedSystemPaths {
public:
    ScopedSystemPaths() {
        std::random_device random;
        do {
            directory = std::filesystem::temp_directory_path() /
                        ("eden-system-test-" + std::to_string(random()));
        } while (!std::filesystem::create_directory(directory));
        std::filesystem::create_directory(directory / "sdmc");
        Common::FS::SetEdenPath(Common::FS::EdenPath::NANDDir, directory);
        Common::FS::SetEdenPath(Common::FS::EdenPath::SDMCDir, directory / "sdmc");
        Settings::values.use_multi_core.SetValue(false);
    }

    ~ScopedSystemPaths() {
        std::error_code error;
        std::filesystem::create_directories(previous_nand, error);
        std::filesystem::create_directories(previous_sdmc, error);
        Common::FS::SetEdenPath(Common::FS::EdenPath::NANDDir, previous_nand);
        Common::FS::SetEdenPath(Common::FS::EdenPath::SDMCDir, previous_sdmc);
        Settings::values.current_user = previous_user;
        Settings::values.use_multi_core.SetValue(previous_multicore);
        std::filesystem::remove_all(directory, error);
    }

    ScopedSystemPaths(const ScopedSystemPaths&) = delete;
    ScopedSystemPaths& operator=(const ScopedSystemPaths&) = delete;

    const std::filesystem::path& Directory() const {
        return directory;
    }

private:
    const std::filesystem::path previous_nand =
        Common::FS::GetEdenPath(Common::FS::EdenPath::NANDDir);
    const std::filesystem::path previous_sdmc =
        Common::FS::GetEdenPath(Common::FS::EdenPath::SDMCDir);
    const s32 previous_user = Settings::values.current_user.GetValue();
    const bool previous_multicore = Settings::values.use_multi_core.GetValue();
    std::filesystem::path directory;
};

/// A System with its kernel running and one process whose guest pages Base..Base+Size are backed
/// by `backing`, for tests that hand guest buffers to a service.
class GuestContext {
public:
    static constexpr u64 Base = 0x4000;
    static constexpr u64 Size = 0x6000;

    GuestContext() {
        try {
            system.Initialize();
            dummy_thread.emplace(system.Kernel());
            if (Kernel::KThread::InitializeDummyThread(system, &*dummy_thread, nullptr)
                    .IsFailure()) {
                throw std::runtime_error("Cannot initialize the test thread");
            }
            system.Kernel().SetCurrentEmuThread(&*dummy_thread);
            system.Kernel().Initialize();
            kernel_initialized = true;
            process.emplace(system.Kernel());
            Kernel::KAutoObject::Create(&*process);
            auto& table = process->GetPageTable().GetImpl();
            table.Resize(20, 12);
            storage = std::make_unique<Backing>();
            backing = storage->bytes.data();
            for (u64 offset = 0; offset < Size; offset += 0x1000) {
                table.entries.GetAndFault((Base + offset) >> 12)
                    .Store(false, Common::PageType::Memory,
                           reinterpret_cast<uintptr_t>(backing + offset) - (Base + offset));
            }
            process->GetMemory().SetCurrentPageTable(*process);
        } catch (...) {
            Cleanup();
            throw;
        }
    }

    ~GuestContext() {
        Cleanup();
    }

    Core::Memory::Memory& Memory() {
        return process->GetMemory();
    }

    ScopedSystemPaths paths;
    Core::System system;
    std::optional<Kernel::KProcess> process;
    u8* backing{};

private:
    void Cleanup() {
        if (process) {
            system.Kernel().UnregisterKernelObject(&*process);
            process.reset();
        }
        if (kernel_initialized) {
            system.CoreTiming().ClearPendingEvents();
            system.Kernel().Shutdown();
            kernel_initialized = false;
        }
        system.Kernel().SetCurrentEmuThread(nullptr);
        if (dummy_thread) {
            system.Kernel().UnregisterKernelObject(&*dummy_thread);
            dummy_thread.reset();
        }
    }

    struct alignas(0x1000) Backing {
        std::array<u8, Size> bytes{};
    };
    std::unique_ptr<Backing> storage;
    std::optional<Kernel::KThread> dummy_thread;
    bool kernel_initialized{};
};

} // namespace Tests
