// SPDX-FileCopyrightText: Copyright 2022 yuzu Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include "video_core/engines/fermi_2d.h"

namespace Tegra {
class MemoryManager;
}

namespace Tegra::Engines::Blitter {

class SoftwareBlitEngine {
public:
    explicit SoftwareBlitEngine(MemoryManager& memory_manager_);
    ~SoftwareBlitEngine();

    /// `rasterizer` (optional): asks the texture cache for the order of live images (Coh::Ingress).
    bool Blit(Fermi2D::Surface& src, Fermi2D::Surface& dst, Fermi2D::Config& copy_config,
              VideoCore::RasterizerInterface* rasterizer = nullptr);

    /// At a frame end: frees every engine's scratch over 8 MiB that no blit used for a second.
    static void TickFrame();

private:
    MemoryManager& memory_manager;
    struct BlitEngineImpl;
    std::unique_ptr<BlitEngineImpl> impl;
};

} // namespace Tegra::Engines::Blitter
