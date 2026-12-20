// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <array>
#include <atomic>
#include <span>

#include "common/common_types.h"

namespace Core {
template <typename Traits>
class DeviceMemoryManager;
}
namespace Tegra {
struct MaxwellDeviceTraits;
class MemoryManager;
}
namespace VideoCommon {
struct ImageInfo;
}

// Byte order of hinted block-linear textures (plans/maxwell-provenance/plan.md, contract
// formal-v3/mxw-prov.txt). A hinted texture is read in Maxwell order unless evidence says its
// bytes may be emulator-native; then a content check decides and ambiguity means native.
// Evidence is session-sticky observer state: set at producer sites, never cleared by a store,
// never a mint, wait or flush, and it moves no data. It only chooses the order of the next
// unswizzle of guest bytes.
namespace VideoCommon::Coh::Ingress {

// One Writer bit per 4 KiB page of the DRAM backing.
struct Pages {
    static constexpr u64 Size = u64{32} << 30;
    static constexpr u64 Count = Size >> 12;
    std::array<std::atomic<u64>, Count / 64> words{};

    void Mark(u64 page) noexcept {
        if (page >= Count) return;
        auto& word = words[page / 64];
        const u64 bit = u64{1} << (page % 64);
        if (!(word.load(std::memory_order_relaxed) & bit)) word.fetch_or(bit);
    }
    void Unmark(u64 page) noexcept {
        if (page >= Count) return;
        auto& word = words[page / 64];
        const u64 bit = u64{1} << (page % 64);
        if (word.load(std::memory_order_relaxed) & bit) word.fetch_and(~bit);
    }
    [[nodiscard]] bool Written(u64 page) const noexcept {
        return page >= Count || (words[page / 64].load() >> (page % 64) & 1);
    }
};
static_assert(sizeof(Pages) == 1024 * 1024);

// Frozen at Start, before Host1x and any producer exists; read without synchronization.
extern bool active;
void Start(bool requested) noexcept;
void Bind(Core::DeviceMemoryManager<Tegra::MaxwellDeviceTraits>& memory) noexcept;
void Stop() noexcept;
void Revoke() noexcept;

// Producers. Each marks before it writes the bytes. Callers test `active` first.
/// Host pointer into the DRAM backing, contiguous; no fence: call Fence() once after.
/// `from_raw` (DIAG attribution): the mark stands for raw GPU writes (direct windows).
void MarkHost(const u8* host, u64 size, bool from_raw = false) noexcept;
void Fence() noexcept;
void MarkDevice(u64 device, u64 size) noexcept;
/// Returns true when a GPU page had no device mapping yet (Nx2BackSparseWrite installs it at the
/// write): call again after the write; producers on the decision thread rely on program order.
[[nodiscard]] bool MarkGpu(const Tegra::MemoryManager& memory, u64 gpu, u64 size) noexcept;
/// A raw GPU writer (buffer copy, direct window, direct DMA) may write [device, +size).
void Raw(u64 device, u64 size) noexcept;
/// Device mapping about to be removed or replaced: raw evidence moves to the physical pages.
void Release(u64 device, u64 size) noexcept;
/// Raw copy: the destination inherits the source's evidence; unresolved sources count.
void CopyDevice(u64 dst, u64 src, u64 size) noexcept;
/// Call after the source bytes were read (flushed) and before the destination is written;
/// returns true when a destination page had no device mapping yet: call again after the write.
[[nodiscard]] bool CopyGpu(const Tegra::MemoryManager& memory, u64 dst, u64 src, u64 size) noexcept;
/// Software block-linear writers: Maxwell only if every live covering image is Maxwell.
/// Images decided Maxwell so far; zero lets writers skip the texture cache query.
extern std::atomic<u64> maxwell_images;

// Decision (GPU thread). Reasons are also the DIAG attribution.
enum class Reason : u8 {
    None, Clean, ContentMaxwell, ContentNative, Ambiguous, Revoked, MultiMapped, Shape,
    Format, Count
};
/// Read the bytes first: this walk fences, then reads the evidence (mxw-ord: read, fence, walk).
[[nodiscard]] bool Evidence(const Tegra::MemoryManager& memory, u64 gpu, u64 size) noexcept;
/// Reason::None when the shape and format have an offline decoder witness, else Shape or Format.
[[nodiscard]] Reason Refusal(const ImageInfo& info) noexcept;
struct Score {
    double native{};
    double maxwell{};
    bool valid{};
};
[[nodiscard]] bool ClearMaxwell(const Score& score) noexcept;
/// Content decision for captured software-copy source bytes under evidence (DMA, blit).
[[nodiscard]] bool ContentMaxwell(u32 bytes_per_pixel, u32 width, u32 height, u32 depth,
                                  u32 block_height, u32 block_depth,
                                  std::span<const u8> guest) noexcept;
/// Whole decision for a hinted image over the guest bytes already read into `guest`
/// (the image's bytes from its start). Returns Maxwell; records the reason.
/// `decisions`: whole decisions this image had before (DIAG static/refreshed split).
[[nodiscard]] bool Decide(const Tegra::MemoryManager& memory, u64 gpu, u64 size,
                          const ImageInfo& info, std::span<const u8> guest, Reason& reason,
                          u32 decisions) noexcept;
#ifdef NX2_COH_DIAG
void NotePartial() noexcept;
void NoteRefused(Reason reason) noexcept;
#endif

} // namespace VideoCommon::Coh::Ingress
