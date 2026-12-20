// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2020 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <array>
#include <optional>
#include <vector>
#include <boost/container/small_vector.hpp>

#include "common/common_funcs.h"
#include "common/common_types.h"
#include "video_core/texture_cache/image_info.h"
#include "video_core/texture_cache/image_view_info.h"
#include "video_core/texture_cache/types.h"

namespace VideoCommon {
namespace CohDir { struct ImageSlot; }

enum class ImageFlagBits : u32 {
    AcceleratedUpload = 1 << 0, ///< Upload can be accelerated in the GPU
    Converted = 1 << 1,   ///< Guest format is not supported natively and it has to be converted
    CpuModified = 1 << 2, ///< Contents have been modified from the CPU
    GpuModified = 1 << 3, ///< Contents have been modified from the GPU
    Tracked = 1 << 4,     ///< Writes and reads are being hooked from the CPU JIT
    Strong = 1 << 5,      ///< Exists in the image table, the dimensions are can be trusted
    Registered = 1 << 6,  ///< True when the image is registered
    Picked = 1 << 7,      ///< Temporary flag to mark the image as picked
    Remapped = 1 << 8,    ///< Image has been remapped.
    Sparse = 1 << 9,      ///< Image has non continuous submemory.

    // Garbage Collection Flags
    BadOverlap = 1 << 10, ///< This image overlaps other but doesn't fit, has higher
                          ///< garbage collection priority
    Alias = 1 << 11,      ///< This image has aliases and has priority on garbage
                          ///< collection
    CostlyLoad = 1 << 12, ///< Protected from low-tier GC as it is costly to load back.

    // Rescaler
    Rescaled = 1 << 13,
    CheckingRescalable = 1 << 14,
    IsRescalable = 1 << 15,

    AsynchronousDecode = 1 << 16,
    IsDecoding = 1 << 17, ///< Is currently being decoded asynchronously.
    Unbacked = 1 << 18,   ///< Host image has no memory (too big to back); never upload/download.
    /// The host image keeps only mip levels >= host_level_offset (its decoded copy would not fit
    /// in VRAM); uploads skip the rest, downloads are never done.
    TrimmedLevels = 1 << 19,
    ZeroFilled = 1 << 20, ///< Cleared to zero blocks before its first asynchronous decode.
    /// Over Switch 2 sparse blocks nobody wrote: all zeros, so the host image has no memory
    /// (Unbacked) until the first write, which makes a backed image replace it.
    UnwrittenSparse = 1 << 21,
    /// A large array over Switch 2 sparse blocks: unbacked, each layer gets device memory when
    /// something is written to it (Image::BindLayers) and only those layers are uploaded.
    SparseLayers = 1 << 22,
    /// Taken as a clip-width render target (RT clip width; counts its alias copies into
    /// other images, rt_clip_width_sync_t_to_p).
    RtClipWidth = 1 << 23,
    /// aliased_images is not empty (kept with it: AddImageAlias, DeleteImage), so the draw's
    /// trivial-prepare test (TextureCache::FillImageViews) reads flags only.
    HasAliases = 1 << 24,
    /// The GPU wrote its guest range last when it was made (EDEN_NX2_TC_STALE_SKIP): guest
    /// memory holds nothing current. While it is also CpuModified (not used yet) its refresh
    /// zeroes it instead of uploading. A guest write drops the flag.
    StaleGuest = 1 << 25,
    /// GPU-written, and images GPU-written after it had replaced its contents when one of them
    /// went (TextureCache::ContentsSuperseded then no longer sees that one). A new GPU write or
    /// a full clear drops the flag.
    Overwritten = 1 << 26,
    /// Made (or taken over from a parked image) without its creation upload: the host image
    /// holds nothing of its own yet. Its first refresh (upload or zeroing) drops the flag; until
    /// then a full clear does not stand in for it and nothing is presented from it.
    FirstUse = 1 << 27,
    /// Its contents were loaded from guest memory after its last GPU write (a guest write, then
    /// a refresh): guest memory under it is current although GpuModified is still set. A GPU
    /// write drops the flag.
    GuestLoaded = 1 << 28,
    /// Made where an overwritten image of the same shape was deleted shortly before
    /// (EDEN_NX2_TC_OVERLAP_EVICT or the collector): the game comes back to this placement (a
    /// small set of shadow-map sizes, say). A new render target does not delete it again, and
    /// the collector keeps it for IdleFrames although newer writes superseded it.
    Recurring = 1 << 29,
    /// Its own address space mapped it to more than one device range when it was made (with
    /// Sparse only when the texture says so).
    NonContiguous = 1 << 30,
};
DECLARE_ENUM_FLAG_OPERATORS(ImageFlagBits)

struct ImageViewInfo;

struct AliasedImage {
    std::vector<ImageCopy> copies;
    ImageId id;
};

struct NullImageParams {};

struct ImageBase {
    explicit ImageBase(const ImageInfo& info, GPUVAddr gpu_addr, VAddr cpu_addr);
    explicit ImageBase(const NullImageParams&);

    [[nodiscard]] std::optional<SubresourceBase> TryFindBase(GPUVAddr other_addr) const noexcept;

    [[nodiscard]] ImageViewId FindView(const ImageViewInfo& view_info) const noexcept;

    void InsertView(const ImageViewInfo& view_info, ImageViewId image_view_id);

    [[nodiscard]] bool IsSafeGpuCopy() const noexcept;

    [[nodiscard]] bool Overlaps(VAddr overlap_cpu_addr, size_t overlap_size) const noexcept {
        const VAddr overlap_end = overlap_cpu_addr + overlap_size;
        return cpu_addr < overlap_end && overlap_cpu_addr < cpu_addr_end;
    }

    [[nodiscard]] bool OverlapsGPU(GPUVAddr overlap_gpu_addr, size_t overlap_size) const noexcept {
        const VAddr overlap_end = overlap_gpu_addr + overlap_size;
        const GPUVAddr gpu_addr_end = gpu_addr + guest_size_bytes;
        return gpu_addr < overlap_end && overlap_gpu_addr < gpu_addr_end;
    }

    void CheckBadOverlapState();
    void CheckAliasState();

    bool HasScaled() const {
        return has_scaled;
    }

    ImageInfo info;

    // 64-bit: title 1's 8192x8192x68 BC6H array is 5.67 GiB.
    u64 guest_size_bytes = 0;
    u64 unswizzled_size_bytes = 0;
    u64 converted_size_bytes = 0;
    u32 scale_rating = 0;
    u32 host_level_offset = 0; ///< Guest mip level held by host mip 0 (see TrimmedLevels).
    /// Pages (from the image's first page) the CPU wrote while the rest of a large image stays
    /// tracked; they are re-uploaded alone (partial refresh) and are untracked until then.
    std::vector<u32> partial_dirty_pages;
    /// Byte ranges (from the image start) whose GPU mapping changed; re-uploaded like the pages.
    std::vector<std::pair<u64, u64>> partial_remapped;
    /// Large layered images uploaded by layer: one bit per layer written since the last upload
    /// while CpuModified. Empty while CpuModified means the whole image.
    std::vector<u64> dirty_layers;
    /// SparseLayers and UnwrittenSparse images: Tegra::Nx2SparseWriteGeneration when last checked
    /// for written blocks, and (SparseLayers) each layer's written bytes then.
    u64 sparse_write_generation{~u64{0}};
    std::vector<u64> sparse_layer_written;
    u64 scale_tick = 0;
    bool has_scaled = false;

    size_t channel = 0;
    /// The address space it was registered in: its GPU page tables hold it, write-backs go
    /// through its memory manager.
    size_t address_space = 0;

    ImageFlagBits flags = ImageFlagBits::CpuModified;
    /// Low 32 bits of the frame tick of the image's last use
    /// (insertion, LRU touch or the lazy draw stamp; TextureCache::LruStamp widens it); next to
    /// flags, so the lazy draw use reads one cache line.
    u32 lru_stamp = 0;

    GPUVAddr gpu_addr = 0;
    VAddr cpu_addr = 0;
    VAddr cpu_addr_end = 0;

    u64 modification_tick = 0;
    /// EDEN_NX2_COH (plan amendment 6, stage 2C-b; kept on every boot): the sequence number of
    /// the last accepted guest write into the image, times two, plus one when that write may
    /// not have happened or may not cover the image ("may"; even: "is"). 0: never written. A
    /// view that appears later over the same bytes is ordered against this. An image made by a
    /// join starts with the largest stamp of its sources (TextureCache::CohInheritStamp).
    u64 coh_stamp = 0;
    CohDir::ImageSlot* coh_slot = nullptr;
    u64 coh_birth{};
    // Queue membership follows the image when it is retained across slot recycling.
    bool coh_open_download = false;
    u32 coh_download_batches = 0;
    /// A hinted (load_store_hint) block-linear TIC named it: its whole uploads decide the GOB
    /// order (Coh::Ingress, info.maxwell_order). Never cleared.
    bool hinted = false;
    /// Whole order decisions so far (Coh::Ingress DIAG: first vs later decision of an image).
    u32 order_decisions = 0;
#ifdef NX2_COH_DIAG
    u64 diag_download_stamp{}; // Last committed batch (FIFO), not the bind that queued it.
#endif
    std::vector<std::pair<u64, u64>> coh_deferred_marks;
    /// Its modification_tick when a write into it was last recorded for certain (a draw,
    /// full clear or dispatch that executes; TextureCache::NoteRecordedWrites); 0: never, and
    /// always for an image of several levels or layers.
    /// modification_tick alone also moves when it is only bound for writing.
    u64 written_tick = 0;
    /// Unbuilt-pipeline draw skip (async shader building; TextureCache::NoteDrawn):
    /// mip levels a recorded graphics draw wrote (colour, or depth/stencil) over all layers in
    /// frame drawn_levels_tick (drawn_levels_cur) and in the frame before it (drawn_levels_prev).
    /// A draw is skipped only into levels written in the previous frame (redrawn every frame).
    u32 drawn_levels_cur = 0;
    u32 drawn_levels_prev = 0;
    u64 drawn_levels_tick = 0;
    /// The frame tick of the last draw into it dropped by async shader building (0: none).
    u64 skipped_tick = 0;
    /// The frame tick of its last full clear (all of level 0, every layer; TextureCache::
    /// NoteCleared): a draw is skipped only into targets cleared earlier in the same frame.
    u64 cleared_tick = 0;
    size_t lru_index = SIZE_MAX;
    /// EDEN_NX2_GPU_CENSUS: how the image was last requested (GpuCensus::ImageUse).
    u8 census_use = 0;
    /// EDEN_NX2_GPU_CENSUS (step 7c): uploaded at its creation (4 MiB or more), its first use
    /// not seen yet (up4m_first_*).
    bool census_first_use = false;

    std::array<u32, MAX_MIP_LEVELS> mip_level_offsets{};

    std::vector<ImageViewInfo> image_view_infos;
    std::vector<ImageViewId> image_view_ids;

    boost::container::small_vector<u32, 16> slice_offsets;
    boost::container::small_vector<SubresourceBase, 16> slice_subresources;

    std::vector<AliasedImage> aliased_images;
    std::vector<ImageId> overlapping_images;
    ImageMapId map_view_id{};
};

struct ImageMapView {
    explicit ImageMapView(GPUVAddr gpu_addr, VAddr cpu_addr, size_t size, ImageId image_id);

    [[nodiscard]] bool Overlaps(VAddr overlap_cpu_addr, size_t overlap_size) const noexcept {
        const VAddr overlap_end = overlap_cpu_addr + overlap_size;
        const VAddr cpu_addr_end = cpu_addr + size;
        return cpu_addr < overlap_end && overlap_cpu_addr < cpu_addr_end;
    }

    [[nodiscard]] bool OverlapsGPU(GPUVAddr overlap_gpu_addr, size_t overlap_size) const noexcept {
        const GPUVAddr overlap_end = overlap_gpu_addr + overlap_size;
        const GPUVAddr gpu_addr_end = gpu_addr + size;
        return gpu_addr < overlap_end && overlap_gpu_addr < gpu_addr_end;
    }

    GPUVAddr gpu_addr;
    VAddr cpu_addr;
    size_t size;
    ImageId image_id;
    bool picked{};
};

struct ImageAllocBase {
    std::vector<ImageId> images;
};

bool AddImageAlias(ImageBase& lhs, ImageBase& rhs, ImageId lhs_id, ImageId rhs_id);

} // namespace VideoCommon
