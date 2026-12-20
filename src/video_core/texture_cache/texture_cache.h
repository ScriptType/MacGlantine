// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: 2023 yuzu Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <unordered_set>
#include "common/nx2_direct_hook.h"
#include <algorithm>
#include <numeric>
#include <cstdlib>
#include <limits>
#include <map>
#include <set>
#include <vector>
#include <optional>
#include <bit>
#include "common/container/unordered_map.h"
#include <boost/container/small_vector.hpp>

#include "common/alignment.h"
#include "common/bit_util.h"
#include "common/memory_pressure.h"
#include "common/nx2_mem_census.h"
#include "common/nx2_host_fault.h"
#include "common/nx2_mem_profile.h"
#include "common/scope_exit.h"
#include "common/settings.h"
#include "common/slot_vector.h"
#include "video_core/control/channel_state.h"
#include "video_core/dirty_flags.h"
#include "video_core/engines/kepler_compute.h"
#include "video_core/guest_memory.h"
#include "video_core/host1x/gpu_device_memory_manager.h"
#include "video_core/texture_cache/formatter.h"
#include "video_core/texture_cache/conversion.h"
#include "video_core/texture_cache/image_view_base.h"
#include "video_core/texture_cache/physical_alias.h"
#include "video_core/texture_cache/samples_helper.h"
#include "video_core/texture_cache/texture_cache_base.h"
#include "video_core/texture_cache/util.h"
#include "video_core/texture_cache/write_back_space.h"
#include "video_core/nx2_upcensus.h"
#include "video_core/nx2.h"
#include "video_core/nx2_bind_diag.h"
#include "video_core/nx2_gpu_census.h"
#include "video_core/nx2_perf_counters.h"
#include "video_core/nx2_ubo_tags.h"
#include "video_core/nx2_profile.h"
#include "video_core/shader_handle_program.h"
#include "video_core/cache_tracking_diagnostics.h"
#include "video_core/textures/decoders.h"
#ifdef NX2_COH_DIAG
#include "video_core/texture_cache/nx2_sparse_tile_diag.h"
#endif

namespace VideoCommon {
#ifdef NX2_COH_DIAG
namespace RemapDiag {
// Conservative lower bound, not an ownership query: Collect would materialize followers.
// Follow certifies at least one unsettled sole-writer piece with no other replica or
// owed snapshot. Never infer whole-image loss or conclude clean from absent coverage.
inline void Observe(Route route, const ImageBase& image, u64 address, u64 size, u64 frame,
                    bool downloadable, bool superseded) {
    const bool dirty = image.IsSafeGpuCopy() && !superseded &&
                       False(image.flags & (ImageFlagBits::GuestLoaded | ImageFlagBits::FirstUse |
                                            ImageFlagBits::Remapped));
    const bool may = (image.coh_stamp & 1) || image.info.resources.levels != 1 ||
                     image.info.resources.layers != 1;
    bool certified = false;
#ifndef NX2_COH_LEGACY_IMAGES
    const auto* slot = image.coh_slot;
    if (dirty && !may && image.coh_stamp && slot && slot->birth == image.coh_birth &&
        !slot->coverage_only && !slot->has_inputs.load() && !CohDir::Lease::queued.load() &&
        image.aliased_images.empty() && image.overlapping_images.empty() &&
        False(image.flags & (ImageFlagBits::Sparse | ImageFlagBits::NonContiguous))) {
        using Stamp = CohDir::ImageSlot::Committed;
        const u64 word = slot->stamp.word.load();
        certified = (word >> 3) == image.coh_stamp &&
                    (word & (Stamp::Busy | Stamp::Follower)) == Stamp::Follower;
    }
#endif
    const Result result = Classify({dirty, downloadable,
        image.coh_open_download || !image.coh_deferred_marks.empty(), image.coh_download_batches != 0,
        image.diag_download_stamp && (image.diag_download_stamp >> 1) < (image.coh_stamp >> 1),
        may, certified});
    const u64 n = counts[route][result].fetch_add(1, std::memory_order_relaxed);
    if (result == Clean) return;
    const unsigned mask = route == Notice ? changes : 0;
    if (route == Notice && result != Unsupported) ++paths[mask];
    if (n < 8) {
        std::fprintf(stderr, "L4_REMAP sample route=%u bucket=%u frame=%llu mask=%u birth=%llu stamp=%llu gpu=%llx device=%llx bytes=%llu change=%llx length=%llu\n",
                     unsigned(route), unsigned(result), frame, mask, image.coh_birth, image.coh_stamp,
                     image.gpu_addr, image.cpu_addr, image.guest_size_bytes, address, size);
    }
}
} // namespace RemapDiag
#endif

inline const bool coh_track_images = Coh::r1_on || CohDir::on;

inline bool NativeDrawDiagnostics() {
    static const bool enabled = std::getenv("EDEN_NATIVE_DRAW_DIAGNOSTICS") != nullptr;
    return enabled;
}

/// EDEN_NX2_TEXPREP_VERIFY=1: FillImageViews also runs the full prepare where its fast path or
/// repeat skip did not, and checks that it changed nothing; TIC/TSC reads are compared with a
/// ReadBlockUnsafe read. Mismatches count in dp_tex_verify_mismatch and are logged.
inline bool TexPrepVerify() {
    static const bool on = [] {
        const char* const value = std::getenv("EDEN_NX2_TEXPREP_VERIFY");
        return value != nullptr && value[0] == '1';
    }();
    return on;
}

/// Lazy LRU: a draw's trivial texture prepare (FillImageViews) tests one flags word (HasAliases in
/// place of aliased_images) and only stamps the image's lru_stamp beside it instead of the LRU
/// relink (Touch: the deque item and its neighbours). The collector relinks an image it meets at
/// the list head whose stamp is recent (ForEachItemBelowLazy; it stops at the first item of a
/// recent list tick, as an eager walk would, and relinks or visits at most 512 per walk); LRU
/// order among old images becomes approximate and evictions can come later, never earlier
/// (EDEN_NX2_TEXPREP_VERIFY=1: the collector checks each image it visits against its stamp,
/// "lru_evict"). Counted with EDEN_NX2_DRAWPREP_STATS: lru_first_touches (trivial draw uses of an
/// image that are its first use in the frame by any path; insertion and LRU touches also stamp),
/// lru_lazy_relinks (the collector's relinks), lru_walk_stop_fresh/budget (why a walk ended),
/// gc_visit_kept (visits that kept the image). With EDEN_NX2_TEXPREP_VERIFY=1 the check prepare of
/// a stamped use does not touch the LRU list, so the lazy order is what gets tested.

/// RT clip width (at native resolution only): a color or depth render target lookup whose
/// register width is the block-linear padding of the surface clip width (clip at 0,0, clip height the register height) takes the clip-width shape when an image
/// or level of that shape exists at its address (TextureCache::RtClipWidthInfo) with the
/// target's guest layout (RtClipWidthLayoutMatches), not a second, padded image kept in sync by
/// alias copies. No join, no deletion. Given back for a framebuffer whose render area it would
/// shrink (RtClipWidthShrinks). A draw sampling a level and layer such a target would render
/// into (RtClipWidthPreCheck, before the draw's render target lookup) gives that target back for
/// good, by address space, address, register shape and clip width (at most 256, least recently
/// used dropped; an unmap drops its range's). Counted: rt_clip_width_hits,
/// rt_clip_width_skip_{other,offset,height,pad,none,fb,layout,feedback},
/// rt_clip_width_feedback_{overlap,disjoint}, rt_clip_width_overlap_after (the gate: a hit still
/// over a sampled view after the lookup, must stay 0), rt_clip_width_blocked (the list's size),
/// rt_clip_width_sync_t_to_p.
///
/// A clear invalidates a bound render target (skips its contents refresh and alias sync) only
/// when it clears all of it: the geometry, and for color target i: i is the clear's RT and R, G,
/// B and A are set; for depth-stencil: Z if the format has depth, S with a stencil front mask of
/// 0xFF if it has stencil (TextureCache::IsFullClear). Counted: full_clear_denied_aspect.

inline void TexPrepVerifyResult(bool match, const char* what, u64 a, u64 b) {
    Nx2Perf::Add(Nx2Perf::Counter::DpTexVerify);
    if (match) {
        return;
    }
    Nx2Perf::Add(Nx2Perf::Counter::DpTexVerifyMismatch);
    // The first 32 per check (`what`, a literal told apart by address; 16 kinds at most), so one
    // flooding check does not hide the others.
    static std::array<const char*, 16> kinds{};
    static std::array<u32, 16> logged{};
    for (size_t i = 0; i < kinds.size(); ++i) {
        if (kinds[i] == nullptr) {
            kinds[i] = what;
        }
        if (kinds[i] != what) {
            continue;
        }
        if (logged[i] < 32) {
            ++logged[i];
            LOG_WARNING(HW_GPU, "texprep verify mismatch: {} {:#x} {:#x}", what, a, b);
        }
        return;
    }
}

template <typename T>
void TexPrepVerifyDescriptor(const Tegra::MemoryManager& gpu_memory,
                             const DescriptorTable<T>& table, u32 index) {
    const GPUVAddr gpu_addr = table.current_gpu_addr + index * sizeof(T);
    T fresh;
    gpu_memory.ReadBlockUnsafe(gpu_addr, std::addressof(fresh), sizeof(T));
    TexPrepVerifyResult(fresh == table.descriptors[index], "descriptor", gpu_addr, index);
}

/// Stores the ID resolved for an entry Read returned true for in the table's ID array (and in
/// the map with EDEN_NX2_DESC_ID_CACHE=verify).
template <typename T, typename Map>
void DescIdCacheStore(DescriptorTable<T>& table, Map& map, u32 index, u32 map_index,
                      Common::SlotId id) {
    if (Nx2Perf::desc_id_cache_verify) [[unlikely]] {
        map.insert_or_assign(map_index, id);
    }
    table.ids[index] = id;
    table.id_counts.Count(Nx2Perf::DescIdCacheCounts::Misses);
}

/// The ID of an entry Read returned false for, from the table's ID array
/// (EDEN_NX2_DESC_ID_CACHE=verify: from the map, compared with the array's).
template <typename T, typename Map>
Common::SlotId DescIdCacheLoad(DescriptorTable<T>& table, const Map& map, u32 index,
                               u32 map_index, const char* what) {
    table.id_counts.Count(Nx2Perf::DescIdCacheCounts::Hits);
    if (!Nx2Perf::desc_id_cache_verify) [[likely]] {
        return table.ids[index];
    }
    const Common::SlotId id = map.find(map_index)->second;
    const Common::SlotId cached = table.ids[index];
    if (cached != id) {
        table.id_counts.Count(Nx2Perf::DescIdCacheCounts::Mismatch);
        Nx2Perf::DescIdCacheMismatchLog(what, (map_index & Common::SlotId::TAGGED_VALUE) != 0,
                                        index, table.current_gpu_addr, id.index, cached.index);
    }
    return id;
}

using Tegra::Texture::TICEntry;
using Tegra::Texture::TSCEntry;
using VideoCore::Surface::GetFormatType;
using VideoCore::Surface::PixelFormat;
using VideoCore::Surface::SurfaceType;
using namespace Common::Literals;

template <class P>
TextureCache<P>::TextureCache(Runtime& runtime_, Tegra::MaxwellDeviceMemoryManager& device_memory_)
    : runtime{runtime_}, device_memory{device_memory_} {
#ifdef NX2_COH_DIAG
    RemapDiag::Install();
#endif
    if (Nx2Perf::HandoffStats()) {
        // EDEN_NX2_HANDOFF_STATS: contended waits by holder, into stats of its own (the census's
        // gc_dl_fence_* are the buffer cache mutex's).
        static Common::SpinRecursiveMutex::WaitStats handoff_wait_stats{
            .holder_hook = &Nx2Perf::HandoffLockWait};
        mutex.EnableWaitStats(&handoff_wait_stats);
    }
    // Configure null sampler
    TSCEntry sampler_descriptor{};
    sampler_descriptor.min_filter.Assign(Tegra::Texture::TextureFilter::Linear);
    sampler_descriptor.mag_filter.Assign(Tegra::Texture::TextureFilter::Linear);
    sampler_descriptor.mipmap_filter.Assign(Tegra::Texture::TextureMipmapFilter::Linear);
    sampler_descriptor.cubemap_anisotropy.Assign(1);

    // These values were chosen based on typical peak swizzle data sizes seen in some titles
    constexpr size_t SWIZZLE_DATA_BUFFER_INITIAL_CAPACITY = 8_MiB;
    constexpr size_t UNSWIZZLE_DATA_BUFFER_INITIAL_CAPACITY = 1_MiB;
    swizzle_data_buffer.resize_destructive(SWIZZLE_DATA_BUFFER_INITIAL_CAPACITY);
    unswizzle_data_buffer.resize_destructive(UNSWIZZLE_DATA_BUFFER_INITIAL_CAPACITY);

    // Make sure the first index is reserved for the null resources
    // This way the null resource becomes a compile time constant
    void(slot_images.insert(NullImageParams{}));
    void(slot_image_views.insert(runtime, NullImageViewParams{}));
    void(slot_samplers.insert(runtime, sampler_descriptor));

    if constexpr (HAS_DEVICE_MEMORY_INFO) {
        const s64 device_local_memory = static_cast<s64>(runtime.GetDeviceLocalMemory());
        const s64 min_spacing_expected = device_local_memory - 1_GiB;
        const s64 min_spacing_critical = device_local_memory - 512_MiB;
        const s64 mem_threshold = (std::min)(device_local_memory, TARGET_THRESHOLD);
        const s64 min_vacancy_expected = (6 * mem_threshold) / 10;
        const s64 min_vacancy_critical = (2 * mem_threshold) / 10;
        expected_memory = static_cast<u64>(
            (std::max)((std::min)(device_local_memory - min_vacancy_expected, min_spacing_expected),
                     DEFAULT_EXPECTED_MEMORY));
        critical_memory = static_cast<u64>(
            (std::max)((std::min)(device_local_memory - min_vacancy_critical, min_spacing_critical),
                     DEFAULT_CRITICAL_MEMORY));
        minimum_memory = static_cast<u64>((device_local_memory - mem_threshold) / 2);
    } else {
        expected_memory = DEFAULT_EXPECTED_MEMORY + 512_MiB;
        critical_memory = DEFAULT_CRITICAL_MEMORY + 1_GiB;
        minimum_memory = 0;
    }
    ApplyThresholdOverrides();

    const bool gpu_unswizzle_enabled = Settings::values.gpu_unswizzle_enabled.GetValue();

    if (gpu_unswizzle_enabled) {
        switch (Settings::values.gpu_unswizzle_texture_size.GetValue()) {
            case Settings::GpuUnswizzleSize::VerySmall:    gpu_unswizzle_maxsize = 16_MiB; break;
            case Settings::GpuUnswizzleSize::Small:        gpu_unswizzle_maxsize = 32_MiB; break;
            case Settings::GpuUnswizzleSize::Normal:       gpu_unswizzle_maxsize = 128_MiB; break;
            case Settings::GpuUnswizzleSize::Large:        gpu_unswizzle_maxsize = 256_MiB; break;
            case Settings::GpuUnswizzleSize::VeryLarge:    gpu_unswizzle_maxsize = 512_MiB; break;
            default:                                       gpu_unswizzle_maxsize = 128_MiB; break;
        }

        switch (Settings::values.gpu_unswizzle_stream_size.GetValue()) {
            case Settings::GpuUnswizzle::VeryLow: swizzle_chunk_size = 4_MiB; break;
            case Settings::GpuUnswizzle::Low:     swizzle_chunk_size = 8_MiB; break;
            case Settings::GpuUnswizzle::Normal:  swizzle_chunk_size = 16_MiB; break;
            case Settings::GpuUnswizzle::Medium:  swizzle_chunk_size = 32_MiB; break;
            case Settings::GpuUnswizzle::High:    swizzle_chunk_size = 64_MiB; break;
            default:                              swizzle_chunk_size = 16_MiB;
        }

        switch (Settings::values.gpu_unswizzle_chunk_size.GetValue()) {
            case Settings::GpuUnswizzleChunk::VeryLow: swizzle_slices_per_batch = 32; break;
            case Settings::GpuUnswizzleChunk::Low:     swizzle_slices_per_batch = 64; break;
            case Settings::GpuUnswizzleChunk::Normal:  swizzle_slices_per_batch = 128; break;
            case Settings::GpuUnswizzleChunk::Medium:  swizzle_slices_per_batch = 256; break;
            case Settings::GpuUnswizzleChunk::High:    swizzle_slices_per_batch = 512; break;
            default:                                   swizzle_slices_per_batch = 128;
        }
    } else {
        gpu_unswizzle_maxsize = 0;
        swizzle_chunk_size = 0;
        swizzle_slices_per_batch = 0;
    }
}

template <class P>
void TextureCache<P>::RunGarbageCollector() {
    bool high_priority_mode = false;
    bool aggressive_mode = false;
    u64 ticks_to_destroy = 0;
    // Deletions that first download the image (a full GPU wait each), and the others.
    size_t num_downloads = 0;
    size_t num_deletes = 0;
    const auto Configure = [&](bool allow_aggressive) {
        high_priority_mode = total_used_memory >= expected_memory;
        aggressive_mode = allow_aggressive && total_used_memory >= critical_memory;
        ticks_to_destroy = aggressive_mode ? 10ULL : high_priority_mode ? 25ULL : 50ULL;
        // EDEN_NX2_TC_MIN_AGE=<frames>: never evict images used more recently (thrash tests).
        static const u64 min_age = [] {
            const char* value = std::getenv("EDEN_NX2_TC_MIN_AGE");
            return value != nullptr ? std::strtoull(value, nullptr, 10) : 0ULL;
        }();
        ticks_to_destroy = (std::max)(ticks_to_destroy, min_age);
        num_downloads = aggressive_mode ? 40 : (high_priority_mode ? 20 : 10);
        num_deletes = 128;
    };
    // Draws may have only stamped the images they used (LruStamp).
    const bool lru_verify = TexPrepVerify();
    // An image the walk keeps costs neither budget: only the walk's own bound (below) limits how
    // many it passes. Before, every visit counted against 10 a frame and the walk began at the
    // head each time: a few kept images there (GPU-written ones wait for the "expected"
    // threshold) stopped all collection behind them (2026-12-03: an OoT session grew to 46 GB
    // with "collector 0" in nearly every 600-frame window).
    const auto Keep = [] {
        if (Nx2Perf::DrawPrepStats()) {
            Nx2Perf::Add(Nx2Perf::Counter::GcVisitKept);
        }
        return false;
    };
    const auto Cleanup = [this, &num_downloads, &num_deletes, &high_priority_mode,
                          &aggressive_mode, &ticks_to_destroy, lru_verify, &Keep](ImageId image_id) {
        auto& image = slot_images[image_id];
        if (lru_verify) [[unlikely]] {
            // EDEN_NX2_TEXPREP_VERIFY: no image used within ticks_to_destroy gets here.
            const u64 age = frame_tick - LruStamp(image);
            TexPrepVerifyResult(age >= ticks_to_destroy, "lru_evict", image.gpu_addr, age);
        }
        if (True(image.flags & ImageFlagBits::IsDecoding)) {
            return Keep();
        }
        // An older live alias would keep stale contents with no newer source left (one only
        // bound null in light tables stays resident unprepared, EDEN_NX2_LT_REJECT_EARLY): it is
        // brought up to date from this image first, as its next prepare would have (below). An
        // unwritten sparse one has nothing to keep. Where that sync cannot be done safely (the
        // alias decodes or has no memory; a source the sync would pick is CPU-written, decoding
        // or has no memory), this image is kept for a later pass instead. (An array with memory
        // by layer or tile counts as "no memory" here, Image's constructor: the collector never
        // copies into one, so neither into one whose refresh is incomplete,
        // SynchronizeUsedAliases.)
        const auto stale_alias = [&](const AliasedImage& alias) {
            const Image& survivor = slot_images[alias.id];
            return survivor.modification_tick < image.modification_tick &&
                   False(survivor.flags & (ImageFlagBits::UnwrittenSparse | ImageFlagBits::Remapped));
        };
        const auto sync_unsafe = [&](const AliasedImage& alias) {
            const Image& survivor = slot_images[alias.id];
            if (True(survivor.flags & (ImageFlagBits::IsDecoding | ImageFlagBits::Unbacked))) {
                return true;
            }
            return std::ranges::any_of(survivor.aliased_images, [&](const AliasedImage& source) {
                const Image& from = slot_images[source.id];
                return survivor.modification_tick < from.modification_tick &&
                       True(from.flags & (ImageFlagBits::CpuModified | ImageFlagBits::IsDecoding |
                                          ImageFlagBits::Unbacked));
            });
        };
        if (std::ranges::any_of(image.aliased_images, [&](const AliasedImage& alias) {
                return stale_alias(alias) && sync_unsafe(alias);
            })) [[unlikely]] {
            return Keep();
        }
        // A GPU-written image with CPU-written pages still to upload: the rest of it exists only
        // on the host, and neither a download (it would write old bytes over the guest's pages)
        // nor a delete keeps both. It stays until its next use merges them.
        if (True(image.flags & ImageFlagBits::GpuModified) &&
            True(image.flags & ImageFlagBits::CpuModified) &&
            (!image.partial_dirty_pages.empty() || !image.partial_remapped.empty())) [[unlikely]] {
            return Keep();
        }
        // A GPU-written image is written back before it goes, unless newer GPU writes replaced
        // its contents (ContentsSuperseded). The BadOverlap flag decided this before: it is set
        // on both sides of an overlap and stays, so the newest writer of a range was dropped
        // with its data too, and one overlapped only within its padding as well.
        const bool downloadable = IsDownloadable(image);
        const bool superseded = downloadable && ContentsSuperseded(image);
        const bool must_download = downloadable && !superseded;
        if ((!aggressive_mode && True(image.flags & ImageFlagBits::CostlyLoad)) || (!high_priority_mode && must_download)) {
            return Keep();
        }
        // With room left (below "expected"), an image that could be loaded again stays until it
        // was idle for IdleFrames: at the mode's 50 frames a camera turn dropped the textures
        // behind the player and uploaded them again as it came round (the collector was stalled
        // while that age was in the code, see Keep). Superseded images are garbage at once.
        // A Recurring one is superseded each time the game uses another of its placements and
        // comes back to this one: it stays like an image that could be loaded again.
        if (!high_priority_mode &&
            (!superseded || True(image.flags & ImageFlagBits::Recurring)) &&
            frame_tick - LruStamp(image) < IdleFrames) {
            return Keep();
        }
        if (must_download) {
            if (num_downloads == 0) {
                return Keep(); // the walk goes on for images that need none
            }
            // Write-backs go oldest first where GPU-written images share guest bytes: an older
            // one written back after a newer one would put its bytes over the newer one's.
            // (ContentsSuperseded settles the order only where the newer write is proven; an
            // image bound for writing later may or may not have been written.) The oldest
            // unresolved one in this image's chain goes first and stays, now clean; this image
            // waits for a later pass.
            ImageId first_id = image_id;
            for (u32 depth = 0;; ++depth) {
                const ImageBase& current = slot_images[first_id];
                ImageId older_id{};
                for (const ImageId overlap_id : current.overlapping_images) {
                    const ImageBase& overlap = slot_images[overlap_id];
                    if (overlap.modification_tick < current.modification_tick &&
                        IsDownloadable(overlap) && !ContentsSuperseded(overlap) &&
                        (!older_id ||
                         overlap.modification_tick < slot_images[older_id].modification_tick)) {
                        older_id = overlap_id;
                    }
                }
                if (!older_id) {
                    break;
                }
                if (depth == 8) {
                    return Keep();
                }
                first_id = older_id;
            }
            --num_downloads;
            Image& first = slot_images[first_id];
            auto map = runtime.DownloadStagingBuffer(first.unswizzled_size_bytes);
            const auto copies = FullDownloadCopies(first.info);
            const auto ticket = CohDir::CaptureTicket(CohDir::Path::Collector,
                reinterpret_cast<u64>(first.Handle()), first.cpu_addr, first.cpu_addr + first.guest_size_bytes);
            first.DownloadMemory(map, copies);
            if (!runtime.Finish()) [[unlikely]] {
                return Keep();
            }
            Common::MemCensus::Add(Common::MemCensus::Gauge::GcWritebacks, 1);
            Common::MemCensus::Add(Common::MemCensus::Gauge::GcWritebackBytes,
                                   first.guest_size_bytes);
            Tegra::t_nx2_sparse_write_dropped = false;
            const bool written = WriteBackImage(first, copies, map.mapped_span, ticket);
            if (std::exchange(Tegra::t_nx2_sparse_write_dropped, false)) [[unlikely]] {
                // Part of the write-back hit a Switch 2 sparse block left unbacked (the guest page
                // table lock stayed taken past the bound): the image holds the only copy, keep it
                // for a later pass.
                Nx2Perf::Add(Nx2Perf::Counter::GcSparseKept);
                return false;
            }
            if (written && False(first.flags & ImageFlagBits::Sparse)) {
                NoteWrittenBack(first.cpu_addr, first.guest_size_bytes);
            }
            if (CohDir::settle && !written) {
                return Keep(); // no deletion or whole-image credit on a filtered write-back
            }
            if (first_id != image_id) {
                KeepSupersession(first);
                first.flags &= ~ImageFlagBits::GpuModified; // as DownloadMemory leaves an image
                ++gc_ordered_writebacks;
                return Keep();
            }
            ++gc_download_deletes;
        } else {
            if (num_deletes == 0) {
                return true;
            }
            --num_deletes;
        }
        for (const AliasedImage& alias : image.aliased_images) {
            if (stale_alias(alias)) {
                SynchronizeAliases(alias.id);
                Nx2Perf::Add(Nx2Perf::Counter::GcAliasSyncs);
            }
        }
        if (superseded) {
            ++gc_superseded;
            NoteEvicted(image);
        }
        if (!must_download && GuestIsStale(image)) {
            NoteGpuDropped(image);
        }
        if (True(image.flags & ImageFlagBits::Tracked)) {
            UntrackImage(image, image_id);
        }
        ++(True(image.flags & ImageFlagBits::CostlyLoad) ? gc_costly_deletes : gc_deletes);
        UnregisterImage(image_id);
        churn_reason = ChurnGc;
        DeleteImage(image_id, image.scale_tick > frame_tick + 5);
        if (aggressive_mode && total_used_memory < critical_memory) {
            num_downloads >>= 2;
            aggressive_mode = false;
        } else if (high_priority_mode && total_used_memory < expected_memory) {
            num_downloads >>= 1;
            high_priority_mode = false;
        }
        return false;
    };
    const auto walk = [&] {
        // At most 512 items relinked or visited per walk, so a frame after a long pause does
        // not relink every recently used image at once. It goes on where the last frame's
        // stopped (kept images are passed once per round, not every frame); one that reached
        // the fresh images starts at the head again.
        const auto result = lru_cache.ForEachItemBelowLazy(
            frame_tick - ticks_to_destroy, 512,
            [this](ImageId image_id) { return LruStamp(slot_images[image_id]); }, Cleanup, true);
        if (Nx2Perf::DrawPrepStats()) {
            Nx2Perf::Add(Nx2Perf::Counter::LruLazyRelinks, result.relinks);
            Nx2Perf::Add(Nx2Perf::Counter::LruWalkStopFresh, result.stop_fresh ? 1 : 0);
            Nx2Perf::Add(Nx2Perf::Counter::LruWalkStopBudget, result.stop_budget ? 1 : 0);
        }
    };
    // One walk: at "critical" the aggressive one, which takes all the other would (a second
    // walk from the head lost the cursor, and with it the way past kept images).
    Configure(total_used_memory >= critical_memory);
    // (memcensus: the mode of this frame's walk, counted without a branch.)
    Common::MemCensus::Add(
        static_cast<Common::MemCensus::Gauge>(
            static_cast<u32>(Common::MemCensus::Gauge::GcFramesNormal) +
            static_cast<u32>(high_priority_mode) + static_cast<u32>(aggressive_mode)),
        1);
    walk();
}

template <class P>
void TextureCache<P>::ApplyThresholdOverrides(bool log) {
    // EDEN_NX2_TC_EXPECTED_MIB / EDEN_NX2_TC_CRITICAL_MIB override the collector's thresholds.
    for (const auto& [name, target] : {std::pair{"EDEN_NX2_TC_EXPECTED_MIB", &expected_memory},
                                       std::pair{"EDEN_NX2_TC_CRITICAL_MIB", &critical_memory}}) {
        if (const char* value = std::getenv(name)) {
            *target = std::strtoull(value, nullptr, 10) << 20;
        }
    }
    if (log) {
        LOG_INFO(HW_GPU, "Texture cache thresholds: expected {} MiB, critical {} MiB, minimum {} MiB",
                 expected_memory >> 20, critical_memory >> 20, minimum_memory >> 20);
    }
}

template <class P>
void TextureCache<P>::MemCensusTick() noexcept {
    namespace MC = Common::MemCensus;
    const int level = MC::Level();
    if (level <= 0) {
        return;
    }
    using Clock = std::chrono::steady_clock;
    const Clock::time_point now = Clock::now();
    const u64 frame = ++census_frames;
    MC::Set(MC::Gauge::CensusFrame, frame);
    if (frame == 1) {
        census_start = now;
    }
    if (level >= 2 && frame % 60 == 0 && frame % 600 != 0) { // 600: the detail job's frame
        MemCensusTiles(frame);
    }
    // Triggers, first match: boot (first tick), periodic (600 frames), early (every 250 ms in the
    // first 15 s), event (an image >= 64 MiB or a sparse bind; at most every 100 ms), peak
    // (footprint or driver usage 512 MiB past the last line; checked every 30 frames).
    const char* trigger = nullptr;
    bool event_bind = false;
    const u64 event_bytes = MC::TakeEvent(event_bind);
    if (frame == 1) {
        trigger = "boot";
    } else if (frame % 600 == 0) {
        trigger = "periodic";
    } else if (now - census_start < std::chrono::seconds{15} &&
               now - census_last >= std::chrono::milliseconds{250}) {
        trigger = "early";
    } else if (MC::Get(MC::Gauge::StagingBytes) >= census_staging_logged + (u64{256} << 20)) {
        trigger = "staging"; // the staging pool grew 256 MiB since the last line
    } else if (event_bytes != 0 && now - census_last >= std::chrono::milliseconds{100}) {
        trigger = "event";
    } else if (frame % 30 == 0) {
        constexpr u64 PeakStep = u64{512} << 20;
        if (MC::PhysFootprint() >= census_phys_logged + PeakStep ||
            total_used_memory >= census_metal_logged + PeakStep) {
            trigger = "peak";
        }
    }
    if (trigger == nullptr) {
        return;
    }
    census_last = now;
    census_staging_logged = MC::Get(MC::Gauge::StagingBytes);
    census_phys_logged = (std::max)(census_phys_logged, MC::PhysFootprint());
    census_metal_logged = (std::max)(census_metal_logged, total_used_memory);
    try {
        // The frame thread only copies what the line needs (one small record per image and
        // the counters); the census worker sums, reads the host and the driver and logs.
        // Level 2, first and periodic lines also queue the guest census (`memcensus_guest`).
        const bool detail = level >= 2 && (frame == 1 || frame % 600 == 0);
        struct CensusImage {
            u64 bytes;
            u64 age;
            u32 side;
            s32 levels;
            u8 kind; // 0 backed, 1 unbacked, 2 SparseLayers
            bool written;
            bool compressed;
            u32 sparse_layers;
            bool trimmed;  ///< Top levels left out for the memory profile
            bool by_tile;  ///< SparseLayers with memory by tile
            u64 unmapped;  ///< By tile: bound bytes the game has unmapped since
            u64 saved;     ///< Trimmed texture: the bytes left out
            u64 alias_tiles, alias_slots, alias_saved; ///< By tile: sharing (SparseTileCounts)
            u8 skip;       ///< TrimSkipReason of a large sampled texture with all its levels
        };
        std::vector<CensusImage> snapshot;
        snapshot.reserve(slot_images.size());
        std::vector<std::pair<u64, u64>> image_ranges; // (device address, guest size)
        for (const auto [image_id, image] : slot_images) {
            CensusImage item{};
            item.age = frame_tick - LruStamp(*image);
            // The GPU page table is read here, on its own thread (the worker would race its
            // updates): the image's first device address; the worker takes the image as
            // contiguous in device memory from there (approximate for scattered mappings).
            if (detail && image->guest_size_bytes != 0 && gpu_memory != nullptr) {
                if (const auto daddr = gpu_memory->GpuToCpuAddress(image->gpu_addr)) {
                    image_ranges.emplace_back(*daddr, image->guest_size_bytes);
                }
            }
            if (True(image->flags & ImageFlagBits::SparseLayers)) {
                item.kind = 2;
                if constexpr (requires { &Image::BindLayers; }) {
                    item.sparse_layers = static_cast<u32>(image->SparseBoundLayers());
                    item.bytes = image->SparseBoundBytes();
                    item.trimmed = True(image->flags & ImageFlagBits::TrimmedLevels);
                }
                if constexpr (requires { image->SparseTileCounts(); }) {
                    if (image->UsesSparseTiles()) {
                        std::tie(item.alias_tiles, item.alias_slots) = image->SparseTileCounts();
                        item.alias_saved = image->SparseAliasSavedBytes();
                    }
                }
                if constexpr (requires { image->UsesSparseTiles(); }) {
                    item.by_tile = image->UsesSparseTiles();
                    item.unmapped = image->SparseUnmappedBytes();
                    if (item.by_tile) { // the layers that have any memory
                        item.sparse_layers = static_cast<u32>(image->SparseTileLayers());
                    }
                }
            } else if (True(image->flags & ImageFlagBits::Unbacked)) {
                item.kind = 1;
            } else {
                item.bytes = GetScaledImageSizeBytes(*image);
                if (image->host_level_offset != 0 &&
                    False(image->flags &
                          (ImageFlagBits::AcceleratedUpload | ImageFlagBits::Converted))) {
                    // Trimmed for the memory profile: the levels the host keeps.
                    const u64 kept = (std::min<u64>)(
                        item.bytes, CalculateUnswizzledSizeBytes(
                                        image->info, static_cast<s32>(image->host_level_offset)));
                    item.trimmed = true;
                    item.saved = item.bytes - kept;
                    item.bytes = kept;
                }
                item.written = True(image->flags & ImageFlagBits::GpuModified);
                item.side = (std::max)(image->info.size.width, image->info.size.height);
                item.skip = 0xff;
                if constexpr (requires { runtime.TrimSkipReason(image->info, image->gpu_addr); }) {
                    if (!item.trimmed && !item.written &&
                        item.side > Common::MemProfile::Get().sampled_trim_min_side) {
                        item.skip = runtime.TrimSkipReason(image->info, image->gpu_addr);
                    }
                }
                item.levels = image->info.resources.levels;
                item.compressed = VideoCore::Surface::IsPixelFormatASTC(image->info.format) ||
                                  VideoCore::Surface::IsPixelFormatBCn(image->info.format);
            }
            snapshot.push_back(item);
        }
        struct Counters {
            u64 tc_used, expected, critical, layer_staging, layer_staging_peak, created, deleted,
                collected, uploaded, uploaded_bytes;
            // Memory profile (windowed values are reset by the frame thread: copied here).
            u64 untrimmed_replacements, untrimmed_texture_replacements, tile_uploads, tile_upload_bytes, tile_unbound_bytes,
                staging_budget, staging_deferrals, tile_remaps_held, tile_shared_upload_bytes;
        };
        const Counters counters{total_used_memory,
                                expected_memory,
                                critical_memory,
                                MC::Get(MC::Gauge::StagingInFlight),
                                MC::Get(MC::Gauge::StagingInFlightPeak),
                                images_created,
                                images_deleted,
                                gc_deletes + gc_costly_deletes,
                                images_uploaded,
                                uploaded_bytes,
                                untrimmed_replacements,
                                untrimmed_texture_replacements,
                                tile_uploads,
                                tile_upload_bytes,
                                tile_unbound_bytes,
                                StagingBudget(),
                                staging_deferrals,
                                tile_remaps_held,
                                tile_shared_upload_bytes};
        // VMA is externally synchronized (vulkan_device.cpp): read it here, on the thread that
        // allocates, never on the worker. Per memory type (blocks vs allocations) on detail lines.
        u64 metal_alloc = 0, heap_budget = 0, vma_blocks = 0, vma_alloc = 0, heap_size = 0;
        std::string vma_types;
        if constexpr (requires {
                          runtime.ReadMemCensusHeaps(metal_alloc, heap_budget, vma_blocks, vma_alloc,
                                                     heap_size);
                      }) {
            runtime.ReadMemCensusHeaps(metal_alloc, heap_budget, vma_blocks, vma_alloc, heap_size);
        }
        if constexpr (requires { runtime.ReadMemCensusVmaTypes(); }) {
            if (detail) {
                vma_types = runtime.ReadMemCensusVmaTypes();
            }
        }
        const s64 since_start =
            std::chrono::duration_cast<std::chrono::milliseconds>(now - census_start).count();
        const s64 frame_cost =
            std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - now).count();
        MC::PostDetail([trigger, frame, since_start, frame_cost, event_bytes, event_bind, counters,
                        metal_alloc, heap_budget, vma_blocks, vma_alloc, heap_size,
                        vma_types = std::move(vma_types),
                        state = census_state, snapshot = std::move(snapshot)] {
            const auto start = std::chrono::steady_clock::now();
            const MC::HostStats host = MC::ReadHost(false);
            u64 images = 0, rt_bytes = 0, sampled_bytes = 0, unbacked = 0;
            u64 arrays = 0, array_layers = 0, array_bytes = 0;
            u64 arrays_trimmed = 0, arrays_by_tile = 0, arrays_unmapped = 0;
            u64 alias_tiles = 0, alias_slots = 0, alias_saved = 0;
            u64 textures_trimmed = 0, textures_trimmed_saved = 0;
            // Of them, those of 2048 texels a side or less (trimmed only with a lower floor)
            u64 textures_trimmed_small = 0, textures_trimmed_small_saved = 0;
            std::array<u64, 7> big_whole{}; // by TrimSkipReason
            std::array<u64, 4> age_bytes{};
            // Backed images other than SparseLayers: [gpu-written][max side <=512,1024,2048,
            // more][levels 1,2,3+][block-compressed] in bytes.
            std::array<u64, 2 * 4 * 3 * 2> hist{};
            for (const CensusImage& item : snapshot) {
                ++images;
                if (item.kind == 2) {
                    ++arrays;
                    array_layers += item.sparse_layers;
                    array_bytes += item.bytes;
                    arrays_trimmed += item.trimmed ? 1 : 0;
                    arrays_by_tile += item.by_tile ? 1 : 0;
                    arrays_unmapped += item.unmapped;
                    alias_tiles += item.alias_tiles;
                    alias_slots += item.alias_slots;
                    alias_saved += item.alias_saved;
                } else if (item.kind == 1) {
                    ++unbacked;
                } else {
                    textures_trimmed += item.trimmed ? 1 : 0;
                    textures_trimmed_saved += item.saved;
                    if (item.trimmed && item.side <= 2048) {
                        ++textures_trimmed_small;
                        textures_trimmed_small_saved += item.saved;
                    }
                    if (item.skip < big_whole.size()) {
                        big_whole[item.skip] += item.bytes;
                    }
                    (item.written ? rt_bytes : sampled_bytes) += item.bytes;
                    const size_t side_bucket =
                        item.side <= 512 ? 0 : item.side <= 1024 ? 1 : item.side <= 2048 ? 2 : 3;
                    const size_t level_bucket = item.levels <= 1 ? 0 : item.levels == 2 ? 1 : 2;
                    hist[((size_t{item.written} * 4 + side_bucket) * 3 + level_bucket) * 2 +
                         size_t{item.compressed}] += item.bytes;
                }
                age_bytes[item.age < 10 ? 0 : item.age < 25 ? 1 : item.age < 50 ? 2 : 3] +=
                    item.bytes;
            }
            state->metal_alloc_peak = (std::max)(state->metal_alloc_peak, metal_alloc);
            const auto mib = [](u64 bytes) { return bytes >> 20; };
            const auto g = [](MC::Gauge gauge) { return MC::Get(gauge); };
            using G = MC::Gauge;
            // Separate measures, never summed: metal_alloc_mib = the driver's raw usage (KosmicKrisp:
            // Metal currentAllocatedSize); tc_used_mib = the texture cache's figure (driver usage
            // net of VMA's unused block space); vma_blocks_mib / vma_alloc_mib = VMA's blocks and
            // the allocations in them.
            std::string line = fmt::format(
                "memcensus {{\"trigger\":\"{}\",\"frame\":{},\"ms\":{},\"profile\":\"{}\","
                "\"host_ram_mib\":{},\"phys_mib\":{},\"phys_peak_mib\":{},\"internal_mib\":{},"
                "\"compressed_mib\":{},\"gfx_footprint_mib\":{},\"gfx_footprint_compressed_mib\":{},"
                "\"malloc_mib\":{},"
                "\"metal_alloc_mib\":{},\"metal_alloc_peak_mib\":{},\"tc_used_mib\":{},"
                "\"heap_size_mib\":{},\"heap_budget_mib\":{},\"vma_blocks_mib\":{},\"vma_alloc_mib\":{},"
                "\"vma_unused_mib\":{},\"expected_mib\":{},"
                "\"critical_mib\":{},\"images\":{},\"unbacked\":{},\"img_rt_mib\":{},"
                "\"img_sampled_mib\":{},\"arrays\":{},\"array_layers\":{},\"arrays_bound_mib\":{},"
                "\"tiles_mapped_mib\":{},\"gpu_only_tiles_mib\":{},\"age_lt10_mib\":{},"
                "\"age_lt25_mib\":{},\"age_lt50_mib\":{},\"age_ge50_mib\":{},\"buf_cache_mib\":{},"
                "\"buf_cache_n\":{},\"layer_staging_mib\":{},\"layer_staging_tick_peak_mib\":{},"
                "\"staging_pool_mib\":{},\"staging_big_n\":{},\"staging_big_mib\":{},"
                "\"staging_big_peak_n\":{},\"spill_req\":{},\"spill_full_req\":{},\"spill_req_mib\":{},"
                "\"direct_live_mib\":{},\"direct_sticky_mib\":{},\"gfx_pipelines\":{},"
                "\"compute_pipelines\":{},\"pipeline_info_mib\":{},\"clear_granules\":{},"
                "\"clear_mib\":{},\"vec_decommits\":{},\"vec_decommit_mib\":{},\"sparse_binds\":{},"
                "\"event_mib\":{},\"event_bind\":{},\"created\":{},\"deleted\":{},\"collected\":{},"
                "\"uploaded\":{},\"uploaded_mib\":{}",
                trigger, frame,
                since_start, Common::MemProfile::Name(),
                mib(host.host_ram), mib(host.phys_footprint), mib(host.phys_footprint_peak),
                mib(host.internal), mib(host.compressed), mib(host.graphics_footprint),
                mib(host.graphics_footprint_compressed),
                mib(host.malloc_in_use), mib(metal_alloc), mib(state->metal_alloc_peak),
                mib(counters.tc_used), mib(heap_size), mib(heap_budget), mib(vma_blocks), mib(vma_alloc),
                mib(vma_blocks > vma_alloc ? vma_blocks - vma_alloc : 0),
                mib(counters.expected), mib(counters.critical), images, unbacked, mib(rt_bytes),
                mib(sampled_bytes), arrays, array_layers, mib(array_bytes), mib(g(G::TileBytes)),
                mib(g(G::GpuOnlyTileBytes)), mib(age_bytes[0]), mib(age_bytes[1]), mib(age_bytes[2]),
                mib(age_bytes[3]), mib(g(G::BufferCacheBytes)), g(G::BufferCacheCount),
                mib(counters.layer_staging), mib(counters.layer_staging_peak), mib(g(G::StagingBytes)),
                g(G::StagingBigCount), mib(g(G::StagingBigBytes)), g(G::StagingBigPeak),
                g(G::SpillRequests), g(G::SpillFullRequests), mib(g(G::SpillBytes)),
                mib(g(G::DirectLiveBytes)), mib(g(G::DirectStickyBytes)), g(G::GraphicsPipelines),
                g(G::ComputePipelines), mib(g(G::PipelineInfoBytes)), g(G::ClearGranules),
                mib(g(G::ClearBytes)), g(G::VectorDecommits), mib(g(G::VectorDecommitBytes)),
                g(G::SparseBinds), mib(event_bytes), event_bind ? 1 : 0, counters.created,
                counters.deleted, counters.collected, counters.uploaded, mib(counters.uploaded_bytes));
            // The application page table's committed entry storage (guest unmaps no longer
            // decommit it).
            line += fmt::format(",\"pt_committed_kib\":{}",
                                g(G::PageTableCommittedBytes) >> 10);
            // Memory profile: the sparse array trim depth, the arrays held trimmed and the
            // trimmed images replaced whole so far (a use other than sampling).
            line += fmt::format(",\"array_trim\":{},\"arrays_trimmed\":{},"
                                "\"untrimmed_replacements\":{},\"texture_trim\":{},"
                                "\"textures_trimmed\":{},\"textures_trimmed_saved_mib\":{},"
                                "\"trim_min_side\":{},\"texture_replacements\":{},"
                                "\"textures_trimmed_small\":{},"
                                "\"textures_trimmed_small_saved_mib\":{}",
                                Common::MemProfile::Get().sparse_array_trim, arrays_trimmed,
                                counters.untrimmed_replacements,
                                Common::MemProfile::Get().sampled_trim, textures_trimmed,
                                mib(textures_trimmed_saved),
                                Common::MemProfile::Get().sampled_trim_min_side,
                                counters.untrimmed_texture_replacements, textures_trimmed_small,
                                mib(textures_trimmed_small_saved));
            // Sampled textures over 2048 texels a side that keep all their levels, by the rule
            // that keeps them whole (TrimSkipReason; "eligible": none, the Low profile would
            // trim them).
            line += fmt::format(",\"big_whole_mib\":{{\"eligible\":{},\"shape\":{},\"format\":{},"
                                "\"scaled\":{},\"sparse_region\":{},\"kept_address\":{},"
                                "\"under_4096\":{}}}",
                                mib(big_whole[0]), mib(big_whole[1]), mib(big_whole[2]),
                                mib(big_whole[3]), mib(big_whole[4]), mib(big_whole[5]),
                                mib(big_whole[6]));
            // Arrays with memory by tile: how many, the bound bytes the game has unmapped
            // since, tile upload batches and their guest bytes (since the last 600-frame log),
            // unbound so far. Their binds (this run): tile runs and tails bound or unbound, the
            // most in one vkQueueBindSparse, and the submit thread's time in those calls.
            line += fmt::format(",\"arrays_by_tile\":{},\"arrays_unmapped_mib\":{},"
                                "\"tile_uploads\":{},\"tile_upload_mib\":{},"
                                "\"tile_unbound_mib\":{},\"sparse_bind_ops\":{},"
                                "\"sparse_bind_max_ops\":{},\"sparse_bind_us\":{},"
                                "\"sparse_bind_max_us\":{}",
                                arrays_by_tile, mib(arrays_unmapped), counters.tile_uploads,
                                mib(counters.tile_upload_bytes), mib(counters.tile_unbound_bytes),
                                g(G::SparseBindOps), g(G::SparseBindMaxOps),
                                g(G::SparseBindNs) / 1000, g(G::SparseBindMaxNs) / 1000);
            // Tiles with memory and the heap slots they take (fewer where tiles that show the
            // same game memory share, EDEN_NX2_SPARSE_ALIAS), and what the sharing saves.
            // (tile_remaps_held: refreshes, this run, in which tiles had to wait for the slot
            // of the memory the game mapped anew. tile_upload_shared_mib: guest bytes, this
            // run, not uploaded because another tile due in the same refresh uploaded them.)
            // (alias_syncs_held: uses of an array that put its alias copies off because its
            // refresh was incomplete. tile_held_moves: held tiles a whole-layer bind moved to a
            // slot of their own. gpu_writes_held_layers: layers with memory a direct GPU write
            // went into while the array's refresh was incomplete. All this run.)
            line += fmt::format(",\"tile_tiles\":{},\"tile_slots\":{},\"tile_shared_mib\":{},"
                                "\"tile_remaps_held\":{},\"tile_upload_shared_mib\":{},"
                                "\"alias_syncs_held\":{},"
                                "\"tile_held_moves\":{},\"gpu_writes_held_layers\":{}",
                                alias_tiles, alias_slots, mib(alias_saved),
                                counters.tile_remaps_held,
                                mib(counters.tile_shared_upload_bytes), g(G::AliasSyncsHeld),
                                g(G::TileHeldMoves),
                                g(G::GpuWritesHeldLayers));
            // Staging budget (all staging the stream buffer does not serve; layer_staging_mib
            // and layer_staging_tick_peak_mib above are staging in flight and its 600-frame
            // peak).
            line += fmt::format(",\"staging_budget_mib\":{},\"staging_waits\":{},"
                                "\"staging_flushes\":{},\"staging_retries\":{},"
                                "\"staging_deferrals\":{},\"staging_over_budget\":{}",
                                mib(counters.staging_budget), g(G::StagingWaits),
                                g(G::StagingFlushes), g(G::StagingRetries),
                                counters.staging_deferrals, g(G::StagingOverBudget));
            line += fmt::format(",\"pressure_level\":{},\"pressure_events\":{}",
                                static_cast<u32>(Common::MemoryPressure::Current()),
                                Common::MemoryPressure::Events());
            // The collector, this run: frames its walk ran with room left / at or over
            // "expected" (GPU-written images are written back) / at or over "critical", and
            // the GPU-written images it copied into guest memory before deleting them.
            line += fmt::format(",\"gc_frames\":[{},{},{}],\"gc_writebacks\":{},"
                                "\"gc_writeback_mib\":{}",
                                g(G::GcFramesNormal), g(G::GcFramesHigh),
                                g(G::GcFramesAggressive), g(G::GcWritebacks),
                                mib(g(G::GcWritebackBytes)));
            // Texture histogram (backed images other than SparseLayers): "<r|s><side>_l<levels>_<bc|un>"
            // = MiB, non-zero cells only; r = GPU-written, side 512/1024/2048/4096 (= more).
            line += ",\"hist\":{";
            bool first_cell = true;
            for (size_t cell = 0; cell < hist.size(); ++cell) {
                if (hist[cell] < (u64{1} << 20)) {
                    continue;
                }
                static constexpr std::array<const char*, 4> Sides{"512", "1024", "2048", "4096"};
                static constexpr std::array<const char*, 3> Levels{"1", "2", "3"};
                line += fmt::format("{}\"{}{}_l{}_{}\":{}", first_cell ? "" : ",",
                                    cell / 24 != 0 ? 'r' : 's', Sides[(cell / 6) % 4],
                                    Levels[(cell / 2) % 3], cell % 2 != 0 ? "bc" : "un",
                                    mib(hist[cell]));
                first_cell = false;
            }
            line += '}';
            if (!vma_types.empty()) {
                line += ",\"vma_types\":" + vma_types;
            }
            line += fmt::format(",\"cost_us\":{},\"worker_us\":{}}}", frame_cost,
                                std::chrono::duration_cast<std::chrono::microseconds>(
                                    std::chrono::steady_clock::now() - start)
                                    .count());
            LOG_INFO(HW_GPU, "{}", line);
        });
        if (detail) {
            auto& device = device_memory;
            constexpr u64 device_as_limit = u64{1} << std::remove_reference_t<decltype(device)>::AS_BITS;
            MC::PostDetail([frame, &device, ranges = std::move(image_ranges)] {
                const auto start = std::chrono::steady_clock::now();
                MC::GuestMap guest_map;
                const MC::HostStats host = MC::ReadHost(true, &guest_map);
                // Guest memory under live images: distinct host pages by pool (application,
                // applet, system, graphics server = emulator-backed GPU-only, other) and the
                // resident part; pages with no translation or outside the backing.
                std::array<u64, MC::NumPools + 1> img_guest{}, img_guest_resident{};
                u64 img_guest_unmapped = 0;
                if (!guest_map.incore.empty()) {
                    std::vector<u8> seen(guest_map.incore.size(), 0);
                    const u64 page = guest_map.page;
                    for (const auto& [address, size] : ranges) {
                        for (u64 at = address & ~(page - 1); at < address + size; at += page) {
                            // Device page table entries are read atomically (LoadPhysical). The
                            // table has no bounds check: an image taken as contiguous from its
                            // first address must not index past the device address space.
                            if (at >= device_as_limit) {
                                img_guest_unmapped += page;
                                continue;
                            }
                            const u8* const host_ptr = device.template GetPointer<u8>(at);
                            const size_t offset =
                                host_ptr != nullptr ? guest_map.OffsetOf(host_ptr) : guest_map.size;
                            if (offset >= guest_map.size) {
                                img_guest_unmapped += page;
                                continue;
                            }
                            u8& mark = seen[offset / page];
                            if (mark != 0) {
                                continue;
                            }
                            mark = 1;
                            const u32 pool = guest_map.PoolOf(offset);
                            img_guest[pool] += page;
                            img_guest_resident[pool] += guest_map.Resident(offset) ? page : 0;
                        }
                    }
                }
                const auto m = [](u64 bytes) { return bytes >> 20; };
                LOG_INFO(HW_GPU,
                         "memcensus_guest {{\"frame\":{},\"guest_resident_mib\":{},\"guest_dirty_mib\":{},"
                         "\"pool_mib\":[{},{},{},{}],\"pool_resident_mib\":[{},{},{},{}],"
                         "\"pool_dirty_mib\":[{},{},{},{}],\"free_mib\":{},"
                         "\"free_dirty_granule_mib\":{},\"free_resident_mib\":{},"
                         "\"img_guest_mib\":[{},{},{},{},{}],\"img_guest_resident_mib\":[{},{},{},{},{}],"
                         "\"img_guest_unmapped_mib\":{},\"cost_ms\":{}}}",
                         frame, m(host.guest_resident), m(host.guest_dirty), m(host.pool_size[0]),
                         m(host.pool_size[1]), m(host.pool_size[2]), m(host.pool_size[3]),
                         m(host.pool_resident[0]), m(host.pool_resident[1]),
                         m(host.pool_resident[2]), m(host.pool_resident[3]), m(host.pool_dirty[0]),
                         m(host.pool_dirty[1]), m(host.pool_dirty[2]), m(host.pool_dirty[3]),
                         m(host.free_bytes), m(host.free_dirty_granules), m(host.free_resident),
                         m(img_guest[0]), m(img_guest[1]), m(img_guest[2]), m(img_guest[3]),
                         m(img_guest[4]), m(img_guest_resident[0]), m(img_guest_resident[1]),
                         m(img_guest_resident[2]), m(img_guest_resident[3]),
                         m(img_guest_resident[4]), m(img_guest_unmapped),
                         std::chrono::duration_cast<std::chrono::milliseconds>(
                             std::chrono::steady_clock::now() - start)
                             .count());
            });
        }
    } catch (...) {
    }
}

template <class P>
void TextureCache<P>::NoteBigUpload(const typename P::Image& image, u64 size, int site) noexcept {
    if (size == 0) {
        size = MapSizeBytes(image); // callers pass 0 rather than computing it in a profiled function
    }
    if (size < Common::MemCensus::LogBytes() || Common::MemCensus::Level() <= 0) {
        return;
    }
    try {
        // Sites: 1 whole-image upload, 2 SparseLayers layers, 3 SparseLayers mip tail,
        // 4 CPU-decoded/unswizzled, 5 async decode result, 6 async decode task, 7 UploadInChunks
        // (size = the whole image, staged in 32 MiB chunks).
        // rounded = the staging pool's power-of-two buffer; written = bytes of the guest range in
        // written 4 MiB sparse blocks (= guest size outside sparse regions); tiles = bytes the
        // game's mapped sparse tiles cover.
        u64 tiles = 0;
        for (const auto& [address, bytes] :
             Common::MemCensus::MappedTileRanges(image.gpu_addr, image.guest_size_bytes)) {
            tiles += bytes;
        }
        const u64 written = Tegra::Nx2SparseWrittenBytes(image.gpu_addr, image.guest_size_bytes);
        LOG_INFO(HW_GPU,
                 "memcensus_upload {{\"site\":{},\"frame\":{},\"size_mib\":{:.1f},\"rounded_mib\":{},"
                 "\"addr\":\"{:#x}\",\"format\":{},\"type\":{},\"w\":{},\"h\":{},\"layers\":{},"
                 "\"levels\":{},\"guest_mib\":{:.1f},\"written_mib\":{:.1f},\"tiles_mib\":{:.1f},"
                 "\"flags\":\"{:#x}\"}}",
                 site, Common::MemCensus::Get(Common::MemCensus::Gauge::CensusFrame),
                 double(size) / double(1 << 20), (u64{1} << Common::Log2Ceil<u64>(size)) >> 20,
                 image.gpu_addr, static_cast<u32>(image.info.format),
                 static_cast<u32>(image.info.type), image.info.size.width, image.info.size.height,
                 image.info.resources.layers, image.info.resources.levels,
                 double(image.guest_size_bytes) / double(1 << 20), double(written) / double(1 << 20),
                 double(tiles) / double(1 << 20), static_cast<u32>(image.flags));
    } catch (...) {
    }
}

template <class P>
void TextureCache<P>::MemCensusTiles(u64 frame) noexcept {
    namespace MC = Common::MemCensus;
    try {
        struct Array {
            GPUVAddr address;
            u64 layer_stride;
            s32 layers;
            s32 levels;
            LevelArray offsets;
            LevelArray sizes;
            u32 format;
            u32 width;
            u32 height;
            u64 bound;
        };
        std::vector<Array> arrays;
        if constexpr (requires { &Image::BindLayers; }) {
            for (const auto [image_id, image] : slot_images) {
                if (False(image->flags & ImageFlagBits::SparseLayers)) {
                    continue;
                }
                arrays.push_back({image->gpu_addr, image->info.layer_stride,
                                  image->info.resources.layers, image->info.resources.levels,
                                  CalculateMipLevelOffsets(image->info),
                                  CalculateMipLevelSizes(image->info),
                                  static_cast<u32>(image->info.format), image->info.size.width,
                                  image->info.size.height, image->SparseBoundBytes()});
            }
        }
        const u64 maps = MC::Get(MC::Gauge::TileMaps);
        const u64 unmaps = MC::Get(MC::Gauge::TileUnmaps);
        const u64 frames = frame - census_tile_frame_last;
        const u64 d_maps = maps - census_tile_maps_last;
        const u64 d_unmaps = unmaps - census_tile_unmaps_last;
        const bool posted = MC::PostDetail([frame, frames, d_maps, d_unmaps, arrays = std::move(arrays),
                        peaks = census_tile_peaks] {
            const auto start = std::chrono::steady_clock::now();
            constexpr u64 Chunk = u64{64} << 10;
            std::string out = fmt::format(
                "memcensus_tiles {{\"frame\":{},\"frames\":{},\"maps\":{},\"unmaps\":{},"
                "\"maps_per_frame\":{:.2f},\"unmaps_per_frame\":{:.2f},\"arrays\":[",
                frame, frames, d_maps, d_unmaps, frames ? double(d_maps) / double(frames) : 0.0,
                frames ? double(d_unmaps) / double(frames) : 0.0);
            bool first_array = true;
            // Aliasing (all arrays together): virtual 4 KiB pages per game-memory (backing) page.
            // The backing address is the game's CPU address, not a device address: no device page
            // table lookup on it (an out-of-range index read stray memory; R1h crash 2026-12-09).
            std::unordered_map<u64, u32> backing_all;
            u64 virtual_all = 0;
            for (const Array& a : arrays) {
                const u64 span = a.layer_stride * static_cast<u64>(a.layers);
                const MC::Tiles tiles = MC::MappedTiles(a.address, span);
                MC::Ranges ranges;
                ranges.reserve(tiles.size());
                std::unordered_map<u64, u32> backing;
                u64 backing_lo = ~u64{0}, backing_hi = 0;
                for (const auto& tile : tiles) {
                    ranges.emplace_back(tile[0], tile[2]);
                    for (u64 off = 0; off < tile[2]; off += 4096) {
                        const u64 page = (tile[1] + off) >> 12;
                        ++backing[page];
                        ++backing_all[page];
                    }
                    virtual_all += tile[2];
                    backing_lo = (std::min)(backing_lo, tile[1]);
                    backing_hi = (std::max)(backing_hi, tile[1] + tile[2]);
                }
                // Histogram of virtual pages per backing page: 1, 2, 3-4, 5-8, 9-64, more.
                std::array<u64, 6> share{};
                for (const auto& [page, count] : backing) {
                    share[count <= 1 ? 0 : count == 2 ? 1 : count <= 4 ? 2 : count <= 8 ? 3 : count <= 64 ? 4 : 5]++;
                }
                // Mapped bytes of [first, +size) (ranges sorted by address).
                const auto mapped = [&](u64 first, u64 size) {
                    u64 total = 0;
                    const u64 end = first + size;
                    auto it = std::upper_bound(
                        ranges.begin(), ranges.end(), first,
                        [](u64 value, const std::pair<u64, u64>& r) { return value < r.first; });
                    if (it != ranges.begin()) {
                        --it;
                    }
                    for (; it != ranges.end() && it->first < end; ++it) {
                        const u64 lo = (std::max)(it->first, first);
                        const u64 hi = (std::min)(it->first + it->second, end);
                        total += lo < hi ? hi - lo : 0;
                    }
                    return total;
                };
                std::array<u64, 16> level_mapped{}, level_written{};
                u64 orphan = 0, with_parent = 0;
                const s32 levels = (std::min)(a.levels, 16);
                for (s32 layer = 0; layer < a.layers; ++layer) {
                    const u64 base = a.address + static_cast<u64>(layer) * a.layer_stride;
                    for (s32 l = 0; l < levels; ++l) {
                        level_mapped[l] += mapped(base + a.offsets[l], a.sizes[l]);
                        level_written[l] += Tegra::Nx2SparseWrittenBytes(base + a.offsets[l], a.sizes[l]);
                    }
                    // Orphans (approximate: same relative position in mip 1, 64 KiB chunks).
                    if (levels >= 2 && a.sizes[0] != 0) {
                        for (u64 at = 0; at < a.sizes[0]; at += Chunk) {
                            const u64 here = mapped(base + a.offsets[0] + at, Chunk);
                            if (here == 0) {
                                continue;
                            }
                            const u64 parent = (at * a.sizes[1] / a.sizes[0]) & ~(Chunk - 1);
                            const u64 parent_size = (std::min<u64>)(Chunk, a.sizes[1] - (std::min<u64>)(parent, a.sizes[1]));
                            (parent_size != 0 && mapped(base + a.offsets[1] + parent, parent_size) != 0
                                 ? with_parent
                                 : orphan) += here;
                        }
                    }
                }
                std::array<u64, 16>& peak = (*peaks)[a.address];
                u64 total_mapped = 0;
                std::string mapped_kib, peak_kib, written_kib;
                for (s32 l = 0; l < levels; ++l) {
                    peak[l] = (std::max)(peak[l], level_mapped[l]);
                    total_mapped += level_mapped[l];
                    mapped_kib += fmt::format("{}{}", l ? "," : "", level_mapped[l] >> 10);
                    peak_kib += fmt::format("{}{}", l ? "," : "", peak[l] >> 10);
                    written_kib += fmt::format("{}{}", l ? "," : "", level_written[l] >> 10);
                }
                peak[15] = (std::max)(peak[15], total_mapped);
                out += fmt::format(
                    "{}{{\"addr\":\"{:#x}\",\"format\":{},\"w\":{},\"h\":{},\"layers\":{},\"levels\":{},"
                    "\"bound_mib\":{},\"mapped_mib\":{},\"mapped_peak_mib\":{},\"mapped_kib\":[{}],"
                    "\"mapped_peak_kib\":[{}],\"written_kib\":[{}],\"orphan_mib\":{},"
                    "\"mip0_with_parent_mib\":{},\"backing_mib\":{},\"backing_span_mib\":{},"
                    "\"backing_lo\":\"{:#x}\",\"share_pages\":[{},{},{},{},{},{}]}}",
                    first_array ? "" : ",", a.address, a.format, a.width, a.height, a.layers,
                    a.levels, a.bound >> 20, total_mapped >> 20, peak[15] >> 20, mapped_kib, peak_kib,
                    written_kib, orphan >> 20, with_parent >> 20, (u64{backing.size()} << 12) >> 20,
                    backing.empty() ? 0 : (backing_hi - backing_lo) >> 20, backing.empty() ? 0 : backing_lo,
                    share[0], share[1], share[2], share[3], share[4], share[5]);
                first_array = false;
            }
            std::array<u64, 6> share_all{};
            for (const auto& [page, count] : backing_all) {
                share_all[count <= 1 ? 0 : count == 2 ? 1 : count <= 4 ? 2 : count <= 8 ? 3 : count <= 64 ? 4 : 5]++;
            }
            out += fmt::format("],\"virtual_mib\":{},\"backing_mib\":{},\"share_pages\":[{},{},{},{},{},{}],"
                               "\"unmap_whole\":{},\"unmap_partial\":{},\"unmap_mib\":{},\"map_whole\":{},"
                               "\"map_partial\":{},\"gpu_only_maps\":{},\"gpu_only_unmaps\":{}",
                               virtual_all >> 20, (u64{backing_all.size()} << 12) >> 20, share_all[0],
                               share_all[1], share_all[2], share_all[3], share_all[4], share_all[5],
                               MC::Get(MC::Gauge::TileUnmapWhole), MC::Get(MC::Gauge::TileUnmapPartial),
                               MC::Get(MC::Gauge::TileUnmapBytes) >> 20, MC::Get(MC::Gauge::TileMapWhole),
                               MC::Get(MC::Gauge::TileMapPartial), MC::Get(MC::Gauge::GpuOnlyMaps),
                               MC::Get(MC::Gauge::GpuOnlyUnmaps));
            out += fmt::format(",\"cost_ms\":{}}}",
                               std::chrono::duration_cast<std::chrono::milliseconds>(
                                   std::chrono::steady_clock::now() - start)
                                   .count());
            LOG_INFO(HW_GPU, "{}", out);
        });
        if (posted) {
            census_tile_maps_last = maps;
            census_tile_unmaps_last = unmaps;
            census_tile_frame_last = frame;
        }
    } catch (...) {
    }
}

template <class P>
void TextureCache<P>::TickFrame() {
    // Upload buffers grown for one huge image (title 1's 341 MiB terrain layer pools) are freed
    // at once. Smaller large ones (16-48 MiB row uploads) are kept while uploads that large keep
    // coming and released after about a second without one, rather than kept for the session or
    // mapped again every frame. Their users all resize before use, so the size is reset here: it
    // shows only the next frame's (last) use; the rows buffer's largest use is noted by its lease.
    const std::array scratches{&swizzle_data_buffer, &unswizzle_data_buffer, &rows_buffer};
    const std::array used{swizzle_data_buffer.size(), unswizzle_data_buffer.size(),
                          (std::max)(rows_buffer_peak, rows_buffer.size())};
    rows_buffer_peak = 0;
    for (size_t i = 0; i < scratches.size(); ++i) {
        Common::ScratchBuffer<u8>& scratch = *scratches[i];
        if (used[i] > ScratchKeepBytes) {
            scratch_large_tick[i] = frame_tick;
        }
        if (scratch.capacity() > LargeScratchCapacity ||
            (scratch.capacity() > ScratchKeepBytes &&
             frame_tick - scratch_large_tick[i] > ScratchIdleFrames)) {
            scratch.release();
        } else {
            scratch.resize_destructive(0);
        }
    }
    if constexpr (HAS_DEVICE_MEMORY_INFO) {
        // Switch 2 titles (native tiling) stream far more texture data than Eden's thresholds
        // were tuned for: title 1's attract loop alone keeps ~5.3 GB resident, so the collector
        // sat in aggressive mode evicting decoded ASTC (and decoding it again). Total use is
        // measured from the driver, so collect only near the device budget instead.
        if (!native_thresholds_applied && gpu_memory != nullptr && gpu_memory->UsesNativeTiling()) {
            native_thresholds_applied = true;
            const u64 device_local = runtime.GetDeviceLocalMemory();
            critical_memory = (std::max)(critical_memory, device_local - 256_MiB);
            expected_memory = (std::max)(expected_memory, device_local - 1280_MiB);
            ApplyThresholdOverrides();
            native_critical_memory = critical_memory;
            native_expected_memory = expected_memory;
        }
        // Follow the driver's budget (re-read now and then): it shrinks when other programs use
        // VRAM (another game: 7.0 -> 6.4 GB), and collecting only past it means the driver pages
        // textures out. It is also the room to use: Eden's device memory figure is capped near
        // 7 GB, which on a 12 GB card (11.2 GB budget) kept title 1 evicting textures with 3 GB
        // unused. Both thresholds stay under it with a margin (1/8 of it, at most 1 GiB): past it
        // allocations fail and images end up unbacked (garbage textures), and Windows shrinks the
        // budget as the card fills (16 GB card: 13.5 GB left mid-race), hence the re-read every 30
        // frames. EDEN_NX2_TC_*_MIB overrides still win.
        if constexpr (requires { runtime.GetDeviceMemoryBudget(); }) {
            if (native_thresholds_applied && budget_check_frames++ % 30 == 0) {
                const u64 budget = runtime.GetDeviceMemoryBudget();
                if (budget != 0) {
                    const u64 old_critical = critical_memory;
                    const u64 margin = (std::min)(budget / 8, 1_GiB);
                    critical_memory = budget - margin;
                    expected_memory = budget - 2 * margin;
                    ApplyMemoryPressure();
                    // Log the first values and real changes (the budget moves by a few MiB all
                    // the time).
                    const u64 change = critical_memory > old_critical
                                           ? critical_memory - old_critical
                                           : old_critical - critical_memory;
                    ApplyThresholdOverrides(budget_check_frames == 1 || change >= 256_MiB);
                }
            }
        }
    }
    // If we can obtain the memory info, use it instead of the estimate.
    if (runtime.CanReportMemoryUsage()) {
        total_used_memory = runtime.GetDeviceMemoryUsage();
    }
    // Every 600 frames: device memory in use against the collector's thresholds, and what the
    // images themselves account for (VRAM pressure makes the collector thrash).
    MemCensusTick();
    DeleteReplacedTrimmed();
    if (static u64 frames{}; ++frames % 600 == 0) {
        VerifySparseTiles();
        u64 image_bytes{};
        size_t images{};
        std::vector<std::pair<u64, const Image*>> largest;
        std::map<u32, std::pair<u64, u32>> by_format;
        for (const auto [image_id, image] : slot_images) {
            const u64 bytes = GetScaledImageSizeBytes(*image);
            image_bytes += bytes;
            ++images;
            largest.emplace_back(bytes, image);
            auto& format = by_format[static_cast<u32>(image->info.format)];
            format.first += bytes;
            ++format.second;
        }
        LOG_INFO(HW_GPU, "Texture cache: device memory {} MiB (expected {} MiB, critical {} MiB), {} images {} MiB",
                 total_used_memory >> 20, expected_memory >> 20, critical_memory >> 20, images,
                 image_bytes >> 20);
        std::partial_sort(largest.begin(), largest.begin() + std::min<size_t>(12, largest.size()),
                          largest.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        for (size_t i = 0; i < std::min<size_t>(12, largest.size()); ++i) {
            const Image& image = *largest[i].second;
            LOG_DEBUG(HW_GPU, "  {} MiB: {:#x} {}x{}x{} layers {} levels {} format {} type {} flags {:#x}",
                     largest[i].first >> 20, image.gpu_addr, image.info.size.width, image.info.size.height,
                     image.info.size.depth, image.info.resources.layers, image.info.resources.levels,
                     static_cast<u32>(image.info.format), static_cast<u32>(image.info.type),
                     static_cast<u32>(image.flags));
        }
        std::vector<std::pair<u64, u32>> formats;
        for (const auto& [format, total] : by_format) formats.emplace_back(total.first, format);
        std::sort(formats.rbegin(), formats.rend());
        for (size_t i = 0; i < std::min<size_t>(8, formats.size()); ++i) {
            LOG_DEBUG(HW_GPU, "  format {}: {} MiB in {} images", formats[i].second, formats[i].first >> 20,
                     by_format[formats[i].second].second);
        }
        if constexpr (requires { runtime.LogMemoryStatistics(); }) {
            runtime.LogMemoryStatistics();
        }
        LOG_INFO(HW_GPU, "Texture cache last 600 frames: created {} images, deleted {} (collector {}, {} costly, {} downloaded), {} async decodes, ASTC {} opaque / {} alpha",
                 images_created, images_deleted, gc_deletes + gc_costly_deletes, gc_costly_deletes,
                 gc_download_deletes,
                 async_decodes_queued, astc_opaque_images, astc_alpha_images);
        LOG_INFO(HW_GPU, "Texture cache last 600 frames: {} overwritten images evicted, {} superseded collected; stale_skip {} ({} MiB, stale_tex {}): zeroed on load {}, by a clear {}, guest-written {}; {} dropped ranges kept; alias_skip {}; relocated {}, {} parked ({} MiB); {} written back ahead of a newer overlap; {} marked recurring",
                 overlap_evictions, gc_superseded, stale_skips, stale_skip_bytes >> 20,
                 stale_skip_textures, stale_zero_loads, stale_zero_clears, stale_guest_writes,
                 gpu_dropped_ranges.size(), alias_skips, images_relocated, parked_images.size(),
                 parked_bytes >> 20, gc_ordered_writebacks, images_recurring);
        LOG_INFO(HW_GPU, "Texture cache last 600 frames: {} uploads from guest memory, {} MiB (largest {} MiB, {} by layer), {} sparse images cleared instead where unwritten ({} MiB)",
                 images_uploaded, uploaded_bytes >> 20, largest_upload >> 20, layer_uploads,
                 zero_cleared_images, zero_cleared_bytes >> 20);
        if constexpr (requires { &Image::BindLayers; }) {
            u64 sparse_images = 0;
            u64 resident_layers = 0;
            u64 resident_bytes = 0;
            // Now: written guest data the host image has no memory for (reads zero instead).
            u64 written_unbound_layers = 0;
            u64 written_unbacked_images = 0;
            for (const auto [image_id, image] : slot_images) {
                if (True(image->flags & ImageFlagBits::SparseLayers)) {
                    ++sparse_images;
                    resident_layers += image->SparseBoundLayers();
                    resident_bytes += image->SparseBoundBytes();
                    const u64 stride = image->info.layer_stride;
                    std::string missing;
                    for (s32 layer = 0; layer < image->info.resources.layers; ++layer) {
                        // (Not an image by tile: its tiles follow the game's mappings, and the
                        // verifier counts the missing ones.)
                        if (!image->SparseLayerBound(static_cast<u32>(layer)) &&
                            !image->UsesSparseTiles() &&
                            !Tegra::Nx2SparseUnwritten(image->gpu_addr + layer * stride, stride)) {
                            ++written_unbound_layers;
                            missing += fmt::format(" {}", layer);
                        }
                    }
                    if (!missing.empty()) {
                        LOG_WARNING(HW_GPU, "SparseLayers image {:#x} format {} flags {:#x}: written "
                                            "layers without memory:{}",
                                    image->gpu_addr, static_cast<u32>(image->info.format),
                                    static_cast<u32>(image->flags), missing);
                    }
                } else if (True(image->flags & ImageFlagBits::Unbacked) &&
                           !Tegra::Nx2SparseUnwritten(image->gpu_addr, image->guest_size_bytes)) {
                    ++written_unbacked_images;
                    LOG_WARNING(HW_GPU, "Unbacked image {:#x} over written data: {}x{} format {} "
                                        "flags {:#x}",
                                image->gpu_addr, image->info.size.width, image->info.size.height,
                                static_cast<u32>(image->info.format),
                                static_cast<u32>(image->flags));
                }
            }
            LOG_INFO(HW_GPU, "Sparse images this run: created {} SparseLayers, {} UnwrittenSparse, "
                             "{} other unbacked; now {} SparseLayers with {} resident layers {} MiB, "
                             "{} written layers unbound, {} unbacked images over written data; "
                             "{} written layers omitted; {} views of unbacked images, {} of written "
                             "data",
                     created_sparse_layers, created_unwritten_sparse, created_unbacked,
                     sparse_images, resident_layers, resident_bytes >> 20, written_unbound_layers,
                     written_unbacked_images, omitted_written_layers, unbacked_views,
                     unbacked_written_views);
            LOG_INFO(HW_GPU, "Sparse writes the texture cache was not told of this run: {} layers "
                             "of SparseLayers images, {} UnwrittenSparse images; {} layers given "
                             "memory for GPU writes; staging {} MiB in flight, {} waits for "
                             "the GPU, {} submits; last 600 frames: at most {} MiB in flight",
                     unnotified_sparse_layers, unnotified_unwritten, gpu_write_sparse_layers,
                     Common::MemCensus::Get(Common::MemCensus::Gauge::StagingInFlight) >> 20,
                     Common::MemCensus::Get(Common::MemCensus::Gauge::StagingWaits),
                     Common::MemCensus::Get(Common::MemCensus::Gauge::StagingFlushes),
                     Common::MemCensus::Get(Common::MemCensus::Gauge::StagingInFlightPeak) >> 20);
            Common::MemCensus::Set(Common::MemCensus::Gauge::StagingInFlightPeak, 0);
        }
        images_uploaded = uploaded_bytes = largest_upload = layer_uploads = 0;
        tile_uploads = tile_upload_bytes = 0;
        zero_cleared_images = zero_cleared_bytes = 0;
        astc_opaque_images = astc_alpha_images = 0;
        std::vector<std::pair<u32, u64>> shapes;
        for (const auto& [key, value] : created_shapes) shapes.emplace_back(value.first, key);
        std::sort(shapes.rbegin(), shapes.rend());
        for (size_t i = 0; i < std::min<size_t>(10, shapes.size()); ++i) {
            const u64 key = shapes[i].second;
            LOG_DEBUG(HW_GPU, "  created {}x: format {} type {} levels {} layers {} {}x{} (last at {:#x})",
                     shapes[i].first, key >> 56, (key >> 52) & 0xF, (key >> 48) & 0xF,
                     (key >> 36) & 0xFFF, (key >> 18) & 0x3FFFF, key & 0x3FFFF,
                     created_shapes[key].second);
        }
        created_shapes.clear();
        if (TcChurnCensus()) [[unlikely]] {
            // Resident images by state and by frames since their last use.
            u64 remapped_n{}, remapped_bytes{}, cpu_n{}, idle600_n{}, idle600_bytes{},
                idle3600_n{}, idle3600_bytes{}, idle600_bad{}, idle600_gpu{}, superseded_n{},
                superseded_bytes{};
            for (const auto [image_id, image] : slot_images) {
                const u64 bytes = ImageMemoryBytes(*image);
                const u64 idle = frame_tick - LruStamp(*image);
                if (True(image->flags & ImageFlagBits::Remapped)) {
                    ++remapped_n;
                    remapped_bytes += bytes;
                }
                cpu_n += True(image->flags & ImageFlagBits::CpuModified) ? 1 : 0;
                if (IsDownloadable(*image) && ContentsSuperseded(*image)) {
                    ++superseded_n;
                    superseded_bytes += bytes;
                }
                if (idle >= 600) {
                    ++idle600_n;
                    idle600_bytes += bytes;
                    idle600_bad += True(image->flags & ImageFlagBits::BadOverlap) ? 1 : 0;
                    idle600_gpu += True(image->flags & ImageFlagBits::GpuModified) ? 1 : 0;
                }
                if (idle >= 3600) {
                    ++idle3600_n;
                    idle3600_bytes += bytes;
                }
            }
            LOG_INFO(HW_GPU,
                     "TC churn: deleted gc {} unmap {} joined {} join-ignored {} unwritten-sparse "
                     "{} overlap-evicted {} other {}; resident remapped {} ({} MiB), cpu-modified "
                     "{}, superseded {} ({} MiB), idle >=600 frames {} ({} MiB; {} bad overlap, {} "
                     "gpu-written), >=3600 {} ({} MiB); textures uploaded that only deleted ranges "
                     "covered {}; uncovered share (none / <=1/16 / <=1/8 / more) of eviction "
                     "candidates {} {} {} {}, of stale-skip candidates {} {} {} {}",
                     churn_deletes[ChurnGc], churn_deletes[ChurnUnmap], churn_deletes[ChurnJoined],
                     churn_deletes[ChurnJoinIgnored], churn_deletes[ChurnUnwrittenSparse],
                     churn_deletes[ChurnOverlapEvict], churn_deletes[ChurnOther], remapped_n,
                     remapped_bytes >> 20, cpu_n, superseded_n, superseded_bytes >> 20, idle600_n,
                     idle600_bytes >> 20, idle600_bad, idle600_gpu, idle3600_n,
                     idle3600_bytes >> 20, std::exchange(stale_texture_dropped_only, 0),
                     cover_census[0], cover_census[1], cover_census[2], cover_census[3],
                     cover_census[4], cover_census[5], cover_census[6], cover_census[7]);
            cover_census = {};
            std::vector<std::pair<u32, u64>> top;
            for (const auto& [key, churn] : churn_shapes) {
                top.emplace_back(churn.count, key);
            }
            std::sort(top.rbegin(), top.rend());
            for (size_t i = 0; i < std::min<size_t>(12, top.size()); ++i) {
                const u64 key = top[i].second;
                const ChurnShape& c = churn_shapes[key];
                std::string samples;
                for (const auto& [gpu, cpu] : c.samples) {
                    samples += fmt::format("{:#x}>{:#x} ", gpu, cpu);
                }
                LOG_INFO(HW_GPU,
                         "TC churn: {}x format {} type {} levels {} layers {} {}x{}: use tex {} "
                         "color {} depth {} other {}; {} addresses; at an address deleted before "
                         "by gc {} unmap {} joined {} join-ignored {} sparse {} overlap-evicted {} "
                         "other {}; joined {}; left beside {} (remapped {}, same shape {}); "
                         "aliased {} bad overlap {} overlaps {} fake cpu {}; stale {} evicted {} "
                         "uncovered {} KiB relocated {}; gpu {:#x}..{:#x}; e.g. {}",
                         c.count, key >> 56, (key >> 52) & 0xF, (key >> 48) & 0xF,
                         (key >> 36) & 0xFFF, (key >> 18) & 0x3FFFF, key & 0x3FFFF,
                         c.requests[static_cast<size_t>(ImageRequest::Texture)],
                         c.requests[static_cast<size_t>(ImageRequest::ColorTarget)],
                         c.requests[static_cast<size_t>(ImageRequest::DepthTarget)],
                         c.requests[static_cast<size_t>(ImageRequest::Other)], c.addrs.size(),
                         c.redo[ChurnGc], c.redo[ChurnUnmap], c.redo[ChurnJoined],
                         c.redo[ChurnJoinIgnored], c.redo[ChurnUnwrittenSparse],
                         c.redo[ChurnOverlapEvict], c.redo[ChurnOther], c.joined, c.coexist,
                         c.coexist_remapped, c.coexist_same, c.aliased, c.bad_overlap, c.overlaps,
                         c.fake_cpu, c.stale, c.evicted, c.uncovered >> 10, c.relocated,
                         c.min_addr, c.max_addr, samples);
            }
            churn_shapes.clear();
            churn_deletes = {};
            churn_detail_left = 48;
        }
        gc_deletes = gc_costly_deletes = gc_download_deletes = async_decodes_queued = 0;
        images_created = images_deleted = 0;
        overlap_evictions = gc_superseded = gc_ordered_writebacks = 0;
        stale_skips = stale_skip_bytes = stale_skip_textures = 0;
        stale_zero_loads = stale_zero_clears = stale_guest_writes = 0;
        alias_skips = images_relocated = images_recurring = 0;
    }
    while (!parked_images.empty() && frame_tick - parked_images.front().frame >= ParkFrames) {
        // EDEN_NX2_TC_RELOCATE: nothing of its shape came.
        parked_bytes -= parked_images.front().bytes;
        DestroyImage(parked_images.front().id);
        parked_images.erase(parked_images.begin());
    }
    if (!gpu_dropped_ranges.empty()) {
        // EDEN_NX2_TC_STALE_SKIP: ranges older than its age no longer count.
        const u64 age = TcStaleSkipFrames();
        std::erase_if(gpu_dropped_ranges, [this, age](const GpuDroppedRange& range) {
            return frame_tick - range.frame >= age;
        });
        gpu_dropped_begin = ~DAddr{};
        gpu_dropped_end = 0;
        for (const GpuDroppedRange& range : gpu_dropped_ranges) {
            gpu_dropped_begin = (std::min)(gpu_dropped_begin, range.begin);
            gpu_dropped_end = (std::max)(gpu_dropped_end, range.end);
        }
    }
    if (total_used_memory > minimum_memory) {
        RunGarbageCollector();
    }
    sentenced_images.Tick();
    sentenced_framebuffers.Tick();
    sentenced_image_view.Tick();
    TickAsyncDecode();
    TickAsyncUnswizzle();

    runtime.TickFrame();
    ++frame_tick;

    if constexpr (IMPLEMENTS_ASYNC_DOWNLOADS) {
        for (auto& buffer : async_buffers_death_ring) {
            runtime.FreeDeferredStagingBuffer(buffer);
        }
        async_buffers_death_ring.clear();
    }
}

template <class P>
const typename P::ImageView& TextureCache<P>::GetImageView(ImageViewId id) const noexcept {
    return slot_image_views[id];
}

template <class P>
typename P::ImageView& TextureCache<P>::GetImageView(ImageViewId id) noexcept {
    return slot_image_views[id];
}

template <class P>
typename P::ImageView& TextureCache<P>::GetImageView(u32 index) noexcept {
    // Not compute!
    const auto image_view_id = VisitImageView(index, false);
    return slot_image_views[image_view_id];
}

template <class P>
void TextureCache<P>::MarkModification(ImageId id) noexcept {
    MarkModification(slot_images[id]);
}

template <class P>
void TextureCache<P>::MarkModification(const ImageViewBase& view) {
    Image& image = slot_images[view.image_id];
    PrepareSparseLayersWrite(image, view.range.base.layer, view.range.extent.layers);
    MarkModification(image);
    storage_writes_pending.push_back(view.image_id);
}

template <class P>
void TextureCache<P>::FillImageViews(std::span<ImageViewInOut> views, bool compute, bool blacklist) {
    bool has_blacklisted = false;
    // For CheckFeedbackLoop: a view of the depth target's image that is not the target's view.
    const ImageId depth_image_id = rt_depth_image_id;
    const ImageViewId depth_view_id = render_targets.depth_buffer_id;
    // Both: an invalidated target's view is unbound at once, its image id at the next lookup.
    const bool depth_bound = static_cast<bool>(depth_image_id) & static_cast<bool>(depth_view_id);
    bool samples_depth;
    do {
        has_deleted_images = false;
        samples_depth = false;
        if (blacklist) {
            has_blacklisted = false;
        }
        // EDEN_NX2_DRAWPREP_STATS: images this pass prepared, for repeated PrepareImageView calls.
        const bool stats = !compute && Nx2Perf::DrawPrepStats();
        static const bool census_use = GpuCensus::On(); // EDEN_NX2_GPU_CENSUS: ImageBase::census_use
        const bool verify = TexPrepVerify();
        const bool lru_stats = Nx2Perf::DrawPrepStats();
        const u32 lru_stamp = static_cast<u32>(frame_tick);
        boost::container::small_vector<ImageId, 64> prepared_images;
        // Non-trivial images this pass prepared fully. A repeat is skipped while the image is not
        // CPU-modified and nothing a prepare looks at changed since (modification ticks, the
        // sparse write generation, alias copies): the full prepare would then do nothing. A new
        // TIC (views and images made, joined or aliased) or a deleted image empties the list.
        boost::container::small_vector<ImageId, 16> prepared_full;
        const auto prepare_state = [this] {
            return std::array<u64, 3>{modification_tick, Tegra::Nx2SparseWriteGeneration(),
                                      alias_syncs};
        };
        std::array<u64, 3> prepared_full_state{};
        // EDEN_NX2_TEXPREP_VERIFY: the full prepare where the fast path or the skip did not.
        const auto verify_prepare = [&](ImageId image_id, const ImageViewBase& image_view,
                                        const char* what) {
            const Image& image = slot_images[image_id];
            const auto before = std::make_tuple(image.flags, image.modification_tick,
                                                image.sparse_write_generation, alias_syncs);
            // No LRU touch where the draw only stamped, or the check would make the lazy list
            // eager (nothing for the collector to relink).
            PrepareImage(image_id, false, false, image_view.range.base.layer,
                         image_view.range.extent.layers, false);
            const Image& after_image = slot_images[image_id];
            const bool same = before == std::make_tuple(after_image.flags,
                                                        after_image.modification_tick,
                                                        after_image.sparse_write_generation,
                                                        alias_syncs);
            TexPrepVerifyResult(same, what, after_image.gpu_addr,
                                u64{static_cast<u32>(std::get<0>(before))} << 32 |
                                    static_cast<u32>(after_image.flags));
        };
        const u32 image_limit = (compute ? channel_state->compute_image_table
                                         : channel_state->graphics_image_table)
                                    .current_limit;
        const bool switch2 = gpu_memory->UsesNativeTiling();
        // A handle table element repeating the one before (a table holding
        // one shadow map in many elements, say) is the same view: visiting it again only prepares
        // it again. Not once this pass has deleted image views (an unwritten sparse image below,
        // scaling an image down): that view may have gone with them.
        const ImageViewInOut* previous{};
        u32 previous_index{};
        for (ImageViewInOut& view : views) {
            if (view.table) [[unlikely]] {
                if (previous != nullptr && previous_index == view.index &&
                    previous->blacklist == view.blacklist && previous->fetched == view.fetched &&
                    previous->table_type == view.table_type &&
                    previous->table_depth == view.table_depth && !has_deleted_images) {
                    view.index = previous->index;
                    view.id = previous->id;
                    view.rejected = previous->rejected;
                    if (view.rejected) [[unlikely]] {
                        Nx2Perf::Add(Nx2Perf::Counter::LtRejected);
                    }
                    view.tic_min_lod_clamp = previous->tic_min_lod_clamp;
                    view.tic_mip_lod_bias = previous->tic_mip_lod_bias;
                    Nx2Perf::Add(Nx2Perf::Counter::LtViewRepeats);
                    previous = &view;
                    continue;
                }
                previous = &view;
                previous_index = view.index;
            } else {
                previous = nullptr;
            }
            bool tic_new;
            if (const u32 header = Tegra::Texture::TextureHeaderIndex(view.index, image_limit,
                                                                      switch2);
                header != view.index) [[unlikely]] {
                Nx2Perf::Add(Nx2Perf::Counter::TexHeaderOffsetRemaps);
                view.index = header;
            }
            view.id = LookupImageView(view.index, compute, tic_new);
            samples_depth |= depth_bound &
                             (slot_image_views[view.id].image_id == depth_image_id) &
                             (view.id != depth_view_id);
            if (tic_new) {
                prepared_full.clear();
            }
            if (stats) {
                Nx2Perf::Add(Nx2Perf::Counter::DpTexViews);
            }
            view.rejected = view.table && view.id != NULL_IMAGE_VIEW_ID && LtRejectEarly() &&
                            !slot_image_views[view.id].TableBindable(view.table_type,
                                                                     view.table_depth);
            if (view.rejected) [[unlikely]] {
                Nx2Perf::Add(Nx2Perf::Counter::LtRejected);
                if (!slot_image_views[view.id].IsBuffer()) {
                    // Kept from the prepare: the image stays recently used (not evicted and
                    // made again every few frames), and a CPU-written one is uploaded (an alias
                    // sampled later in this draw may copy from it).
                    const ImageId image_id = slot_image_views[view.id].image_id;
                    Image& image = slot_images[image_id];
                    image.lru_stamp = lru_stamp;
                    RefreshContents(image, image_id);
                    // An alias written since: a full prepare would have copied it here.
                    if (std::ranges::any_of(image.aliased_images, [&](const AliasedImage& a) {
                            return image.modification_tick <
                                   slot_images[a.id].modification_tick;
                        })) [[unlikely]] {
                        Nx2Perf::Add(Nx2Perf::Counter::LtRejectedAliasSkips);
                    }
                }
            }
            if (view.id != NULL_IMAGE_VIEW_ID && !view.rejected &&
                !slot_image_views[view.id].IsBuffer()) {
                const ImageViewBase& image_view = slot_image_views[view.id];
                const ImageId image_id = image_view.image_id;
                Image& image = slot_images[image_id];
                if (census_use) [[unlikely]] {
                    image.census_use = static_cast<u8>(GpuCensus::ImageUse::Texture);
                }
                // HasAliases (in the same word) for aliased_images.
                const bool current = CohDir::PullImage(image.coh_slot);
                const bool trivial = current &&
                    False(image.flags & (ImageFlagBits::CpuModified | ImageFlagBits::SparseLayers |
                                         ImageFlagBits::UnwrittenSparse | ImageFlagBits::HasAliases));
                if (stats) {
                    Nx2Perf::Add(Nx2Perf::Counter::DpTexPrepare);
                    if (!trivial) {
                        Nx2Perf::Add(Nx2Perf::Counter::DpTexPrepareWork);
                    }
                    if (std::ranges::find(prepared_images, image_id) != prepared_images.end()) {
                        Nx2Perf::Add(Nx2Perf::Counter::DpTexPrepareDup);
                    } else {
                        prepared_images.push_back(image_id);
                    }
                }
                if (trivial) {
                    // What PrepareImage does for it: RefreshContents and the alias sync have
                    // nothing to check.
                    Nx2Perf::Add(Nx2Perf::Counter::DpTexFast);
                    const bool first_touch = image.lru_stamp != lru_stamp;
                    image.lru_stamp = lru_stamp;
                    if (lru_stats && first_touch) {
                        Nx2Perf::Add(Nx2Perf::Counter::LruFirstTouches);
                    }
                    if (verify) [[unlikely]] {
                        // The HasAliases bit against the list it stands for.
                        const bool has_aliases = True(image.flags & ImageFlagBits::HasAliases);
                        TexPrepVerifyResult(has_aliases == !image.aliased_images.empty(),
                                            "has_aliases", image.gpu_addr,
                                            image.aliased_images.size());
                        verify_prepare(image_id, image_view, "fast");
                    }
                } else {
                    const std::array<u64, 3> state = prepare_state();
                    if (state != prepared_full_state) {
                        prepared_full.clear();
                        prepared_full_state = state;
                    }
                    if (current && False(image.flags & ImageFlagBits::CpuModified) &&
                        std::ranges::find(prepared_full, image_id) != prepared_full.end()) {
                        Nx2Perf::Add(Nx2Perf::Counter::DpTexDupSkip);
                        if (verify) [[unlikely]] {
                            verify_prepare(image_id, image_view, "repeat");
                        }
                    } else {
                        PrepareImage(image_id, false, false, image_view.range.base.layer,
                                     image_view.range.extent.layers);
                        // Only when the prepare changed none of that state: it may have made
                        // the earlier entries' prepare (and its own) due again.
                        if (prepare_state() == state) {
                            prepared_full.push_back(image_id);
                        } else {
                            prepared_full.clear();
                        }
                    }
                }
            }
            view.tic_min_lod_clamp = 0;
            view.tic_mip_lod_bias = 0;
            if (view.id != NULL_IMAGE_VIEW_ID) {
                // A view other than the null one passed the table bounds check and read its TIC.
                const auto& table =
                    compute ? channel_state->compute_image_table : channel_state->graphics_image_table;
                const TICEntry& tic = table.descriptors[view.index];
                view.tic_min_lod_clamp = static_cast<u16>(tic.min_lod_clamp.Value());
                view.tic_mip_lod_bias = static_cast<u16>(tic.mip_lod_bias.Value());
                // EDEN_NX2_TIC_LOD_TRACE=1: log each nonzero (clamp, bias) pair the first time.
                static const bool trace_tic_lod = [] {
                    const char* const env = std::getenv("EDEN_NX2_TIC_LOD_TRACE");
                    return env != nullptr && env[0] == '1';
                }();
                if (trace_tic_lod && (view.tic_min_lod_clamp != 0 || view.tic_mip_lod_bias != 0)) {
                    static std::set<u32> seen_tic_lods;
                    if (seen_tic_lods.insert(u32{view.tic_min_lod_clamp} << 16 |
                                             view.tic_mip_lod_bias)
                            .second) {
                        LOG_INFO(HW_GPU,
                                 "TIC LOD: min_lod_clamp={:#x} ({}) mip_lod_bias={:#x} ({}) "
                                 "compute={} tic={} gpu={:#x} format={} r={} g={} b={} a={} "
                                 "type={} size={}x{}x{} levels={} view_levels={}-{} raw={:016x}",
                                 view.tic_min_lod_clamp, TICEntry::MinLodClamp(view.tic_min_lod_clamp),
                                 view.tic_mip_lod_bias, TICEntry::MipLodBias(view.tic_mip_lod_bias),
                                 compute, view.index, tic.Address(),
                                 static_cast<u32>(tic.format.Value()),
                                 static_cast<u32>(tic.r_type.Value()),
                                 static_cast<u32>(tic.g_type.Value()),
                                 static_cast<u32>(tic.b_type.Value()),
                                 static_cast<u32>(tic.a_type.Value()),
                                 static_cast<u32>(tic.texture_type.Value()), tic.Width(),
                                 tic.Height(), tic.Depth(), tic.max_mip_level + 1,
                                 tic.res_min_mip_level.Value(), tic.res_max_mip_level.Value(),
                                 fmt::join(tic.raw, " "));
                    }
                }
                const ImageId image_id = slot_image_views[view.id].image_id;
                Image& image = slot_images[image_id];
                if (view.blacklist) {
                    ReplaceTrimmedStorage(image_id); // (first: the control flow stays as profiled)
                    ReplaceUnwrittenSparse(image_id, view.written);
                }
                // Read by texel or its size asked: a trimmed sampled texture goes whole (not a
                // sparse array, whose kept levels may hold GPU writes guest memory lacks).
                if (view.fetched) [[unlikely]] {
                    if (False(image.flags & ImageFlagBits::SparseLayers)) {
                        ReplaceTrimmedStorage(image_id);
                    } else if (True(image.flags & ImageFlagBits::TrimmedLevels)) {
                        // (Left trimmed: counted, the first ones logged.)
                        static u64 fetched_trimmed_arrays = 0;
                        if (++fetched_trimmed_arrays <= 32) {
                            LOG_WARNING(HW_GPU, "Trimmed sparse array {:#x} ({}x{}x{} format {}) is "
                                                "read by texel: left trimmed ({} so far)",
                                        image.gpu_addr, image.info.size.width,
                                        image.info.size.height, image.info.resources.layers,
                                        static_cast<u32>(image.info.format),
                                        fetched_trimmed_arrays);
                        }
                    }
                }
                if (True(image.flags & ImageFlagBits::UnwrittenSparse) &&
                    True(image.flags & ImageFlagBits::Remapped)) {
                    // Written since it was made without memory (a storage image this shader
                    // writes, a CPU write, an alias the GPU wrote): deleted, so the views are
                    // visited again and get a backed image.
                    if (True(image.flags & ImageFlagBits::Tracked)) {
                        UntrackImage(image, image_id);
                    }
                    UnregisterImage(image_id);
                    churn_reason = ChurnUnwrittenSparse;
                    DeleteImage(image_id);
                    prepared_full.clear();
                    continue;
                }
            }
            if (blacklist) {
                if (view.written && view.id != NULL_IMAGE_VIEW_ID) {
                    const ImageViewBase& image_view = slot_image_views[view.id];
                    auto& image = slot_images[image_view.image_id];
                    has_blacklisted |= ScaleDown(image);
                    image.scale_rating = 0;
                }
            }
        }
    } while (has_deleted_images || (blacklist && has_blacklisted));
    // For FeedbackKey: the flag and the render targets it was found against.
    feedback_fill_depth = samples_depth;
    feedback_fill_serial = render_targets_serial;
    // This pass's desc_id_cache_* counts and its samplers' (GetSamplerId runs before it).
    if (compute) {
        channel_state->compute_image_table.id_counts.Flush();
        channel_state->compute_sampler_table.id_counts.Flush();
    } else {
        channel_state->graphics_image_table.id_counts.Flush();
        channel_state->graphics_sampler_table.id_counts.Flush();
    }
    static const bool census = GpuCensus::On();
    if (census) [[unlikely]] {
        // EDEN_NX2_GPU_CENSUS: calls, views, and calls whose list (TIC index, view) is the
        // previous call's of the same kind (graphics or compute).
        auto& last = census_last_views[compute ? 1 : 0];
        const bool same = std::ranges::equal(
            views, last, [](const ImageViewInOut& view, const std::pair<u32, ImageViewId>& kept) {
                return view.index == kept.first && view.id == kept.second;
            });
        GpuCensus::Add(GpuCensus::Key::FivCalls, 1);
        GpuCensus::Add(GpuCensus::Key::FivViews, views.size());
        if (same) {
            GpuCensus::Add(GpuCensus::Key::FivSame, 1);
        } else {
            last.clear();
            for (const ImageViewInOut& view : views) {
                last.emplace_back(view.index, view.id);
            }
        }
    }
}

template <class P>
std::pair<GPUVAddr, u64> TextureCache<P>::ViewGuestRange(ImageViewId id) const noexcept {
    const ImageView& view = slot_image_views[id];
    if (view.IsBuffer()) {
        return {view.GpuAddr(), view.BufferSize()};
    }
    const Image& image = slot_images[view.image_id];
    return {image.gpu_addr, image.guest_size_bytes};
}

template <class P>
void TextureCache<P>::CheckFeedbackLoop(std::span<const ImageViewInOut> views) {
    FeedbackKey(views);
    if (rt_clip_hits != 0) [[unlikely]] {
        RtClipWidthFeedback(views);
    }
    if (!Settings::values.barrier_feedback_loops.GetValue()) {
        return;
    }

    if (render_targets_serial == last_feedback_loop_serial &&
        texture_bindings_serial == last_feedback_texture_serial) {
        if (last_feedback_loop_result) {
            runtime.BarrierFeedbackLoop();
        }
        return;
    }

    if (rt_active_mask == 0) {
        last_feedback_loop_serial = render_targets_serial;
        last_feedback_texture_serial = texture_bindings_serial;
        last_feedback_loop_result = false;
        return;
    }
    const u32 depth_bit = 1u << NUM_RT;
    const bool depth_active = (rt_active_mask & depth_bit) != 0;

    const bool requires_barrier = [&] {
        for (const auto& view : views) {
            if (!view.id) {
                continue;
            }

            {
                bool is_continue = false;
                for (size_t i = 0; i < 8; ++i)
                    is_continue |= (rt_active_mask & (1u << i)) && view.id == render_targets.color_buffer_ids[i];
                if (is_continue)
                    continue;
            }

            if (depth_active && view.id == render_targets.depth_buffer_id)
                continue;

            const ImageId view_image_id = slot_image_views[view.id].image_id;
            {
                bool is_continue = false;
                for (size_t i = 0; i < 8; ++i)
                    is_continue |= (rt_active_mask & (1u << i)) && view_image_id == rt_image_id[i];
                if (is_continue)
                    continue;
            }
            if (depth_active && view_image_id == rt_depth_image_id) {
                return true;
            }
        }

        return false;
    }();

    last_feedback_loop_serial = render_targets_serial;
    last_feedback_texture_serial = texture_bindings_serial;
    last_feedback_loop_result = requires_barrier;
    if (requires_barrier) {
        runtime.BarrierFeedbackLoop();
    }
}

template <class P>
[[gnu::noinline]] void TextureCache<P>::FeedbackKey(
    std::span<const ImageViewInOut> views) noexcept {
    // The cached answer holds while the render targets and FillImageViews' flag do: for given
    // targets it is "the depth image is no colour target" and the flag. The first draw whose
    // views were walked against other targets than the draw before always moves the serial
    // (that flag was for the old targets), so the next answer comes from the views.
    const bool moved = feedback_fill_depth != feedback_key_depth ||
                       feedback_fill_serial != feedback_key_serial;
    feedback_key_depth = feedback_fill_depth;
    feedback_key_serial = feedback_fill_serial;
    if (moved && FeedbackExact()) {
        ++texture_bindings_serial;
    }
    if (!FeedbackVerifyOn() || !Settings::values.barrier_feedback_loops.GetValue() ||
        render_targets_serial != last_feedback_loop_serial ||
        texture_bindings_serial != last_feedback_texture_serial) {
        return;
    }
    // CheckFeedbackLoop's walk, for the cached answer it is about to use.
    const bool depth_active = (rt_active_mask & (1u << NUM_RT)) != 0;
    const auto colour_target = [&](ImageViewId view_id, ImageId image_id) {
        for (size_t i = 0; i < NUM_RT; ++i) {
            if ((rt_active_mask & (1u << i)) != 0 &&
                (view_id == render_targets.color_buffer_ids[i] || image_id == rt_image_id[i])) {
                return true;
            }
        }
        return false;
    };
    const bool exact = rt_active_mask != 0 &&
                       std::ranges::any_of(views, [&](const ImageViewInOut& view) {
                           if (!view.id || (depth_active &&
                                            view.id == render_targets.depth_buffer_id)) {
                               return false;
                           }
                           const ImageId image_id = slot_image_views[view.id].image_id;
                           return !colour_target(view.id, image_id) && depth_active &&
                                  image_id == rt_depth_image_id;
                       });
    Nx2Perf::Add(Nx2Perf::Counter::FeedbackVerify);
    if (exact != last_feedback_loop_result) {
        Nx2Perf::Add(exact ? Nx2Perf::Counter::FeedbackVerifyMissed
                           : Nx2Perf::Counter::FeedbackVerifyNeedless);
    }
}

template <class P>
void TextureCache<P>::RtClipWidthFeedback(std::span<const ImageViewInOut> views) {
    // After the lookup: a clip-width target (another image than with its register shape, kept
    // in sync by alias copies) over a sampled level and layer would read what it writes. The
    // pre-check gives such targets back before the lookup: none may be left. One that is gets
    // blocked too, so the next draw's lookup takes its register shape.
    const auto overlaps = [](const SubresourceRange& a, const SubresourceRange& b) {
        return a.base.level < b.base.level + b.extent.levels &&
               b.base.level < a.base.level + a.extent.levels &&
               a.base.layer < b.base.layer + b.extent.layers &&
               b.base.layer < a.base.layer + a.extent.layers;
    };
    for (size_t index = 0; index <= NUM_RT; ++index) {
        const ImageViewId target = index < NUM_RT ? render_targets.color_buffer_ids[index]
                                                  : render_targets.depth_buffer_id;
        if (((rt_clip_hits >> index) & 1) == 0 || !target) {
            continue;
        }
        const ImageViewBase& bound = slot_image_views[target];
        const bool hit = std::ranges::any_of(views, [&](const ImageViewInOut& view) {
            if (!view.id || view.rejected) {
                return false;
            }
            const ImageViewBase& sampled = slot_image_views[view.id];
            return sampled.image_id == bound.image_id && overlaps(sampled.range, bound.range);
        });
        if (hit) {
            Nx2Perf::Add(Nx2Perf::Counter::RtClipWidthOverlapAfter);
            RtClipBlock(index);
            static u32 logged = 0;
            if (logged < 8) {
                ++logged;
                LOG_WARNING(HW_GPU,
                            "RT clip width: target {} format {} levels {}+{} layers {}+{} still "
                            "over a sampled view after the lookup",
                            index < NUM_RT ? fmt::format("color{}", index) : std::string{"depth"},
                            bound.format, bound.range.base.level, bound.range.extent.levels,
                            bound.range.base.layer, bound.range.extent.layers);
            }
        }
    }
}

template <class P>
bool TextureCache<P>::RtClipIsBlocked(const RtClipBlocked& key) {
    const auto it = std::ranges::find(rt_clip_feedback_blocked, key);
    if (it == rt_clip_feedback_blocked.end()) {
        return false;
    }
    std::rotate(it, it + 1, rt_clip_feedback_blocked.end());
    return true;
}

template <class P>
void TextureCache<P>::RtClipBlock(size_t index) {
    const auto& regs = maxwell3d->regs;
    const bool color = index < NUM_RT;
    const ImageInfo info = color ? ImageInfo(regs.rt[index], regs.anti_alias_samples_mode)
                                 : ImageInfo(regs.zeta, regs.zeta_size,
                                             regs.anti_alias_samples_mode);
    const RtClipBlocked key{
        .as_id = gpu_memory->GetID(),
        .gpu_addr = color ? regs.rt[index].Address() : regs.zeta.Address(),
        .format = info.format,
        .width = info.size.width,
        .height = info.size.height,
        .clip_width = u32{regs.surface_clip.width},
        .size = CalculateGuestSizeInBytes(info),
    };
    if (!RtClipIsBlocked(key)) {
        if (rt_clip_feedback_blocked.size() >= RtClipBlockedCap) {
            rt_clip_feedback_blocked.erase(rt_clip_feedback_blocked.begin());
        }
        rt_clip_feedback_blocked.push_back(key);
        Nx2Perf::counters.values[static_cast<size_t>(Nx2Perf::Counter::RtClipWidthBlocked)].store(
            rt_clip_feedback_blocked.size(), std::memory_order_relaxed);
    }
    auto& flags = maxwell3d->dirty.flags;
    flags[color ? Dirty::ColorBuffer0 + index : Dirty::ZetaBuffer] = true;
    flags[Dirty::RenderTargets] = true;
}

template <class P>
void TextureCache<P>::RtClipWidthPreCheck(std::span<const ImageViewInOut> views) {
    const auto overlaps = [](const SubresourceRange& a, const SubresourceRange& b) {
        return a.base.level < b.base.level + b.extent.levels &&
               b.base.level < a.base.level + a.extent.levels &&
               a.base.layer < b.base.layer + b.extent.layers &&
               b.base.layer < a.base.layer + a.extent.layers;
    };
    const auto& regs = maxwell3d->regs;
    auto& flags = maxwell3d->dirty.flags;
    // Which targets the lookup redoes (UpdateRenderTargets, RescaleRenderTargets): the dirty
    // ones (all with RenderTargetControl) under RenderTargets.
    const bool lookup = flags[Dirty::RenderTargets];
    const bool force = flags[Dirty::RenderTargetControl];
    u32 overlap = 0;
    bool disjoint = false;
    for (size_t index = 0; index <= NUM_RT; ++index) {
        const bool color = index < NUM_RT;
        const bool dirty = lookup && (force || flags[color ? Dirty::ColorBuffer0 + index
                                                           : Dirty::ZetaBuffer]);
        ImageId image_id{};
        SubresourceRange range{};
        std::optional<ImageInfo> info;
        GPUVAddr gpu_addr = 0;
        if (dirty) {
            // The image and subresource the clip-width lookup would take (FindColorBuffer,
            // FindDepthBuffer, FindRenderTargetView), looked up only.
            if (color) {
                if (index >= regs.rt_control.count || regs.rt[index].Address() == 0 ||
                    regs.rt[index].format == Tegra::RenderTargetFormat::NONE) {
                    continue;
                }
                gpu_addr = regs.rt[index].Address();
                info.emplace(regs.rt[index], regs.anti_alias_samples_mode);
            } else {
                if (!regs.zeta_enable || regs.zeta.Address() == 0) {
                    continue;
                }
                gpu_addr = regs.zeta.Address();
                info.emplace(regs.zeta, regs.zeta_size, regs.anti_alias_samples_mode);
            }
            const std::optional<ImageInfo> clip_info = RtClipWidthInfo(*info, gpu_addr, false);
            if (!clip_info) {
                continue;
            }
            ReplaceTrimmedAt(*clip_info, gpu_addr); // (not found below, as for a render target)
            image_id = FindImage(*clip_info, gpu_addr, RelaxedOptions{});
            if (!image_id) {
                continue;
            }
            const ImageBase& image = slot_images[image_id];
            if (!RtClipWidthLayoutFits(image, *info, gpu_addr)) {
                continue;
            }
            const std::optional<SubresourceBase> base =
                image.info.type == ImageType::Linear
                    ? std::optional<SubresourceBase>{SubresourceBase{.level = 0, .layer = 0}}
                    : image.TryFindBase(gpu_addr);
            if (!base) {
                continue;
            }
            range = SubresourceRange{
                .base = *base,
                .extent = {.levels = 1,
                           .layers = image.info.type == ImageType::e3D
                                         ? static_cast<s32>(clip_info->size.depth)
                                         : clip_info->resources.layers},
            };
        } else {
            // Stays bound: the clip-width view taken by an earlier lookup.
            const ImageViewId target = color ? render_targets.color_buffer_ids[index]
                                             : render_targets.depth_buffer_id;
            if (((rt_clip_hits >> index) & 1) == 0 || !target || target == NULL_IMAGE_VIEW_ID) {
                continue;
            }
            const ImageViewBase& bound = slot_image_views[target];
            image_id = bound.image_id;
            range = bound.range;
        }
        bool hit = false;
        for (const ImageViewInOut& view : views) {
            if (!view.id || view.rejected) {
                continue;
            }
            const ImageViewBase& sampled = slot_image_views[view.id];
            if (sampled.image_id != image_id) {
                continue;
            }
            if (overlaps(sampled.range, range)) {
                hit = true;
                break;
            }
            disjoint = true;
        }
        if (!hit) {
            continue;
        }
        overlap |= 1U << index;
        // Keyed by the registers (a bound target was taken with them: dirty would have looked
        // it up again).
        RtClipBlock(index);
        static u32 logged = 0;
        if (logged < 8) {
            ++logged;
            LOG_INFO(HW_GPU,
                     "RT clip width feedback: target {} format {} levels {}+{} layers {}+{} "
                     "given back before the lookup ({})",
                     color ? fmt::format("color{}", index) : std::string{"depth"},
                     slot_images[image_id].info.format,
                     range.base.level, range.extent.levels, range.base.layer, range.extent.layers,
                     dirty ? "would pick" : "bound");
        }
    }
    if (overlap != 0) {
        Nx2Perf::Add(Nx2Perf::Counter::RtClipWidthFeedbackOverlap);
    } else if (disjoint) {
        Nx2Perf::Add(Nx2Perf::Counter::RtClipWidthFeedbackDisjoint);
    }
}

template <class P>
typename P::Sampler* TextureCache<P>::GetSampler(u32 index, bool compute) {
    return &slot_samplers[GetSamplerId(index, compute)];
}

template <class P>
SamplerId TextureCache<P>::GetSamplerId(u32 index, bool compute) {
    auto& table = compute ? channel_state->compute_sampler_table : channel_state->graphics_sampler_table;
    if (index > table.current_limit) {
        LOG_DEBUG(HW_GPU, "Invalid sampler index={}", index);
        return NULL_SAMPLER_ID;
    }
    auto const map_index = index | (compute ? Common::SlotId::TAGGED_VALUE : 0);
    const bool is_new = table.Read(*gpu_memory, index);
    if (TexPrepVerify()) [[unlikely]] {
        TexPrepVerifyDescriptor(*gpu_memory, table, index);
    }
    if (!compute && Nx2Perf::DrawPrepStats()) {
        Nx2Perf::Add(Nx2Perf::Counter::DpSamplers);
        Nx2Perf::Add(Nx2Perf::Counter::DpSamplerNew, is_new ? 1 : 0);
    }
    if (is_new) {
        const TSCEntry descriptor = table.descriptors[index];
        auto const id = FindSampler(descriptor, compute);
        DescIdCacheStore(table, channel_state->sampler_ids, index, map_index, id);
        return id;
    }
    return DescIdCacheLoad(table, channel_state->sampler_ids, index, map_index, "sampler");
}

template <class P>
const typename P::Sampler& TextureCache<P>::GetSampler(SamplerId id) const noexcept {
    return slot_samplers[id];
}

template <class P>
typename P::Sampler& TextureCache<P>::GetSampler(SamplerId id) noexcept {
    return slot_samplers[id];
}

template <class P>
void TextureCache<P>::SynchronizeDescriptors(bool compute) {
    storage_writes_pending.clear(); // of a draw or dispatch that was not recorded
    if (compute) {
        const bool linked_tsc = kepler_compute->launch_description.linked_tsc;
        const u32 tic_limit = kepler_compute->regs.tic.limit;
        const u32 tsc_limit = linked_tsc ? tic_limit : kepler_compute->regs.tsc.limit;
        bool bindings_changed = false;
        if (channel_state->compute_sampler_table.Synchronize(kepler_compute->regs.tsc.Address(), tsc_limit))
            bindings_changed = true;
        if (channel_state->compute_image_table.Synchronize(kepler_compute->regs.tic.Address(), tic_limit))
            bindings_changed = true;
        if (bindings_changed) {
            ++texture_bindings_serial;
        }
    } else {
        const bool linked_tsc = maxwell3d->regs.sampler_binding == Tegra::Engines::Maxwell3D::Regs::SamplerBinding::ViaHeaderBinding;
        const u32 tic_limit = maxwell3d->regs.tex_header.limit;
        const u32 tsc_limit = linked_tsc ? tic_limit : maxwell3d->regs.tex_sampler.limit;
        bool bindings_changed = false;
        if (channel_state->graphics_sampler_table.Synchronize(maxwell3d->regs.tex_sampler.Address(), tsc_limit))
            bindings_changed = true;
        if (channel_state->graphics_image_table.Synchronize(maxwell3d->regs.tex_header.Address(), tic_limit))
            bindings_changed = true;
        if (bindings_changed) {
            ++texture_bindings_serial;
        }
    }
}

template <class P>
bool TextureCache<P>::RescaleRenderTargets() {
    auto& flags = maxwell3d->dirty.flags;
    u32 scale_rating = 0;
    bool rescaled = false;
    std::array<ImageId, NUM_RT> tmp_color_images{};
    ImageId tmp_depth_image{};
    bool redo_rt_clip = false;
    do {
        redo_rt_clip = false;
        flags[Dirty::RenderTargets] = false;

        has_deleted_images = false;
        // Render target control is used on all render targets, so force look ups when this one is
        // up
        const bool force = flags[Dirty::RenderTargetControl];
        flags[Dirty::RenderTargetControl] = false;

        scale_rating = 0;
        bool any_rescaled = false;
        bool can_rescale = true;
        const auto check_rescale = [&](ImageViewId view_id, ImageId& id_save) {
            if (view_id != NULL_IMAGE_VIEW_ID && view_id != ImageViewId{}) {
                const auto& view = slot_image_views[view_id];
                const auto image_id = view.image_id;
                id_save = image_id;
                auto& image = slot_images[image_id];
                can_rescale &= ImageCanRescale(image);
                any_rescaled |= True(image.flags & ImageFlagBits::Rescaled) ||
                                GetFormatType(image.info.format) != SurfaceType::ColorTexture;
                scale_rating = std::max<u32>(scale_rating, image.scale_tick <= frame_tick
                                                               ? image.scale_rating + 1U
                                                               : image.scale_rating);
            } else {
                id_save = CORRUPT_ID;
            }
        };
        for (size_t index = 0; index < NUM_RT; ++index) {
            ImageViewId& color_buffer_id = render_targets.color_buffer_ids[index];
            if (flags[Dirty::ColorBuffer0 + index] || force) {
                flags[Dirty::ColorBuffer0 + index] = false;
                BindRenderTarget(&color_buffer_id, FindColorBuffer(index));
            }
            check_rescale(color_buffer_id, tmp_color_images[index]);
        }
        if (flags[Dirty::ZetaBuffer] || force) {
            flags[Dirty::ZetaBuffer] = false;
            BindRenderTarget(&render_targets.depth_buffer_id, FindDepthBuffer());
        }
        check_rescale(render_targets.depth_buffer_id, tmp_depth_image);
        if (rt_clip_hits != 0 && !rt_clip_blocked && RtClipWidthShrinks()) [[unlikely]] {
            // RT clip width: this framebuffer looks its clip-width targets up again
            // with their register shapes.
            Nx2Perf::Add(Nx2Perf::Counter::RtClipWidthSkipFb, std::popcount(rt_clip_hits));
            rt_clip_blocked = true;
            for (size_t index = 0; index < NUM_RT; ++index) {
                if ((rt_clip_hits >> index) & 1) {
                    flags[Dirty::ColorBuffer0 + index] = true;
                }
            }
            if ((rt_clip_hits >> NUM_RT) & 1) {
                flags[Dirty::ZetaBuffer] = true;
            }
            redo_rt_clip = true;
            continue;
        }

        if (can_rescale) {
            rescaled = any_rescaled || scale_rating >= 2;
            const auto scale_up = [this](ImageId image_id) {
                if (image_id != CORRUPT_ID) {
                    Image& image = slot_images[image_id];
                    ScaleUp(image);
                }
            };
            if (rescaled) {
                for (size_t index = 0; index < NUM_RT; ++index) {
                    scale_up(tmp_color_images[index]);
                }
                scale_up(tmp_depth_image);
                scale_rating = 2;
            }
        } else {
            rescaled = false;
            const auto scale_down = [this](ImageId image_id) {
                if (image_id != CORRUPT_ID) {
                    Image& image = slot_images[image_id];
                    ScaleDown(image);
                }
            };
            for (size_t index = 0; index < NUM_RT; ++index) {
                scale_down(tmp_color_images[index]);
            }
            scale_down(tmp_depth_image);
            scale_rating = 1;
        }
    } while (has_deleted_images || redo_rt_clip);
    rt_clip_blocked = false;
    const auto set_rating = [this, scale_rating](ImageId image_id) {
        if (image_id != CORRUPT_ID) {
            Image& image = slot_images[image_id];
            image.scale_rating = scale_rating;
            if (image.scale_tick <= frame_tick) {
                image.scale_tick = frame_tick + 1;
            }
        }
    };
    for (size_t index = 0; index < NUM_RT; ++index) {
        set_rating(tmp_color_images[index]);
    }
    set_rating(tmp_depth_image);

    return rescaled;
}

template <class P>
void TextureCache<P>::UpdateRenderTargets(bool is_clear, bool writes_depth_stencil) {
    using namespace VideoCommon::Dirty;
    auto& flags = maxwell3d->dirty.flags;
    // EDEN_NX2_DS_READONLY_NOMOD (default on, =0 off): a draw that cannot write its
    // depth/stencil target (depth test or depth writes off, no stencil write) does not mark it
    // modified. A narrower alias sampled while it stays bound (a padded 864-wide depth target
    // sampled as 854) is then copied once after the last write, not before every such draw.
    static const bool ds_readonly_nomod = [] {
        const char* const value = std::getenv("EDEN_NX2_DS_READONLY_NOMOD");
        return value == nullptr || value[0] != '0';
    }();
    const bool ds_modified = is_clear || writes_depth_stencil || !ds_readonly_nomod;
    // rt_prepare: a target that waits to be zeroed (StaleGuest) is left to its pass's load op
    // (PrepareImage, ZeroPendingTargets).
    const auto prepare_targets = [&] {
        rt_prepare = true;
        SCOPE_EXIT {
            rt_prepare = false;
        };
        for (size_t index = 0; index < NUM_RT; ++index) {
            ImageViewId& color_buffer_id = render_targets.color_buffer_ids[index];
            PrepareImageView(color_buffer_id, true,
                             is_clear && IsFullClear(color_buffer_id, index));
        }
        const ImageViewId depth_buffer_id = render_targets.depth_buffer_id;
        PrepareImageView(depth_buffer_id, ds_modified,
                         is_clear && IsFullClear(depth_buffer_id, NUM_RT));
    };
    if (!flags[Dirty::RenderTargets]) {
        prepare_targets();
        return;
    }

    const VideoCommon::RenderTargets previous_render_targets = render_targets;
    const bool rescaled = RescaleRenderTargets();
    if (is_rescaling != rescaled) {
        flags[Dirty::RescaleViewports] = true;
        flags[Dirty::RescaleScissors] = true;
        is_rescaling = rescaled;
    }

    prepare_targets();
    const ImageViewId depth_buffer_id = render_targets.depth_buffer_id;

    rt_active_mask = 0;
    rt_image_id = {};
    for (size_t i = 0; i < rt_image_id.size(); ++i) {
        if (ImageViewId const view = render_targets.color_buffer_ids[i]; view) {
            rt_active_mask |= 1u << i;
            rt_image_id[i] = slot_image_views[view].image_id;
        }
    }
    if (depth_buffer_id) {
        rt_active_mask |= (1u << NUM_RT);
        rt_depth_image_id = slot_image_views[depth_buffer_id].image_id;
    } else {
        rt_depth_image_id = ImageId{};
    }

    for (size_t index = 0; index < NUM_RT; ++index) {
        render_targets.draw_buffers[index] = static_cast<u8>(maxwell3d->regs.rt_control.Map(index));
    }
    u32 up_scale = 1;
    u32 down_shift = 0;
    if (is_rescaling) {
        up_scale = Settings::values.resolution_info.up_scale;
        down_shift = Settings::values.resolution_info.down_shift;
    }
    render_targets.size = Extent2D{
        (maxwell3d->regs.surface_clip.width * up_scale) >> down_shift,
        (maxwell3d->regs.surface_clip.height * up_scale) >> down_shift,
    };
    render_targets.is_rescaled = is_rescaling;

    if (render_targets != previous_render_targets) {
        ++render_targets_serial;
    }

    flags[Dirty::DepthBiasGlobal] = true;
}

template <class P>
typename P::Framebuffer* TextureCache<P>::GetFramebuffer() {
    if (!last_framebuffer_id || last_framebuffer_serial != render_targets_serial) {
        last_framebuffer_id = GetFramebufferId(render_targets);
        last_framebuffer_serial = render_targets_serial;
    }
    Framebuffer& framebuffer = slot_framebuffers[last_framebuffer_id];
    if (rt_zero_pending) [[unlikely]] {
        ZeroPendingTargets(framebuffer);
    }
    return &framebuffer;
}

template <class P>
void TextureCache<P>::ZeroPendingTargets(Framebuffer& framebuffer) {
    rt_zero_pending = false;
    // The pass's load op clears the attached level and layer over the render area: the whole
    // image only when it is a single one the area covers (the runtime checks the area).
    std::array<ImageId, NUM_RT + 1> ids{};
    bool any = false;
    const auto pending = [&](ImageViewId view_id, size_t index) {
        if (!view_id) {
            return;
        }
        const ImageViewBase& view = slot_image_views[view_id];
        if (view.IsBuffer()) {
            return;
        }
        // Every bound target PrepareImage left unrefreshed: also one the guest wrote since
        // (no longer StaleGuest), which is uploaded below.
        if (True(slot_images[view.image_id].flags & ImageFlagBits::CpuModified)) {
            ids[index] = view.image_id;
            any = true;
        }
    };
    for (size_t index = 0; index < NUM_RT; ++index) {
        pending(render_targets.color_buffer_ids[index], index);
    }
    pending(render_targets.depth_buffer_id, NUM_RT);
    if (!any) {
        return;
    }
    // First the ones that cannot take the load op (an upload or a clear outside a pass would
    // realize clears parked before it in a pass of their own), then the load ops.
    std::array<Image*, NUM_RT + 1> images{};
    for (size_t index = 0; index < ids.size(); ++index) {
        if (!ids[index]) {
            continue;
        }
        Image& image = slot_images[ids[index]];
        bool on_load = false;
        if constexpr (requires { runtime.CanZeroOnLoad(framebuffer, image, index); }) {
            on_load = True(image.flags & ImageFlagBits::StaleGuest) &&
                      image.aliased_images.empty() && image.info.type == ImageType::e2D &&
                      image.info.resources.levels == 1 && image.info.resources.layers == 1 &&
                      runtime.CanZeroOnLoad(framebuffer, image, index);
        }
        if (on_load) {
            images[index] = &image;
        } else {
            RefreshContents(image, ids[index]);
        }
    }
    u32 on_load = 0;
    if constexpr (requires { runtime.ZeroOnLoad(framebuffer, images); }) {
        on_load = runtime.ZeroOnLoad(framebuffer, images);
    }
    for (size_t index = 0; index < ids.size(); ++index) {
        if (images[index] == nullptr) {
            continue;
        }
        Image& image = *images[index];
        if (((on_load >> index) & 1) == 0) {
            RefreshContents(image, ids[index]);
            continue;
        }
        image.flags &= ~(ImageFlagBits::CpuModified | ImageFlagBits::FirstUse);
        if (False(image.flags & ImageFlagBits::Tracked)) {
            TrackImage(image, ids[index]);
        }
        ++stale_zero_loads;
    }
}

template <class P>
ImageViewId TextureCache<P>::LookupImageView(u32 index, bool compute, bool& tic_new) {
    auto& table = compute ? channel_state->compute_image_table : channel_state->graphics_image_table;
    tic_new = false;
    if (index > table.current_limit) {
        LOG_DEBUG(HW_GPU, "Invalid image view index={}", index);
        return NULL_IMAGE_VIEW_ID;
    }
    auto const map_index = index | (compute ? Common::SlotId::TAGGED_VALUE : 0);
    // Is new (on the tegra engine side)?
    const bool is_new = table.Read(*gpu_memory, index);
    if (TexPrepVerify()) [[unlikely]] {
        TexPrepVerifyDescriptor(*gpu_memory, table, index);
    }
    if (!compute && Nx2Perf::DrawPrepStats()) {
        Nx2Perf::Add(Nx2Perf::Counter::DpTexTicNew, is_new ? 1 : 0);
    }
    if (is_new) {
        tic_new = true;
        const TICEntry descriptor = table.descriptors[index];
        static const bool trace_native_image = std::getenv("EDEN_NX2_IMAGE_TRACE") != nullptr;
        static u32 native_image_traces{};
        if (trace_native_image && descriptor.Width() == 3840 && descriptor.Height() == 2160 &&
            native_image_traces < 64) {
            ++native_image_traces;
            const auto physical = gpu_memory->GpuToCpuAddress(descriptor.Address(), 512);
            LOG_INFO(HW_GPU,
                     "Native sampled image: channel={} compute={} tic={} gpu={:#x} physical={:#x} "
                     "block_linear={} block_height={} raw={:016x}",
                     current_channel_id, compute, index, descriptor.Address(),
                     physical.value_or(0), descriptor.IsBlockLinear(), descriptor.block_height.Value(),
                     fmt::join(descriptor.raw, " "));
        }
        if (IsValidEntry(*gpu_memory, descriptor)) {
            // Is new (registered view) on the texture cache side?
            const auto [pair, is_new_tc] = channel_state->image_views.try_emplace(descriptor);
            if (is_new_tc)
                pair->second = CreateImageView(descriptor);
            DescIdCacheStore(table, channel_state->image_view_ids, index, map_index,
                             pair->second);
            return pair->second;
        }
        DescIdCacheStore(table, channel_state->image_view_ids, index, map_index,
                         NULL_IMAGE_VIEW_ID);
        return NULL_IMAGE_VIEW_ID;
    }
    return DescIdCacheLoad(table, channel_state->image_view_ids, index, map_index, "image view");
}

template <class P>
ImageViewId TextureCache<P>::VisitImageView(u32 index, bool compute) {
    const auto& table =
        compute ? channel_state->compute_image_table : channel_state->graphics_image_table;
    if (const u32 header = Tegra::Texture::TextureHeaderIndex(index, table.current_limit,
                                                              gpu_memory->UsesNativeTiling());
        header != index) [[unlikely]] {
        Nx2Perf::Add(Nx2Perf::Counter::TexHeaderOffsetRemaps);
        index = header;
    }
    bool tic_new;
    const ImageViewId image_view_id = LookupImageView(index, compute, tic_new);
    PrepareImageView(image_view_id, false, false);
    return image_view_id;
}

template <class P>
FramebufferId TextureCache<P>::GetFramebufferId(const RenderTargets& key) {
    const auto [pair, is_new] = framebuffers.try_emplace(key);
    FramebufferId& framebuffer_id = pair->second;
    if (!is_new) {
        return framebuffer_id;
    }
    std::array<ImageView*, NUM_RT> color_buffers;
    std::ranges::transform(key.color_buffer_ids, color_buffers.begin(), [this](ImageViewId id) {
        return id ? &slot_image_views[id] : nullptr;
    });
    ImageView* const depth_buffer = key.depth_buffer_id ? &slot_image_views[key.depth_buffer_id] : nullptr;
    runtime.FlushDeferredClear();
    framebuffer_id = slot_framebuffers.insert(runtime, color_buffers, depth_buffer, key);
    return framebuffer_id;
}

template <class P>
void TextureCache<P>::WriteMemory(DAddr cpu_addr, size_t size) {
#ifdef NX2_COH_DIAG
    if (RemapDiag::enabled && RemapDiag::TakeDevice(cpu_addr, size)) {
        ForEachImageInRegion(cpu_addr, size, [&](ImageId, Image& image) {
            RemapDiag::Observe(RemapDiag::Device, image, cpu_addr, size, frame_tick,
                               IsDownloadable(image), ContentsSuperseded(image));
        });
    }
#endif
    // EDEN_NX2_COH: a hand-over funnel, as BufferCache::WriteMemory (Coh::t_edge_reason)
    ++Coh::t_edge_reason;
    ForgetGpuDropped(cpu_addr, size);
    ForEachImageInRegion(cpu_addr, size, [this, cpu_addr, size](ImageId image_id, Image& image) {
        if (CohDir::settle && (image.coh_open_download || image.coh_download_batches)) {
            // Store publication stays immediate. Only defer this image's legacy dirty mark.
            const u64 lo = (std::max)(image.cpu_addr, cpu_addr);
            const u64 hi = (std::min<u64>)(image.cpu_addr + image.guest_size_bytes, cpu_addr + size);
            if (lo < hi) {
                image.coh_deferred_marks.emplace_back(lo, hi);
            }
            return;
        }
        MarkCpuImage(image_id, image, cpu_addr, size);
    });
    --Coh::t_edge_reason;
}

template <class P>
void TextureCache<P>::FinishQueuedImage(ImageId id, Image& image, bool retained) {
    if (!CohDir::settle || --image.coh_download_batches || image.coh_open_download) {
        return;
    }
    const u64 handle = reinterpret_cast<u64>(image.Handle());
    if (retained) {
        image.coh_slot = nullptr;
        CohDir::ProdImageDead(handle);
        CohCensus::ImageDead(handle);
        return;
    }
    ++Coh::t_edge_reason;
    for (const auto& [begin, end] : image.coh_deferred_marks) {
        for (const auto& run : CohDir::CurrentCpuMarks(handle, begin, end)) {
            MarkCpuImage(id, image, run.begin, run.end - run.begin);
        }
    }
    image.coh_deferred_marks.clear();
    --Coh::t_edge_reason;
}

template <class P>
void TextureCache<P>::MarkCpuImage(ImageId image_id, Image& image, DAddr cpu_addr, size_t size) {
    // Guest data newer than the GPU writes that superseded it: not garbage any more.
    image.flags &= ~ImageFlagBits::Overwritten;
    if (True(image.flags & ImageFlagBits::StaleGuest)) {
        // The guest writes the range after all: its memory counts again.
        image.flags &= ~ImageFlagBits::StaleGuest;
        if (True(image.flags & ImageFlagBits::CpuModified)) {
            // Before the image's first use: uploaded then.
            ++stale_guest_writes;
            if (True(image.flags & ImageFlagBits::Tracked)) {
                UntrackImage(image, image_id);
            }
            return;
        }
    }
    if (True(image.flags & ImageFlagBits::UnwrittenSparse)) {
        // Written at last: a backed image replaces it where it is used next.
        image.flags |= ImageFlagBits::CpuModified | ImageFlagBits::Remapped;
        return;
    }
    if (UploadsByLayer(image)) {
        MarkLayersWritten(image, cpu_addr, size);
        return;
    }
    if (MarkPartialWrite(image, cpu_addr, size)) {
        return;
    }
    if (True(image.flags & ImageFlagBits::CpuModified)) {
        return;
    }
    image.flags |= ImageFlagBits::CpuModified;
    if (True(image.flags & ImageFlagBits::Tracked)) {
        UntrackImage(image, image_id);
    }
}

template <class P>
bool TextureCache<P>::AnyGpuModifiedIn(DAddr cpu_addr, size_t size) {
    bool any = false;
    ForEachImageInRegion(cpu_addr, size, [&](ImageId, Image& image) {
        any |= True(image.flags & ImageFlagBits::GpuModified);
    });
    return any;
}

template <class P>
void TextureCache<P>::NoteFenceWrite(GPUVAddr gpu_addr, size_t size) {
    const std::optional<DAddr> addr =
        gpu_memory != nullptr ? gpu_memory->GpuToCpuAddress(gpu_addr) : std::nullopt;
    std::scoped_lock lock{fence_write_mutex};
    if (!addr || gpu_memory->MaxContinuousRange(gpu_addr, size) < size) {
        ++fence_write_unknown_uncommitted;
        ++fence_write_unknown;
        return;
    }
    fence_writes_uncommitted.emplace_back(*addr, *addr + size);
}

template <class P>
void TextureCache<P>::CommitFenceWrites() {
    std::scoped_lock lock{fence_write_mutex};
    fence_writes_committed.emplace_back(std::move(fence_writes_uncommitted));
    fence_writes_uncommitted.clear();
    fence_write_unknown_committed.push_back(std::exchange(fence_write_unknown_uncommitted, 0));
}

template <class P>
void TextureCache<P>::PopFenceWrites() {
    std::scoped_lock lock{fence_write_mutex};
    if (fence_writes_committed.empty()) {
        return;
    }
    fence_writes_committed.pop_front();
    fence_write_unknown -= fence_write_unknown_committed.front();
    fence_write_unknown_committed.pop_front();
}

template <class P>
void TextureCache<P>::DirectWriteMemory(DAddr cpu_addr, size_t size) {
    ForgetGpuDropped(cpu_addr, size);
    bool conflict = false;
    ForEachImageInRegion(cpu_addr, size, [&](ImageId, Image& image) {
        // Guest memory there is written now (EDEN_NX2_TC_STALE_SKIP): uploaded, not zeroed.
        image.flags &= ~ImageFlagBits::StaleGuest;
        if (True(image.flags & ImageFlagBits::GpuModified)) {
            conflict = true;
        }
    });
    if (conflict) {
        Nx2Perf::Add(Nx2Perf::Counter::DirectTexConflict);
        CohDirectWriteConflict(cpu_addr, size); // EDEN_NX2_COH_CENSUS: names the pair
        ForEachImageInRegion(cpu_addr, size, [&](ImageId image_id, Image& image) {
            if (False(image.flags & ImageFlagBits::GpuModified) &&
                False(image.flags & ImageFlagBits::CpuModified)) {
                Nx2Perf::Add(Nx2Perf::Counter::DirectTexInvalidate);
                image.flags |= ImageFlagBits::CpuModified;
                if (True(image.flags & ImageFlagBits::Tracked)) {
                    UntrackImage(image, image_id);
                }
            }
        });
        return;
    }
    bool any = false;
    ForEachImageInRegion(cpu_addr, size, [&](ImageId, Image& image) {
        any |= False(image.flags & ImageFlagBits::CpuModified);
    });
    if (any) {
        Nx2Perf::Add(Nx2Perf::Counter::DirectTexInvalidate);
        WriteMemory(cpu_addr, size);
    }
}

template <class P>
bool TextureCache<P>::IsDownloadable(const ImageBase& image) const noexcept {
    return image.IsSafeGpuCopy() && CanDownloadLayout(image);
}

template <class P>
bool TextureCache<P>::CanDownloadLayout(const ImageBase& image) const noexcept {
    if (True(image.flags & (ImageFlagBits::Unbacked | ImageFlagBits::TrimmedLevels))) {
        return false;
    }
    if (image.info.num_samples == 1) {
        return true;
    }
    if constexpr (P::HAS_MSAA_DOWNLOADS) {
        return runtime.CanDownloadMsaa(image.info);
    } else {
        return false;
    }
}

template <class P>
void TextureCache<P>::DownloadMemory(DAddr cpu_addr, size_t size) {
    boost::container::small_vector<ImageId, 16> images;
    ForEachImageInRegion(cpu_addr, size, [this, &images](ImageId image_id, ImageBase& image) {
        // Not one newer GPU writes replaced: their images are written back after it below, or
        // were already (it would put its old bytes over theirs).
        if (!IsDownloadable(image) || ContentsSuperseded(image)) {
            return;
        }
        if (image.skipped_tick != 0 && image.skipped_tick + 2 >= frame_tick) [[unlikely]] {
            // Async shader building dropped a draw into it lately: the guest may read a gap.
            Nx2Diag::Note(Nx2Diag::Counter::UnbuiltSkipReadback, [&] {
                return fmt::format("guest read of image {:#x} ({}x{}) {} frames after a dropped "
                                   "draw into it", image.gpu_addr, image.info.size.width,
                                   image.info.size.height, frame_tick - image.skipped_tick);
            });
        }
        images.push_back(image_id);
    });
    if (images.empty()) {
        return;
    }
    // An older GPU-written image that shares bytes with one of them and is not proven
    // overwritten goes with them (and before, by the order below), also outside the range read:
    // written back later, by the collector, it would put its old bytes over theirs. (Before,
    // the collector deleted such images without a write-back, by their BadOverlap flag.)
    for (size_t index = 0; index < images.size() && images.size() < 64; ++index) {
        const ImageBase& image = slot_images[images[index]];
        for (const ImageId overlap_id : image.overlapping_images) {
            const ImageBase& overlap = slot_images[overlap_id];
            // (Not a sparse one: its write-back can fail on an unbacked block, which only the
            // collector handles, keeping the image for a later pass.)
            if (overlap.modification_tick < image.modification_tick && IsDownloadable(overlap) &&
                False(overlap.flags & ImageFlagBits::Sparse) && !ContentsSuperseded(overlap) &&
                std::ranges::find(images, overlap_id) == images.end()) {
                images.push_back(overlap_id);
            }
        }
    }
    // Written back below, oldest first. What they overwrote stays overwritten (all marks before
    // the first of them stops being evidence).
    for (const ImageId image_id : images) {
        KeepSupersession(slot_images[image_id]);
    }
    if (!CohDir::settle) {
        for (const ImageId image_id : images) {
            slot_images[image_id].flags &= ~ImageFlagBits::GpuModified;
        }
    }
    std::ranges::sort(images, [this](ImageId lhs, ImageId rhs) {
        return slot_images[lhs].modification_tick < slot_images[rhs].modification_tick;
    });
    if (gpu_memory->UsesNativeTiling()) {
        const bool accurate = Settings::IsGPULevelHigh();
        static std::array<u32, 2> reports{};
        for (const ImageId image_id : images) {
            if (reports[accurate] >= 64) {
                break;
            }
            ++reports[accurate];
            const Image& image = slot_images[image_id];
            u32 newer_unselected_gpu_overlaps = 0;
            u32 cpu_modified_overlaps = 0;
            ForEachImageInRegion(image.cpu_addr, image.guest_size_bytes,
                                 [&](ImageId other_id, ImageBase& other) {
                if (other_id == image_id) {
                    return;
                }
                cpu_modified_overlaps += True(other.flags & ImageFlagBits::CpuModified);
                if (other.modification_tick > image.modification_tick &&
                    True(other.flags & ImageFlagBits::GpuModified) &&
                    std::ranges::find(images, other_id) == images.end()) {
                    ++newer_unselected_gpu_overlaps;
                }
            });
            const auto mapped_first = gpu_memory->GpuToCpuAddress(image.gpu_addr);
            LOG_INFO(Render_Vulkan,
                     "Native texture readback: accurate={}, report={}, request={:#x}+{}, gpu={:#x}, "
                     "cpu={:#x}, mapped_first={:#x}, bytes={}, flags={:#x}, tick={}, type={}, format={}, "
                     "dimensions={}x{}x{}, levels={}, layers={}, spacing={}, layer_stride={}, "
                     "newer_unselected_gpu_overlaps={}, cpu_modified_overlaps={}",
                     accurate, reports[accurate], cpu_addr, size, image.gpu_addr, image.cpu_addr,
                     mapped_first.value_or(0), image.guest_size_bytes,
                     static_cast<u32>(image.flags), image.modification_tick,
                     static_cast<u32>(image.info.type), static_cast<u32>(image.info.format),
                     image.info.size.width, image.info.size.height, image.info.size.depth,
                     image.info.resources.levels, image.info.resources.layers,
                     image.info.tile_width_spacing, image.info.layer_stride,
                     newer_unselected_gpu_overlaps, cpu_modified_overlaps);
        }
    }
    static const bool batch_downloads = [] {
        const char* value = std::getenv("EDEN_NX2_TEXTURE_DOWNLOAD_BATCH");
        return value != nullptr && value[0] == '1' && value[1] == '\0';
    }();
    if (batch_downloads && gpu_memory->UsesNativeTiling()) {
        constexpr size_t MaxBatchBytes = 64_MiB;
        for (size_t first = 0; first < images.size();) {
            size_t last = first;
            size_t batch_bytes = 0;
            while (last < images.size()) {
                const size_t bytes =
                    Common::AlignUp(slot_images[images[last]].unswizzled_size_bytes, 64);
                if (last != first && bytes > MaxBatchBytes - batch_bytes) {
                    break;
                }
                batch_bytes += bytes;
                ++last;
                if (batch_bytes >= MaxBatchBytes) {
                    break;
                }
            }
            static u32 batch_reports{};
            if (batch_reports < 8) {
                ++batch_reports;
                LOG_INFO(Render_Vulkan, "Experimental texture readback batch: images={}, bytes={}",
                         last - first, batch_bytes);
            }
            auto map = runtime.DownloadStagingBuffer(batch_bytes);
            std::vector<CohDir::Ticket> tickets(CohDir::on ? last - first : 0);
            const CohDir::Ticket none;
            for (size_t i = first; i < last; ++i) {
                Image& image = slot_images[images[i]];
                const auto copies = FullDownloadCopies(image.info);
                if (CohDir::on) {
                    tickets[i - first] = CohDir::CaptureTicket(CohDir::Path::ImageSync,
                        reinterpret_cast<u64>(image.Handle()), image.cpu_addr,
                        image.cpu_addr + image.guest_size_bytes);
                }
                image.DownloadMemory(map, copies);
                map.offset += Common::AlignUp(image.unswizzled_size_bytes, 64);
            }
            if (!runtime.Finish()) [[unlikely]] {
                return;
            }
            size_t offset = 0;
            for (size_t i = first; i < last; ++i) {
                Image& image = slot_images[images[i]];
                const auto copies = FullDownloadCopies(image.info);
                if (WriteBackImage(image, copies, map.mapped_span.subspan(
                                                      offset, image.unswizzled_size_bytes),
                                   CohDir::on ? tickets[i - first] : none) &&
                    False(image.flags & ImageFlagBits::Sparse)) {
                    NoteWrittenBack(image.cpu_addr, image.guest_size_bytes);
                }
                offset += Common::AlignUp(image.unswizzled_size_bytes, 64);
            }
            first = last;
        }
    } else {
        for (const ImageId image_id : images) {
            Image& image = slot_images[image_id];
            auto map = runtime.DownloadStagingBuffer(image.unswizzled_size_bytes);
            const auto copies = FullDownloadCopies(image.info);
            const auto ticket = CohDir::CaptureTicket(CohDir::Path::ImageSync,
                reinterpret_cast<u64>(image.Handle()), image.cpu_addr, image.cpu_addr + image.guest_size_bytes);
            image.DownloadMemory(map, copies);
            if (!runtime.Finish()) [[unlikely]] {
                return;
            }
            if (WriteBackImage(image, copies, map.mapped_span, ticket) &&
                False(image.flags & ImageFlagBits::Sparse)) {
                NoteWrittenBack(image.cpu_addr, image.guest_size_bytes);
            }
        }
    }
}

template <class P>
typename TextureCache<P>::GuestImageFacts TextureCache<P>::GuestImageAt(GPUVAddr gpu_addr) {
    ImageId best{};
    ForEachImageInRegionGPU(channel_state->gpu_memory.GetID(), gpu_addr, 1,
                            [&](ImageId id, Image& image) {
        if (image.gpu_addr == gpu_addr &&
            (!best || image.modification_tick > slot_images[best].modification_tick)) {
            best = id;
        }
    });
    if (!best) {
        return {};
    }
    const Image& image = slot_images[best];
    return GuestImageFacts{
        .found = true,
        .cpu_addr = image.cpu_addr,
        .guest_size = image.guest_size_bytes,
        .width = image.info.size.width,
        .height = image.info.size.height,
        .levels = static_cast<u32>(image.info.resources.levels),
        .layers = static_cast<u32>(image.info.resources.layers),
        .type = image.info.type,
        .format = image.info.format,
        .flags = image.flags,
        .info = &image.info,
    };
}

template <class P>
typename TextureCache<P>::GuestImageFacts TextureCache<P>::ColorTargetImage(u32 slot) {
    if (slot >= NUM_RT) {
        return {};
    }
    const ImageViewId view_id = render_targets.color_buffer_ids[slot];
    if (!view_id || view_id == NULL_IMAGE_VIEW_ID) {
        return {};
    }
    const ImageViewBase& view = slot_image_views[view_id];
    if (view.IsBuffer() || !view.image_id) {
        return {};
    }
    const Image& image = slot_images[view.image_id];
    return GuestImageFacts{
        .found = true,
        .cpu_addr = image.cpu_addr,
        .guest_size = image.guest_size_bytes,
        .width = image.info.size.width,
        .height = image.info.size.height,
        .levels = static_cast<u32>(image.info.resources.levels),
        .layers = static_cast<u32>(image.info.resources.layers),
        .type = image.info.type,
        .format = image.info.format,
        .flags = image.flags,
        .info = &image.info,
    };
}

template <class P>
std::string TextureCache<P>::Nx2HostImages(GPUVAddr gpu_addr, u64 size) {
    std::scoped_lock lock{mutex};
    std::string list = "[";
    ForEachImageInRegionGPU(channel_state->gpu_memory.GetID(), gpu_addr, std::max<u64>(size, 1),
                            [&](ImageId, Image& image) {
        list += fmt::format(R"({}["{:x}",{},{},{},{},{},{},"{:x}"])", list.size() > 1 ? "," : "",
                            image.gpu_addr, image.info.size.width, image.info.size.height,
                            image.info.size.depth, static_cast<u32>(image.info.format),
                            image.guest_size_bytes, image.modification_tick,
                            static_cast<u32>(image.flags));
    });
    return list + "]";
}

template <class P>
std::string TextureCache<P>::Nx2HostDumpImage(GPUVAddr gpu_addr, std::vector<u8>& out,
                                              u32 want_id, u32* chosen_id) {
    std::scoped_lock lock{mutex};
    ImageId best{};
    ForEachImageInRegionGPU(channel_state->gpu_memory.GetID(), gpu_addr, 1,
                            [&](ImageId id, Image& image) {
        if (image.gpu_addr != gpu_addr || (best && best.index == want_id)) {
            return;
        }
        if (!best || id.index == want_id ||
            image.modification_tick > slot_images[best].modification_tick) {
            best = id;
        }
    });
    if (!best) {
        return {};
    }
    if (chosen_id != nullptr) {
        *chosen_id = best.index;
    }
    Image& image = slot_images[best];
    const auto copies = FullDownloadCopies(image.info);
    BufferImageCopy level0 = copies[0];
    level0.buffer_offset = 0;
    auto map = runtime.DownloadStagingBuffer(level0.buffer_size);
    image.DownloadMemory(map, std::span{&level0, 1});
    if (!runtime.Finish()) [[unlikely]] {
        return {};
    }
    out.assign(map.mapped_span.begin(), map.mapped_span.begin() + level0.buffer_size);
    return fmt::format(R"("w":{},"h":{},"layers":{},"fmt":{},"row":{},"rows":{},"bytes":{},)"
                       R"("tick":{},"flags":"{:x}","id":{})",
                       level0.image_extent.width, level0.image_extent.height,
                       level0.image_subresource.num_layers, static_cast<u32>(image.info.format),
                       level0.buffer_row_length, level0.buffer_image_height, level0.buffer_size,
                       image.modification_tick, static_cast<u32>(image.flags), best.index);
}

template <class P>
std::optional<VideoCore::RasterizerDownloadArea> TextureCache<P>::GetFlushArea(DAddr cpu_addr,
                                                                               u64 size) {
    std::optional<VideoCore::RasterizerDownloadArea> area{};
    ForEachImageInRegion(cpu_addr, size, [&](ImageId, ImageBase& image) {
        if (True(image.flags & ImageFlagBits::Tracked)) {
            CacheTrackingDiagnostics::Record(CacheTrackingDiagnostics::Event::TextureTrackedRead,
                                              cpu_addr, size, image.cpu_addr, image.guest_size_bytes);
            if (!image.partial_dirty_pages.empty() || !image.partial_remapped.empty()) {
                CacheTrackingDiagnostics::Record(CacheTrackingDiagnostics::Event::TexturePartialRead,
                                                  cpu_addr, size, image.cpu_addr, image.guest_size_bytes);
            }
        }
        if (False(image.flags & ImageFlagBits::GpuModified)) {
            return;
        }
        if (!area) {
            area.emplace();
            area->start_address = cpu_addr;
            area->end_address = cpu_addr + size;
            area->preemtive = true;
        }
        area->start_address = (std::min)(area->start_address, image.cpu_addr);
        area->end_address = (std::max)(area->end_address, image.cpu_addr_end);
        for (auto image_view_id : image.image_view_ids) {
            auto& image_view = slot_image_views[image_view_id];
            image_view.flags |= ImageViewFlagBits::PreemtiveDownload;
        }
        area->preemtive &= image.info.forced_flushed;
        image.info.forced_flushed = true;
    });
    return area;
}

template <class P>
void TextureCache<P>::UnmapMemory(DAddr cpu_addr, size_t size) {
    boost::container::small_vector<ImageId, 16> deleted_images;
    ForEachImageInRegion(cpu_addr, size, [&](ImageId id, Image&) { deleted_images.push_back(id); });
    for (const ImageId id : deleted_images) {
        Image& image = slot_images[id];
#ifdef NX2_COH_DIAG
        if (RemapDiag::enabled) {
            RemapDiag::Observe(RemapDiag::Delete, image, cpu_addr, size, frame_tick,
                               IsDownloadable(image), ContentsSuperseded(image));
        }
#endif
        if (True(image.flags & ImageFlagBits::Tracked)) {
            UntrackImage(image, id);
        }
        UnregisterImage(id);
        churn_reason = ChurnUnmap;
        DeleteImage(id);
    }
    ForgetGpuDropped(cpu_addr, size);
}

template <class P>
void TextureCache<P>::UnmapGPUMemory(size_t as_id, GPUVAddr gpu_addr, size_t size) {
    if (!rt_clip_feedback_blocked.empty()) [[unlikely]] {
        // RT clip width: a later mapping there is other memory.
        // Any overlap with the target's range (a partial unmap too).
        std::erase_if(rt_clip_feedback_blocked, [&](const RtClipBlocked& blocked) {
            return blocked.as_id == as_id && blocked.gpu_addr < gpu_addr + size &&
                   gpu_addr < blocked.gpu_addr + (std::max<u64>)(blocked.size, 1);
        });
        Nx2Perf::counters.values[static_cast<size_t>(Nx2Perf::Counter::RtClipWidthBlocked)].store(
            rt_clip_feedback_blocked.size(), std::memory_order_relaxed);
    }
    boost::container::small_vector<ImageId, 16> deleted_images;
    ForEachImageInRegionGPU(as_id, gpu_addr, size,
                            [&](ImageId id, Image&) { deleted_images.push_back(id); });
    for (const ImageId id : deleted_images) {
        Image& image = slot_images[id];
        image.flags &= ~ImageFlagBits::StaleGuest; // other memory is mapped there now
#ifdef NX2_COH_DIAG
        if (NoteTileRemap(image, gpu_addr, size)) {
            if (RemapDiag::enabled) ++RemapDiag::tile;
            continue;
        }
        if (MarkPartialRemap(image, *GetFromID(as_id), gpu_addr, size)) {
            if (RemapDiag::enabled) ++RemapDiag::partial;
            continue;
        }
        if (RemapDiag::enabled && False(image.flags & ImageFlagBits::Remapped)) {
            RemapDiag::Observe(RemapDiag::Notice, image, gpu_addr, size, frame_tick,
                               IsDownloadable(image), ContentsSuperseded(image));
        }
#else
        if (NoteTileRemap(image, gpu_addr, size) ||
            MarkPartialRemap(image, *GetFromID(as_id), gpu_addr, size)) {
            continue;
        }
#endif
        if (False(image.flags & ImageFlagBits::CpuModified)) {
            image.flags |= ImageFlagBits::CpuModified;
            if (True(image.flags & ImageFlagBits::Tracked)) {
                UntrackImage(image, id);
            }
        }
        image.dirty_layers.clear(); // all of it
        if (True(image.flags & ImageFlagBits::Remapped)) {
            continue;
        }
        image.flags |= ImageFlagBits::Remapped;
    }
}

// A 2D-engine copy between two 3D surfaces names one depth slice by its address inside the
// volume (upstream: The Duskbloods network test copies its 16x16x16 grading table slice by
// slice). Copy that slice of the cached 3D images when both exist with the surface's size and
// format and are plain images (not rescaled, unbacked or sparse); otherwise the generic path
// treats each slice as its own 2D image.
template <class P>
bool TextureCache<P>::CopyVolumeSlice(const Tegra::Engines::Fermi2D::Surface& dst,
                                      const Tegra::Engines::Fermi2D::Surface& src,
                                      const Tegra::Engines::Fermi2D::Config& copy) {
    using Tegra::Engines::Fermi2D;
    const auto is_volume = [](const Fermi2D::Surface& surface) {
        return surface.depth > 1 && surface.linear == Fermi2D::MemoryLayout::BlockLinear &&
               surface.layer == 0;
    };
    const bool whole_slice = copy.src_x0 == 0 && copy.src_y0 == 0 && copy.dst_x0 == 0 &&
                             copy.dst_y0 == 0 && copy.src_x1 == static_cast<s32>(src.width) &&
                             copy.src_y1 == static_cast<s32>(src.height) &&
                             copy.dst_x1 == static_cast<s32>(dst.width) &&
                             copy.dst_y1 == static_cast<s32>(dst.height);
    if (!is_volume(src) || !is_volume(dst) || !whole_slice || src.format != dst.format ||
        src.width != dst.width || src.height != dst.height) {
        return false;
    }
    const auto format = VideoCore::Surface::TryPixelFormatFromRenderTargetFormat(src.format);
    if (!format) {
        return false;
    }
    struct Slice {
        ImageId id;
        s32 depth;
    };
    const auto find_slice = [&](const Fermi2D::Surface& surface) -> std::optional<Slice> {
        std::optional<Slice> found;
        const GPUVAddr address = surface.Address();
        ForEachImageInRegionGPU(channel_state->gpu_memory.GetID(), address, 1,
                                [&](ImageId id, Image& image) {
            if (image.info.type != ImageType::e3D || image.info.format != *format ||
                image.info.size.width != surface.width ||
                image.info.size.height != surface.height ||
                image.info.size.depth != surface.depth || address < image.gpu_addr) {
                return false;
            }
            // The guest layout must be the surface's: its block-linear block dimensions, no
            // tile width spacing (a 2D surface has none).
            if (image.info.block.width != surface.block_width ||
                image.info.block.height != surface.block_height ||
                image.info.block.depth != surface.block_depth ||
                image.info.tile_width_spacing != 0) {
                return false;
            }
            // Remapped: an obsolete image whose memory was unmapped (FindImage skips it too).
            if (True(image.flags & (ImageFlagBits::Rescaled | ImageFlagBits::Unbacked |
                                    ImageFlagBits::SparseLayers |
                                    ImageFlagBits::UnwrittenSparse | ImageFlagBits::Remapped))) {
                return false;
            }
            const auto offset = static_cast<u32>(address - image.gpu_addr);
            const auto it = std::ranges::find(image.slice_offsets, offset);
            if (it == image.slice_offsets.end()) {
                return false;
            }
            const SubresourceBase base =
                image.slice_subresources[std::distance(image.slice_offsets.begin(), it)];
            if (base.level != 0) {
                return false;
            }
            found = Slice{id, base.layer};
            return true;
        });
        return found;
    };
    const auto src_slice = find_slice(src);
    const auto dst_slice = find_slice(dst);
    if (!src_slice || !dst_slice || src_slice->id == dst_slice->id) {
        return false;
    }
    runtime.FlushDeferredClear();
    PrepareImage(src_slice->id, false, false);
    PrepareImage(dst_slice->id, true, false);
    Coh::StampStandalone(); // EDEN_NX2_COH: its own op takes its number first
    CohImageWrite(slot_images[dst_slice->id], false, Coh::KindDma);
    const ImageCopy slice_copy{
        .src_subresource = {.base_level = 0, .base_layer = 0, .num_layers = 1},
        .dst_subresource = {.base_level = 0, .base_layer = 0, .num_layers = 1},
        .src_offset = {0, 0, src_slice->depth},
        .dst_offset = {0, 0, dst_slice->depth},
        .extent = {src.width, src.height, 1},
    };
    runtime.CopyImage(slot_images[dst_slice->id], slot_images[src_slice->id],
                      std::span{&slice_copy, 1});
    return true;
}

template <class P>
bool TextureCache<P>::BlitImage(const Tegra::Engines::Fermi2D::Surface& dst,
                                const Tegra::Engines::Fermi2D::Surface& src,
                                const Tegra::Engines::Fermi2D::Config& copy) {
    if (CopyVolumeSlice(dst, src, copy)) {
        return true;
    }
    const auto result = GetBlitImages(dst, src, copy);
    if (!result) {
        return false;
    }
    const BlitImages images = *result;
    const ImageId dst_id = images.dst_id;
    const ImageId src_id = images.src_id;
    static const bool census_use = GpuCensus::On();
    if (census_use) [[unlikely]] {
        slot_images[src_id].census_use = static_cast<u8>(GpuCensus::ImageUse::CopySrc);
        slot_images[dst_id].census_use = static_cast<u8>(GpuCensus::ImageUse::CopyDst);
    }

    PrepareImage(src_id, false, false);
    {
        // A 2D blit writes one layer of the destination.
        const auto dst_base = slot_images[dst_id].TryFindBase(dst.Address());
        PrepareImage(dst_id, true, false, dst_base ? dst_base->layer : 0, dst_base ? 1 : -1);
    }
    Coh::StampStandalone(); // EDEN_NX2_COH: its own operation takes its number first
    CohImageWrite(slot_images[dst_id], false, Coh::KindDma);

    Image& dst_image = slot_images[dst_id];
    Image& src_image = slot_images[src_id];
    if (True(dst_image.flags & ImageFlagBits::Unbacked)) {
        Nx2Diag::Note(Nx2Diag::Counter::UnbackedWrites, [&] {
            return fmt::format("2D blit into unbacked image {:#x}", dst_image.gpu_addr);
        });
        static u32 logged{};
        if (logged++ < 64) {
            LOG_INFO(HW_GPU, "2D blit into unbacked image {:#x}: dst {:#x} {}x{} from {:#x} {}x{}",
                     dst_image.gpu_addr, dst.Address(), dst.width, dst.height, src.Address(),
                     src.width, src.height);
        }
    }
    bool is_src_rescaled = True(src_image.flags & ImageFlagBits::Rescaled);
    bool is_dst_rescaled = True(dst_image.flags & ImageFlagBits::Rescaled);

    const bool is_resolve = src_image.info.num_samples != 1 && dst_image.info.num_samples == 1;
    if (is_src_rescaled != is_dst_rescaled) {
        if (ImageCanRescale(src_image)) {
            ScaleUp(src_image);
            is_src_rescaled = True(src_image.flags & ImageFlagBits::Rescaled);
            if (is_resolve) {
                dst_image.info.rescaleable = true;
                for (const auto& alias : dst_image.aliased_images) {
                    Image& other_image = slot_images[alias.id];
                    other_image.info.rescaleable = true;
                }
            }
        }
        if (ImageCanRescale(dst_image)) {
            ScaleUp(dst_image);
            is_dst_rescaled = True(dst_image.flags & ImageFlagBits::Rescaled);
        }
    }
    if (is_resolve && (is_src_rescaled != is_dst_rescaled)) {
        // A resolve requires both images to be the same dimensions. Resize down if needed.
        ScaleDown(src_image);
        ScaleDown(dst_image);
        is_src_rescaled = True(src_image.flags & ImageFlagBits::Rescaled);
        is_dst_rescaled = True(dst_image.flags & ImageFlagBits::Rescaled);
    }
    const auto& resolution = Settings::values.resolution_info;
    const auto scale_region = [&](Region2D& region) {
        region.start.x = resolution.ScaleUp(region.start.x);
        region.start.y = resolution.ScaleUp(region.start.y);
        region.end.x = resolution.ScaleUp(region.end.x);
        region.end.y = resolution.ScaleUp(region.end.y);
    };

    // TODO: Deduplicate
    const std::optional src_base = src_image.TryFindBase(src.Address());
    const SubresourceRange src_range{.base = src_base.value(), .extent = {1, 1}};
    const ImageViewInfo src_view_info(ImageViewType::e2D, images.src_format, src_range);
    const auto [src_framebuffer_id, src_view_id] = RenderTargetFromImage(src_id, src_view_info);
    const auto [src_samples_x, src_samples_y] = SamplesLog2(src_image.info.num_samples);
    Region2D src_region{
        Offset2D{.x = copy.src_x0 >> src_samples_x, .y = copy.src_y0 >> src_samples_y},
        Offset2D{.x = copy.src_x1 >> src_samples_x, .y = copy.src_y1 >> src_samples_y},
    };
    if (is_src_rescaled) {
        scale_region(src_region);
    }

    const std::optional dst_base = dst_image.TryFindBase(dst.Address());
    const SubresourceRange dst_range{.base = dst_base.value(), .extent = {1, 1}};
    const ImageViewInfo dst_view_info(ImageViewType::e2D, images.dst_format, dst_range);
    const auto [dst_framebuffer_id, dst_view_id] = RenderTargetFromImage(dst_id, dst_view_info);
    const auto [dst_samples_x, dst_samples_y] = SamplesLog2(dst_image.info.num_samples);
    Region2D dst_region{
        Offset2D{.x = copy.dst_x0 >> dst_samples_x, .y = copy.dst_y0 >> dst_samples_y},
        Offset2D{.x = copy.dst_x1 >> dst_samples_x, .y = copy.dst_y1 >> dst_samples_y},
    };
    if (is_dst_rescaled) {
        scale_region(dst_region);
    }

    // Always call this after src_framebuffer_id was queried, as the address might be invalidated.
    Framebuffer* const dst_framebuffer = &slot_framebuffers[dst_framebuffer_id];
    if constexpr (FRAMEBUFFER_BLITS) {
        // OpenGL blits from framebuffers, not images
        Framebuffer* const src_framebuffer = &slot_framebuffers[src_framebuffer_id];
        runtime.BlitFramebuffer(dst_framebuffer, src_framebuffer, dst_region, src_region,
                                copy.filter, copy.operation);
    } else {
        // Vulkan can blit images, but it lacks format reinterpretations
        // Provide a framebuffer in case it's necessary
        ImageView& dst_view = slot_image_views[dst_view_id];
        ImageView& src_view = slot_image_views[src_view_id];
        runtime.BlitImage(dst_framebuffer, dst_view, src_view, dst_region, src_region, copy.filter,
                          copy.operation);
    }
    return true;
}

template <class P>
std::pair<typename P::ImageView*, bool> TextureCache<P>::TryFindFramebufferImageView(
    const Tegra::FramebufferConfig& config, DAddr cpu_addr) {
    static const bool trace_native_image = std::getenv("EDEN_NX2_IMAGE_TRACE") != nullptr;
    static u64 framebuffer_queries{};
    const u64 query = trace_native_image ? framebuffer_queries++ : 0;
    const bool trace = trace_native_image && (query % 240) == 0;
    if (trace) {
        LOG_INFO(HW_GPU, "Native framebuffer query {}: physical={:#x} backing={:#x} allocation={}x{} "
                 "stride={} crop=({},{})-({},{})", query, cpu_addr,
                 device_memory.GetPhysicalRawAddressFromDAddr(cpu_addr), config.width, config.height,
                 config.stride, config.crop_rect.left, config.crop_rect.top,
                 config.crop_rect.right, config.crop_rect.bottom);
    }
    const auto view_format = [&]() {
        switch (config.pixel_format) {
        case Service::android::PixelFormat::Rgb565:
            return PixelFormat::R5G6B5_UNORM;
        case Service::android::PixelFormat::Bgra8888:
            return PixelFormat::B8G8R8A8_UNORM;
        case Service::android::PixelFormat::Rgba1010102:
            return PixelFormat::A2B10G10R10_UNORM;
        case Service::android::PixelFormat::RgbaFp16:
            return PixelFormat::R16G16B16A16_FLOAT;
        default:
            return PixelFormat::A8B8G8R8_UNORM;
        }
    }();

    boost::container::small_vector<ImageId, 4> valid_image_ids;
    u32 traced_candidates{};
    const auto add_candidates = [&](DAddr address, bool physical_alias) {
        const auto it = page_table.find(address >> YUZU_PAGEBITS);
        if (it == page_table.end()) {
            return;
        }
        for (const ImageMapId map_id : it->second) {
            const ImageMapView& map = slot_map_views[map_id];
            const ImageBase& image = slot_images[map.image_id];
            if (trace && traced_candidates++ < 16) {
                LOG_INFO(HW_GPU, "Native framebuffer query {} candidate: gpu={:#x} physical={:#x} "
                         "size={}x{} format={} expected={} views={} tick={} flags={:#x} span={:#x} "
                         "block_height={} expected_block_height={}", query,
                         image.gpu_addr, image.cpu_addr, image.info.size.width, image.info.size.height,
                         image.info.format, view_format, image.image_view_ids.size(),
                         image.modification_tick, static_cast<u32>(image.flags), image.guest_size_bytes,
                         image.info.block.height, config.block_height_log2.value_or(~u32{0}));
            }
            if (image.cpu_addr != address) {
                continue;
            }
            if (image.image_view_ids.empty()) {
                continue;
            }
            if (!VideoCore::Surface::IsViewCompatible(image.info.format, view_format, false, true)) {
                static u32 rejected_alias_count{};
                if (NativeDrawDiagnostics() && rejected_alias_count++ < 8) {
                    LOG_WARNING(HW_GPU, "Ignoring incompatible framebuffer alias: address={:#x}, image={}, view={}",
                                cpu_addr, image.info.format, view_format);
                }
                continue;
            }
            if (physical_alias) {
                if (image.info.type != ImageType::e2D || image.info.num_samples != 1 ||
                    True(image.flags & (ImageFlagBits::Sparse | ImageFlagBits::SparseLayers |
                                        ImageFlagBits::Unbacked)) ||
                    image.info.resources.levels != 1 || image.info.resources.layers != 1 ||
                    image.info.block.width != 0 || image.info.block.depth != 0 ||
                    !config.block_height_log2 ||
                    image.info.block.height != *config.block_height_log2 ||
                    image.info.tile_width_spacing != 0 || config.allocation_size == 0 ||
                    image.guest_size_bytes != config.allocation_size ||
                    u64{config.stride} * BytesPerBlock(view_format) !=
                        Common::AlignUp(u64{config.width} * BytesPerBlock(view_format), u64{64}) ||
                    image.info.size.width != config.width || image.info.size.height != config.height ||
                    image.info.size.depth != 1 ||
                    !IsSamePhysicalRange(cpu_addr, address, config.allocation_size, [&](DAddr value) {
                        return value < (DAddr{1} << Tegra::MaxwellDeviceMemoryManager::AS_BITS)
                                   ? device_memory.GetPhysicalRawAddressFromDAddr(value) : PAddr{0};
                    })) {
                    continue;
                }
            }
            if (std::ranges::find(valid_image_ids, map.image_id) == valid_image_ids.end()) {
                valid_image_ids.push_back(map.image_id);
            }
        }
    };
    add_candidates(cpu_addr, false);
    if (const PAddr backing = device_memory.GetPhysicalRawAddressFromDAddr(cpu_addr);
        backing != 0 && config.allocation_size != 0) {
        Common::ScratchBuffer<u32> aliases;
        device_memory.ApplyOpOnPAddr(backing, aliases, [&](DAddr alias) {
            if (alias != cpu_addr) {
                add_candidates(alias, true);
            }
        });
    }

    // A new image still without contents (FirstUse: EDEN_NX2_TC_STALE_SKIP made it and its draw
    // was not recorded) has nothing to present yet.
    valid_image_ids.erase(std::remove_if(valid_image_ids.begin(), valid_image_ids.end(),
                                         [this](ImageId image_id) {
                                             return True(slot_images[image_id].flags &
                                                         ImageFlagBits::FirstUse);
                                         }),
                          valid_image_ids.end());
    const auto GetImageViewForFramebuffer = [&](ImageId image_id) -> std::pair<ImageView*, bool> {
        if (trace) {
            const auto& image = slot_images[image_id];
            LOG_INFO(HW_GPU, "Native framebuffer query {} selected: gpu={:#x} physical={:#x} "
                     "size={}x{} format={} tick={}", query, image.gpu_addr, image.cpu_addr,
                     image.info.size.width, image.info.size.height, image.info.format,
                     image.modification_tick);
        }
        ImageViewInfo info{ImageViewType::e2D, view_format};
        if (config.blending == Tegra::BlendMode::Opaque) {
            info.x_source = static_cast<u8>(SwizzleSource::R);
            info.y_source = static_cast<u8>(SwizzleSource::G);
            info.z_source = static_cast<u8>(SwizzleSource::B);
            info.w_source = static_cast<u8>(SwizzleSource::OneFloat);
        }
        return std::make_pair(&slot_image_views[FindOrEmplaceImageView(image_id, info)],
                              slot_images[image_id].IsRescaled());
    };

    if (valid_image_ids.size() == 1) [[likely]] {
        return GetImageViewForFramebuffer(valid_image_ids.front());
    }

    if (valid_image_ids.size() > 0) [[unlikely]] {
        auto most_recent = std::ranges::max_element(valid_image_ids, [&](auto a, auto b) {
            return slot_images[a].modification_tick < slot_images[b].modification_tick;
        });
        return GetImageViewForFramebuffer(*most_recent);
    }

    if (trace) {
        LOG_INFO(HW_GPU, "Native framebuffer query {}: no compatible physical-range candidate", query);
    }
    return {};
}

// The partial refresh and preservation must agree about exactly which bytes
// are due from the guest. The first and last device pages need not be whole.
inline std::vector<std::pair<u64, u64>> PartialUploadRanges(
    const ImageBase& image, std::span<const u32> dirty_pages,
    std::span<const std::pair<u64, u64>> remapped) {
    std::vector<std::pair<u64, u64>> ranges;
    const u64 head = image.cpu_addr & Core::DEVICE_PAGEMASK; // the image starts inside its first page
    for (const u32 page : dirty_pages) {
        const u64 page_begin = u64{page} << Core::DEVICE_PAGEBITS;
        const u64 begin = page_begin > head ? page_begin - head : 0;
        const u64 end =
            (std::min<u64>)(page_begin + Core::DEVICE_PAGESIZE - head, image.guest_size_bytes);
        if (!ranges.empty() && ranges.back().second >= begin) {
            ranges.back().second = (std::max)(ranges.back().second, end);
        } else {
            ranges.emplace_back(begin, end);
        }
    }
    if (!remapped.empty()) {
        ranges.insert(ranges.end(), remapped.begin(), remapped.end());
        std::ranges::sort(ranges);
        std::vector<std::pair<u64, u64>> merged;
        for (const auto& range : ranges) {
            if (!merged.empty() && merged.back().second >= range.first) {
                merged.back().second = (std::max)(merged.back().second, range.second);
            } else {
                merged.push_back(range);
            }
        }
        ranges = std::move(merged);
    }
    return ranges;
}

// Scheduler owner, with mutex held. Never infer ownership from a writable bind.
// A one-page change may hide the *whole* old owner from the next JoinImages.
template <class P>
bool TextureCache<P>::GatherPreserves(const Preserve::Change& change,
                                      std::shared_ptr<Preserve::Batch>& batch,
                                      Core::System& system) {
    using Kind = Preserve::Change::Kind;
    if (!CohDir::settle) return true; // explicit legacy diagnostic mode
    boost::container::small_vector<ImageId, 8> ids;
    const auto pick = [&](ImageId id, Image& image) {
        constexpr auto inactive = ImageFlagBits::GuestLoaded | ImageFlagBits::FirstUse |
                                  ImageFlagBits::Remapped | ImageFlagBits::UnwrittenSparse;
        if (!image.coh_stamp || False(image.flags & ImageFlagBits::GpuModified) ||
            True(image.flags & inactive)) return;
        if (True(image.flags & ImageFlagBits::CpuModified) && image.partial_dirty_pages.empty() &&
            image.partial_remapped.empty() && image.dirty_layers.empty()) return; // whole upload due
        if (std::ranges::find(ids, id) == ids.end()) ids.push_back(id);
    };
    for (auto range : change.ranges) {
        if (change.kind == Kind::Device || change.kind == Kind::Release) {
            ForEachImageInRegion(range.address, range.size, pick);
        } else if (change.kind == Kind::Tiles) {
            std::vector<size_t> spaces;
            {
                std::scoped_lock lk{config_mutex};
                for (const auto& [id, ref] : address_spaces) spaces.push_back(id);
            }
            for (auto id : spaces) ForEachImageInRegionGPU(id, range.address, range.size, pick);
        } else {
            ForEachImageInRegionGPU(change.space, range.address, range.size, pick);
        }
    }
    for (auto [addr, size] : change.aliases) ForEachImageInRegion(addr, size, pick);
    if (ids.empty()) return true;
    const auto origin = device_memory.SamplePreserve(system);
    const u64 generation = device_memory.MappingGeneration();
    struct Selected {
        ImageId id;
        PendingDownload* promote;
    };
    std::vector<Selected> selected;
    for (const auto id : ids) {
        Image& image = slot_images[id];
        if (ContentsSuperseded(image)) continue;
        const bool mixed = True(image.flags & ImageFlagBits::CpuModified);
        std::vector<std::pair<u64, u64>> cuts;
        if (mixed) {
            // An ordinary copy already queued stays until this image is admitted
            // below: an empty remainder or a legacy refusal is exactly base behaviour.
            cuts = PartialUploadRanges(image, image.partial_dirty_pages, image.partial_remapped);
            if (!cuts.empty() && cuts.front().first == 0 &&
                cuts.front().second >= image.guest_size_bytes) continue;
            if (!image.dirty_layers.empty()) {
                const u64 stride = image.info.layer_stride;
                const auto layers = static_cast<u32>(image.info.resources.layers);
                if (!layers || !stride || image.dirty_layers.size() != Common::DivCeil(layers, 64U) ||
                    (layers - 1) * stride >= image.guest_size_bytes ||
                    layers * stride < image.guest_size_bytes) {
                    Preserve::LegacyFallback(Preserve::Admission::Mixed);
                    continue;
                }
                for (u32 layer = 0; layer < layers; ++layer) {
                    if ((image.dirty_layers[layer / 64] >> (layer % 64)) & 1) {
                        cuts.emplace_back(layer * stride, (layer + 1) * stride);
                    }
                }
                std::ranges::sort(cuts);
            }
        }
        if (!IMPLEMENTS_ASYNC_DOWNLOADS || !CanDownloadLayout(image) || !image.Handle() ||
            !image.unswizzled_size_bytes || !image.guest_size_bytes ||
            True(image.flags & (ImageFlagBits::Converted | ImageFlagBits::IsDecoding))) {
            Preserve::LegacyFallback(mixed ? Preserve::Admission::Mixed : Preserve::Admission::Unavailable);
            continue;
        }
        if (Common::Nx2Direct::t_reader_mode != Common::Nx2Direct::ReaderMode::Recorder) {
            Preserve::LegacyFallback(Preserve::Admission::Dependency);
            continue;
        }
        std::shared_ptr<Tegra::MemoryManager> owner;
        {
            std::scoped_lock lk{config_mutex};
            const auto it = address_spaces.find(image.address_space);
            if (it != address_spaces.end()) owner = it->second.owner.lock();
        }
        if (!owner) {
            Preserve::LegacyFallback(mixed ? Preserve::Admission::Mixed : Preserve::Admission::Unavailable);
            continue;
        }
        const bool scattered = True(image.flags & (ImageFlagBits::Sparse |
            ImageFlagBits::NonContiguous | ImageFlagBits::SparseLayers));
        if (!scattered && !image.coh_birth) {
            Preserve::LegacyFallback(mixed ? Preserve::Admission::Mixed : Preserve::Admission::Unavailable);
            continue;
        }
        Preserve::Image key{image.coh_birth, image.coh_stamp,
                            scattered ? reinterpret_cast<u64>(image.Handle()) : 0,
                            {0, image.guest_size_bytes},
                            owner->UsesNativeTiling() && !image.info.maxwell_order, {}};
        // NoteTileRemap keeps this image alive. Only the displaced tile belongs
        // to the old publication; a DAddr unmap or deletion loses the whole owner.
        if constexpr (requires { image.UsesSparseTiles(); }) {
            if (!mixed && (change.kind == Kind::Tiles || change.kind == Kind::Pages) &&
                !change.destroy && image.UsesSparseTiles() && image.info.resources.layers == 1 &&
                !std::ranges::any_of(change.ranges, [&](auto r) {
                    return r.address <= image.gpu_addr &&
                           r.address + r.size >= image.gpu_addr + image.guest_size_bytes;
                }) &&
                !image.coh_open_download && !std::ranges::any_of(committed_downloads, [&](const auto& q) {
                    return std::ranges::any_of(q, [&](const auto& d) {
                        return d.is_swizzle && !d.retired_image && d.object_id == id &&
                               !d.replaced && !d.preserve;
                    });
                })) {
                key.footprint = {0, 0}; // exact union below, not the hull
            }
        }
        bool missing = false;
        const auto append = [&](u64 offset, u64 end) {
            while (offset < end) {
                const GPUVAddr at = image.gpu_addr + offset;
                const auto dev = owner->GpuToCpuAddressWalked(at);
                const u64 bytes = (std::min)(end - offset, u64{4096} - (at & 4095));
                const u8* host = dev ? device_memory.template GetPointer<u8>(*dev) : nullptr;
                if (!host) {
                    missing = true;
                } else {
                    if (!key.runs.empty() && key.runs.back().offset + key.runs.back().device.size == offset &&
                        key.runs.back().device.address + key.runs.back().device.size == *dev &&
                        key.runs.back().host + key.runs.back().device.size == host) {
                        key.runs.back().device.size += bytes;
                    } else {
                        key.runs.push_back({offset, {*dev, bytes}, host});
                    }
                }
                offset += bytes;
            }
        };
        if (mixed) {
            // Walk the complement only. A hole in a cut is immaterial; a hole
            // anywhere else invalidates this entire image, never its siblings.
            u64 cursor = 0;
            for (const auto& [lo, hi] : cuts) {
                append(cursor, (std::min)(lo, image.guest_size_bytes));
                cursor = (std::max)(cursor, hi);
            }
            append(cursor, image.guest_size_bytes);
            if (missing || cuts.empty()) {
                Preserve::LegacyFallback(Preserve::Admission::Mixed);
                continue;
            }
            if (key.runs.empty()) continue;
        } else if (key.footprint.size) {
            append(0, key.footprint.size);
        } else {
            for (auto range : change.ranges) {
                const u64 lo = (std::max)(range.address, image.gpu_addr);
                const u64 hi = (std::min)(range.address + range.size,
                                            image.gpu_addr + u64{image.guest_size_bytes});
                if (lo < hi) append(lo - image.gpu_addr, hi - image.gpu_addr);
            }
        }
        if (key.runs.empty()) {
            if (key.footprint.size) Preserve::LegacyFallback(Preserve::Admission::Unavailable);
            continue; // no old destination
        }
        bool reused = false;
        PendingDownload* promote = nullptr;
        for (auto& queue : committed_downloads) {
            for (auto& old : queue) {
                if (!old.is_swizzle || old.retired_image || old.object_id != id || old.replaced) continue;
                if (old.preserve) {
                    reused |= old.preserve->Key() == key && !old.preserve->invalid;
                } else if (!mixed && !key.retained_handle && !image.coh_open_download &&
                           old.birth == key.birth && old.stamp == key.stamp && old.ticket &&
                           old.device_generation == generation &&
                           old.gpu_generation == owner->MappingGeneration() && key.runs.size() == 1 &&
                           key.runs.front().device == Preserve::Range{image.cpu_addr, image.guest_size_bytes}) {
                    promote = &old;
                }
            }
        }
        if (reused) continue;
        if (!batch) batch = std::make_shared<Preserve::Batch>();
        selected.push_back({id, promote});
        batch->images.emplace_back(std::move(key));
    }
    if (!batch) return true;
    const auto admission = device_memory.AdmitPreserve(batch, generation, system, origin);
    if (admission != Preserve::Admission::Ready) {
        batch.reset();
        return Preserve::LegacyFallback(admission);
    }
    for (size_t i = 0; i < selected.size(); ++i) {
        auto [id, promote] = selected[i];
        auto snapshot = std::make_shared<PreservedDownload>();
        snapshot->batch = batch;
        snapshot->index = i;
        // Older pre-emptive full copies must not rewalk the replacement. The
        // newest full copy subsumes them; other preserved runs keep their tickets.
        for (auto& queue : committed_downloads) {
            for (auto& old : queue) {
                if (old.is_swizzle && !old.retired_image && old.object_id == id &&
                    !old.preserve && &old != promote) old.replaced = true;
            }
        }
        if (promote) {
            snapshot->tickets.push_back(promote->ticket);
            promote->preserve = std::move(snapshot);
            ++batch->recorded;
            continue;
        }
        auto it = std::ranges::find_if(uncommitted_downloads, [&](const auto& d) {
            return d.is_swizzle && !d.retired_image && !d.preserve && d.object_id == id;
        });
        if (it == uncommitted_downloads.end()) {
            auto& download = uncommitted_downloads.emplace_back();
            download.is_swizzle = true;
            download.object_id = id;
            download.queued_present = CohDir::QueuePresent();
            slot_images[id].coh_open_download = true;
            it = std::prev(uncommitted_downloads.end());
        }
        it->replaced = false;
        it->preserve = std::move(snapshot);
        for (auto& old : uncommitted_downloads) {
            if (old.is_swizzle && !old.retired_image && old.object_id == id &&
                !old.preserve) old.replaced = true;
        }
        std::scoped_lock lk{fence_write_mutex};
        for (const auto& run : batch->images[i].runs) {
            fence_writes_uncommitted.emplace_back(run.device.address, run.device.address + run.device.size);
        }
    }
    return true;
}

template <class P>
bool TextureCache<P>::LandPreserve(Image& image, const PreservedDownload& download,
                                   std::span<const BufferImageCopy> copies, std::span<const u8> data) {
    const auto& key = download.Key();
    if (download.invalid || image.coh_birth != key.birth ||
        (key.retained_handle && reinterpret_cast<u64>(image.Handle()) != key.retained_handle) ||
        download.tickets.size() != key.runs.size() || data.size() < image.unswizzled_size_bytes) return false;
    // Never call WriteBackMemory here. The GVA can already name another image.
    std::vector<u8> guest(image.guest_size_bytes), mask(guest.size());
    std::vector<u8> texels(image.unswizzled_size_bytes, 1);
    if (!key.native) { // swizzled in the order the key froze
        for (const auto& ticket : download.tickets) CohDir::MarkTicketMaxwell(ticket);
    }
    SwizzleImageToSpan(image.info, copies, data, guest, key.native);
    SwizzleImageToSpan(image.info, copies, texels, mask, key.native);
    bool complete = true;
    for (size_t i = 0; i < key.runs.size(); ++i) {
        const auto& run = key.runs[i];
        const auto [addr, size] = run.device;
        if (run.Revoked() || !download.tickets[i] || device_memory.template GetPointer<u8>(addr) != run.host ||
            device_memory.HostContiguousPrefix(addr, size) != size) {
            complete = false;
            continue;
        }
        const Preserve::Access access{download.batch->publication, run};
        const auto end = mask.begin() + run.offset + size;
        for (auto first = mask.begin() + run.offset; first != end;) {
            first = std::find(first, end, u8{1});
            if (first == end) break;
            const auto stop = std::find(first, end, u8{0});
            const auto offset = static_cast<u64>(first - mask.begin());
            const auto lo = addr + offset - run.offset;
            if (!CohDir::LandPreserved(download.tickets[i], key.retained_handle ? 0 : key.birth,
                                       lo, lo + (stop - first), guest.data() + offset, &access)) complete = false;
            first = stop;
        }
    }
    if (Nx2Perf::ubo_tags != Nx2Perf::AbMode::Off) {
        UboTags::guest_writebacks.fetch_add(1, std::memory_order_release);
    }
    return complete;
}

template <class P>
bool TextureCache<P>::HasUncommittedFlushes() const noexcept {
    return !uncommitted_downloads.empty();
}

template <class P>
bool TextureCache<P>::HasAsyncFlushWork() const noexcept {
    return !uncommitted_downloads.empty() || !uncommitted_async_buffers.empty();
}

template <class P>
bool TextureCache<P>::ShouldWaitAsyncFlushes() const noexcept {
    return !committed_downloads.empty() && !committed_downloads.front().empty();
}

template <class P>
void TextureCache<P>::CommitAsyncFlushes() {
    // This is intentionally passing the value by copy
    if constexpr (IMPLEMENTS_ASYNC_DOWNLOADS) {
        auto& download_ids = uncommitted_downloads;
        const size_t redundant_images = DeduplicatePendingImageDownloads(download_ids, slot_images);
        if (download_ids.empty()) {
            committed_downloads.emplace_back(std::move(uncommitted_downloads));
            CohDir::FeedStageCommit(CohDir::Kind::Image); // EDEN_NX2_COH_DIR
            uncommitted_downloads.clear();
            CommitFenceWrites();
            async_buffers.emplace_back(std::move(uncommitted_async_buffers));
            uncommitted_async_buffers.clear();
            return;
        }
        size_t total_size_bytes = 0;
        size_t last_async_buffer_id = uncommitted_async_buffers.size();
        bool any_none_dma = false;
        for (PendingDownload& download_info : download_ids) {
            if (download_info.is_swizzle) {
                total_size_bytes +=
                    Common::AlignUp(download_info.GetImage(slot_images).unswizzled_size_bytes, 64);
                any_none_dma = true;
                download_info.async_buffer_id = last_async_buffer_id;
            }
        }

        if (any_none_dma) {
            if (NativeDrawDiagnostics() && total_size_bytes >= 64_MiB) {
                LOG_WARNING(HW_GPU, "Large image readback batch: bytes={}, entries={}, duplicates_removed={}, submitted_batches={}, retained_buffers={}",
                            total_size_bytes, download_ids.size(), redundant_images,
                            committed_downloads.size(), async_buffers_death_ring.size());
                size_t traced_images = 0;
                for (const auto& download : download_ids) {
                    if (!download.is_swizzle || traced_images++ >= 8) continue;
                    const auto& image = download.GetImage(slot_images);
                    LOG_WARNING(HW_GPU, "Readback image: gpu={:#x}, cpu={:#x}, format={}, size={}x{}x{}, levels={}, layers={}, layer_stride={}, guest_bytes={}, download_bytes={}",
                                image.gpu_addr, image.cpu_addr, image.info.format,
                                image.info.size.width, image.info.size.height, image.info.size.depth,
                                image.info.resources.levels, image.info.resources.layers,
                                image.info.layer_stride, image.guest_size_bytes, image.unswizzled_size_bytes);
                }
            }
            auto download_map = runtime.DownloadStagingBuffer(total_size_bytes, true);
            for (PendingDownload& download_info : download_ids) {
                if (download_info.is_swizzle) {
                    Image& image = download_info.GetImage(slot_images);
                    const auto copies = FullDownloadCopies(image.info);
                    const auto handle = reinterpret_cast<u64>(image.Handle());
                    if (auto& saved = download_info.preserve) {
                        if (image.coh_birth != saved->Key().birth || image.coh_stamp != saved->Key().stamp ||
                            (saved->Key().retained_handle && handle != saved->Key().retained_handle)) {
                            saved->invalid = true;
                        }
                        for (const auto& run : saved->Key().runs) {
                            const auto [addr, bytes] = run.device;
                            auto ticket = CohDir::FeedStaged(CohDir::Kind::Image, handle, addr,
                                                             addr + bytes, download_info.queued_present);
                            saved->tickets.emplace_back(std::move(ticket));
                        }
                    } else {
                        download_info.ticket = CohDir::FeedStaged(CohDir::Kind::Image, handle,
                            image.cpu_addr, image.cpu_addr + image.guest_size_bytes, download_info.queued_present);
                        if (gpu_memory && image.address_space == current_address_space &&
                            False(image.flags & (ImageFlagBits::Sparse | ImageFlagBits::NonContiguous))) {
                            download_info.stamp = image.coh_stamp;
                            download_info.birth = image.coh_birth;
                            download_info.device_generation = device_memory.MappingGeneration();
                            download_info.gpu_generation = gpu_memory->MappingGeneration();
                        }
                    }
                    image.DownloadMemory(download_map, copies);
                    if (download_info.preserve) ++download_info.preserve->batch->recorded;
                    download_map.offset += Common::AlignUp(image.unswizzled_size_bytes, 64);
                }
            }
            uncommitted_async_buffers.emplace_back(download_map);
        }

        async_buffers.emplace_back(std::move(uncommitted_async_buffers));
        uncommitted_async_buffers.clear();
    }
    if (CohDir::settle) {
        for (const auto& download : uncommitted_downloads) {
            if (download.is_swizzle) {
                Image& image = download.GetImage(slot_images);
                image.coh_open_download = false;
#ifdef NX2_COH_DIAG
                image.diag_download_stamp = image.coh_stamp;
#endif
                ++image.coh_download_batches;
            }
        }
    }
    committed_downloads.emplace_back(std::move(uncommitted_downloads));
    CohDir::FeedStageCommit(CohDir::Kind::Image); // EDEN_NX2_COH_DIR
    uncommitted_downloads.clear();
    CommitFenceWrites();
}

template <class P>
void TextureCache<P>::PopAsyncFlushes() {
    if (committed_downloads.empty()) {
        return;
    }
    if constexpr (IMPLEMENTS_ASYNC_DOWNLOADS) {
        const auto& download_ids = committed_downloads.front();
        if (download_ids.empty()) {
            committed_downloads.pop_front();
            CohDir::FeedStageRetire(CohDir::Kind::Image); // EDEN_NX2_COH_DIR
            PopFenceWrites();
            async_buffers.pop_front();
            return;
        }
        CohDir::FeedStagePop(CohDir::Kind::Image); // EDEN_NX2_COH_DIR: this batch lands now
        auto download_map = std::move(async_buffers.front());
        for (size_t i = download_ids.size(); i > 0; i--) {
            auto& download_info = download_ids[i - 1];
            auto& download_buffer = download_map[download_info.async_buffer_id];
            if (download_info.is_swizzle) {
                Image& image = download_info.GetImage(slot_images);
                const auto copies = FullDownloadCopies(image.info);
                download_buffer.offset -= Common::AlignUp(image.unswizzled_size_bytes, 64);
                std::span<u8> download_span =
                    download_buffer.mapped_span.subspan(download_buffer.offset);
                if (auto& saved = download_info.preserve) {
                    if (LandPreserve(image, *saved, copies, download_span)) {
                        ++saved->batch->landed;
                    } else {
                        // The real fence has completed. Do not retry a rejected
                        // byte against a successor or discard the batch's peers.
                        Preserve::LegacyFallback(Preserve::Admission::Landing);
                        ++saved->batch->skipped;
                    }
                } else if (!download_info.replaced &&
                           WriteBackImage(image, copies, download_span, download_info.ticket) &&
                           False(image.flags & ImageFlagBits::Sparse)) {
                    NoteWrittenBack(image.cpu_addr, image.guest_size_bytes);
                }
                FinishQueuedImage(download_info.object_id, image, bool(download_info.retired_image));
            } else {
                const BufferDownload& buffer_info = slot_buffer_downloads[download_info.object_id];
                std::span<u8> download_span =
                    download_buffer.mapped_span.subspan(download_buffer.offset);
                if (buffer_info.discarded) {
                    // Diagnostic only. The fence made the private snapshot readable; no
                    // extra wait and no guest write or directory settlement is involved.
                    const auto& d = *buffer_info.discarded;
                    const auto copies = FullDownloadCopies(d.info);
                    std::vector<u8> bytes(CalculateGuestSizeInBytes(d.info)), mask(bytes.size());
                    const std::vector<u8> texels(CalculateUnswizzledSizeBytes(d.info), 1);
                    SwizzleImageToSpan(d.info, copies, download_span, bytes, d.native);
                    SwizzleImageToSpan(d.info, copies, texels, mask, d.native);
                    CohDir::ResolveDiscard(d.sample, std::move(bytes), std::move(mask));
                    slot_buffer_downloads.erase(download_info.object_id);
                    continue;
                }
                for (const auto& piece : buffer_info.pieces) {
                    const auto addr = gpu_memory->GpuToCpuAddress(buffer_info.address + piece.offset);
                    if (addr) {
                        const u64 written = CohDir::LandGuest(piece.ticket, *addr, *addr + piece.bytes,
                                                               false, download_span.data() + piece.offset);
                        if (CohDir::settle && written == piece.bytes) {
                            NoteWrittenBack(*addr, piece.bytes);
                        }
                    }
                }
                if (!CohDir::settle) {
                    gpu_memory->WriteBlockUnsafe(buffer_info.address, download_span.data(),
                                                 buffer_info.size);
                }
                for (u64 done = 0; !CohDir::settle && done < buffer_info.size;) {
                    // By contiguous piece of the mapping.
                    const GPUVAddr at = buffer_info.address + done;
                    const u64 left = buffer_info.size - done;
                    const u64 mapped = gpu_memory->MaxContinuousRange(at, left);
                    const u64 piece =
                        mapped != 0 ? (std::min)(mapped, left)
                                    : (std::min)(left, u64{0x1000} - (at & 0xFFF));
                    if (const auto cpu_addr = gpu_memory->GpuToCpuAddress(at); cpu_addr && mapped != 0) {
                        NoteWrittenBack(*cpu_addr, piece);
                    }
                    done += piece;
                }
                // As SwizzleImage: guest memory changed with no packet saying so now.
                if (Nx2Perf::ubo_tags != Nx2Perf::AbMode::Off) {
                    UboTags::guest_writebacks.fetch_add(1, std::memory_order_release);
                }
                slot_buffer_downloads.erase(download_info.object_id);
            }
        }
        for (auto& download_buffer : download_map) {
            async_buffers_death_ring.emplace_back(download_buffer);
        }
        committed_downloads.pop_front();
        CohDir::FeedStageRetire(CohDir::Kind::Image); // EDEN_NX2_COH_DIR
        PopFenceWrites();
        async_buffers.pop_front();
    } else {
        const auto& download_ids = committed_downloads.front();
        if (download_ids.empty()) {
            committed_downloads.pop_front();
            CohDir::FeedStageRetire(CohDir::Kind::Image); // EDEN_NX2_COH_DIR
            PopFenceWrites();
            return;
        }
        size_t total_size_bytes = 0;
        for (const PendingDownload& download_info : download_ids) {
            if (download_info.is_swizzle) {
                total_size_bytes += download_info.GetImage(slot_images).unswizzled_size_bytes;
            }
        }
        auto download_map = runtime.DownloadStagingBuffer(total_size_bytes);
        const size_t original_offset = download_map.offset;
        for (PendingDownload& download_info : committed_downloads.front()) {
            if (!download_info.is_swizzle) {
                continue;
            }
            Image& image = download_info.GetImage(slot_images);
            const auto copies = FullDownloadCopies(image.info);
            download_info.ticket = CohDir::CaptureTicket(CohDir::Path::ImageSync,
                reinterpret_cast<u64>(image.Handle()), image.cpu_addr, image.cpu_addr + image.guest_size_bytes);
            image.DownloadMemory(download_map, copies);
            download_map.offset += image.unswizzled_size_bytes;
        }
        // Wait for downloads to finish
        if (!runtime.Finish()) [[unlikely]] {
            return;
        }
        download_map.offset = original_offset;
        std::span<u8> download_span = download_map.mapped_span;
        for (const PendingDownload& download_info : download_ids) {
            if (!download_info.is_swizzle) {
                continue;
            }
            Image& image = download_info.GetImage(slot_images);
            const auto copies = FullDownloadCopies(image.info);
            if (WriteBackImage(image, copies, download_span, download_info.ticket) &&
                False(image.flags & ImageFlagBits::Sparse)) {
                NoteWrittenBack(image.cpu_addr, image.guest_size_bytes);
            }
            FinishQueuedImage(download_info.object_id, image, bool(download_info.retired_image));
            download_map.offset += image.unswizzled_size_bytes;
            download_span = download_span.subspan(image.unswizzled_size_bytes);
        }
        committed_downloads.pop_front();
        CohDir::FeedStageRetire(CohDir::Kind::Image); // EDEN_NX2_COH_DIR
        PopFenceWrites();
    }
}

template <class P>
ImageId TextureCache<P>::DmaImageId(const Tegra::DMA::ImageOperand& operand, bool is_upload) {
    const ImageInfo dst_info(operand);
    const ImageId dst_id = FindDMAImage(dst_info, operand.address);
    if (!dst_id) {
        return NULL_IMAGE_ID;
    }
    auto& image = slot_images[dst_id];
    if (False(image.flags & ImageFlagBits::GpuModified)) {
        // No need to waste time on an image that's synced with guest
        return NULL_IMAGE_ID;
    }
    if (image.info.type == ImageType::e3D) {
        // Don't accelerate 3D images.
        return NULL_IMAGE_ID;
    }
    if (!is_upload && image.skipped_tick != 0 && image.skipped_tick + 2 >= frame_tick)
        [[unlikely]] {
        Nx2Diag::Note(Nx2Diag::Counter::UnbuiltSkipReadback, [&] {
            return fmt::format("DMA read of image {:#x} ({}x{}) {} frames after a dropped draw "
                               "into it", image.gpu_addr, image.info.size.width,
                               image.info.size.height, frame_tick - image.skipped_tick);
        });
    }
    if (!is_upload && !image.info.dma_downloaded) {
        // Force a full sync.
        image.info.dma_downloaded = true;
        return NULL_IMAGE_ID;
    }
    const auto base = image.TryFindBase(operand.address);
    if (!base) {
        return NULL_IMAGE_ID;
    }
    static const bool census_use = GpuCensus::On();
    if (census_use) [[unlikely]] {
        image.census_use = static_cast<u8>(is_upload ? GpuCensus::ImageUse::CopyDst
                                                     : GpuCensus::ImageUse::CopySrc);
    }
    return dst_id;
}

template <class P>
bool TextureCache<P>::IsRescaling() const noexcept {
    return is_rescaling;
}

template <class P>
bool TextureCache<P>::IsRescaling(const ImageViewBase& image_view) const noexcept {
    if (image_view.type == ImageViewType::Buffer) {
        return false;
    }
    const ImageBase& image = slot_images[image_view.image_id];
    return True(image.flags & ImageFlagBits::Rescaled);
}

template <class P>
bool TextureCache<P>::IsRegionGpuModified(DAddr addr, size_t size) {
    bool is_modified = false;
    ForEachImageInRegion(addr, size, [&is_modified](ImageId, ImageBase& image) {
        if (False(image.flags & ImageFlagBits::GpuModified)) {
            return false;
        }
        is_modified = true;
        return true;
    });
    return is_modified;
}

template <class P>
bool TextureCache<P>::HasImageInRegion(DAddr addr, size_t size) {
    bool found = false;
    ForEachImageInRegion(addr, size, [&found](ImageId, ImageBase&) {
        found = true;
        return true;
    });
    return found;
}

template <class P>
std::pair<typename TextureCache<P>::Image*, BufferImageCopy> TextureCache<P>::DmaBufferImageCopy(
    const Tegra::DMA::ImageCopy& copy_info, const Tegra::DMA::BufferOperand& buffer_operand,
    const Tegra::DMA::ImageOperand& image_operand, ImageId image_id, bool modifies_image) {
    const auto [level, base] = PrepareDmaImage(image_id, image_operand.address, modifies_image);
    auto* image = &slot_images[image_id];
    CohDmaImageWrite(*image, modifies_image); // EDEN_NX2_COH: a DMA upload into the image
    const u32 buffer_size = static_cast<u32>(buffer_operand.pitch * buffer_operand.height);
    const u32 bpp = VideoCore::Surface::BytesPerBlock(image->info.format);
    const auto convert = [old_bpp = image_operand.bytes_per_pixel, bpp](u32 value) {
        return (old_bpp * value) / bpp;
    };
    const u32 base_x = convert(image_operand.params.origin.x.Value());
    const u32 base_y = image_operand.params.origin.y.Value();
    const u32 length_x = convert(copy_info.length_x);
    const u32 length_y = copy_info.length_y;

    const BufferImageCopy copy{
        .buffer_offset = 0,
        .buffer_size = buffer_size,
        .buffer_row_length = convert(buffer_operand.pitch),
        .buffer_image_height = buffer_operand.height,
        .image_subresource =
            {
                .base_level = static_cast<s32>(level),
                .base_layer = static_cast<s32>(base),
                .num_layers = 1,
            },
        .image_offset =
            {
                .x = static_cast<s32>(base_x),
                .y = static_cast<s32>(base_y),
                .z = 0,
            },
        .image_extent =
            {
                .width = length_x,
                .height = length_y,
                .depth = 1,
            },
    };
    return {image, copy};
}

template <class P>
void TextureCache<P>::DownloadImageIntoBuffer(typename TextureCache<P>::Image* image,
                                              typename TextureCache<P>::BufferType buffer,
                                              size_t buffer_offset,
                                              std::span<const VideoCommon::BufferImageCopy> copies,
                                              GPUVAddr address, size_t size) {
    if constexpr (IMPLEMENTS_ASYNC_DOWNLOADS) {
        BufferDownload new_buffer_download{address, size};
        if (CohDir::on) {
            for (size_t offset = 0; offset < size;) {
                const GPUVAddr at = address + offset;
                const size_t mapped = gpu_memory->MaxContinuousRange(at, size - offset);
                const size_t bytes = (std::min<size_t>)(size - offset, mapped ? mapped : 4096 - (at & 4095));
                if (const auto addr = gpu_memory->GpuToCpuAddress(at); addr && mapped) {
                    new_buffer_download.pieces.push_back({offset, bytes,
                        CohDir::CaptureTicket(CohDir::Path::Dma, 0, *addr, *addr + bytes)});
                }
                offset += bytes;
            }
        }
        auto slot = slot_buffer_downloads.insert(std::move(new_buffer_download));
        const PendingDownload new_download{false, uncommitted_async_buffers.size(), slot};
        uncommitted_downloads.emplace_back(new_download);
        NoteFenceWrite(address, size);
        auto download_map = runtime.DownloadStagingBuffer(size, true);
        uncommitted_async_buffers.emplace_back(download_map);
        std::array buffers{
            buffer,
            download_map.buffer,
        };
        std::array<size_t, 2> buffer_offsets{
            buffer_offset,
            download_map.offset,
        };
        image->DownloadMemory(buffers, buffer_offsets, copies);
    } else {
        image->DownloadMemory(buffer, buffer_offset, copies);
    }
}

template <class P>
void TextureCache<P>::RefreshContents(Image& image, ImageId image_id) {
    if (True(image.flags & (ImageFlagBits::SparseLayers | ImageFlagBits::UnwrittenSparse))) {
        CheckSparseWrites(image);
    }
    if (True(image.flags & ImageFlagBits::StaleGuest) &&
        True(image.flags & ImageFlagBits::CpuModified)) {
        // EDEN_NX2_TC_STALE_SKIP: the GPU wrote this range last, guest memory holds nothing
        // current: zeroed instead of uploaded (uploaded after all where the runtime cannot
        // clear the image).
        bool zeroed = false;
        if constexpr (requires { runtime.ClearImageToZero(image); }) {
            zeroed = runtime.ClearImageToZero(image);
        }
        if (zeroed) {
            image.flags &= ~(ImageFlagBits::CpuModified | ImageFlagBits::FirstUse);
            if (False(image.flags & ImageFlagBits::Tracked)) {
                TrackImage(image, image_id);
            }
            ++stale_zero_clears;
            return;
        }
        image.flags &= ~ImageFlagBits::StaleGuest;
    }
    if (False(image.flags & ImageFlagBits::CpuModified)) {
        // Only upload modified images
        return;
    }
    image.flags &= ~ImageFlagBits::FirstUse; // what follows gives it its contents
    Nx2Perf::Add(Nx2Perf::Counter::CcTexRefresh); // copycensus
#ifdef NX2_COH_DIAG
    L5::RefreshScope l5_refresh;
    L5::Site l5_site = image.info.type == ImageType::Linear ? L5::Other : L5::Whole;
    if (L5::path && image.info.type == ImageType::Linear && image.info.num_samples == 1 &&
        image.info.resources.layers == 1 && image.info.resources.levels == 1 &&
        False(image.flags & (ImageFlagBits::Sparse | ImageFlagBits::SparseLayers |
                             ImageFlagBits::AcceleratedUpload | ImageFlagBits::Converted |
                             ImageFlagBits::Unbacked | ImageFlagBits::TrimmedLevels)) &&
        L5::Continuous(*gpu_memory, image.gpu_addr, image.guest_size_bytes)) {
        // Observe host continuity and lease ownership only. No import, page mark or protection.
        const auto address = gpu_memory->GpuToCpuAddressWalked(image.gpu_addr);
        bool unleasable{};
        if (address && (*address & 3) == 0) {
            if (const auto* host = device_memory.HostSpan(*address, image.guest_size_bytes, unleasable)) {
                l5_site = L5::Linear;
                L5::FrameAdd(L5::LinearCandidate, image.guest_size_bytes);
                if ((reinterpret_cast<uintptr_t>(host) | image.guest_size_bytes) & 0x3fff) {
                    L5::FrameAdd(L5::SharedEdge, image.guest_size_bytes);
                }
            }
        }
    }
    L5::Texture l5_texture{l5_site};
#endif
    const Nx2Perf::ScopedNs cc_refresh_ns{Nx2Perf::Counter::CcTexRefreshNs, Nx2Perf::enabled};
    VideoCommon::Nx2Profile::Scope profile_scope{VideoCommon::Nx2Profile::Zone::TextureUpload};
    Nx2Perf::CsPhaseScope cs_phase{Nx2Perf::CsPhase::Sync}; // cs_sync_ns (in a dispatch)
    static const bool census_uploads = GpuCensus::On();
    const bool census_large = census_uploads && image.guest_size_bytes >= 4_MiB;
    // ... the bytes it uploaded (the uploaded_bytes statistic's growth; partial-page refreshes
    // add theirs in RefreshPartialContents, async decodes none).
    const u64 census_uploaded_before = uploaded_bytes;
    SCOPE_EXIT {
        if (census_large) [[unlikely]] {
            GpuCensus::Add(GpuCensus::Key::Up4mBytes, uploaded_bytes - census_uploaded_before);
        }
    };
    if (census_large) [[unlikely]] {
        // EDEN_NX2_GPU_CENSUS (step 7c): an upload of a large image, at its creation or later.
        using GpuCensus::Key;
        GpuCensus::Add(Key::Up4mCount, 1);
        if (census_creating) {
            GpuCensus::Add(Key::Up4mCreation, 1);
            GpuCensus::Add(Key::Up4mJoined, census_join_count);
            if (census_join_count == 0) {
                GpuCensus::Add(Key::Up4mNoJoin, 1);
            }
            if (census_pair) {
                GpuCensus::Add(Key::Up4mPair, 1);
            }
            image.census_first_use = true;
        } else {
            GpuCensus::Add(Key::Up4mLater, 1);
        }
    }

    // EDEN_NX2_UPLOAD_TRACE=<MiB>: one line per refresh of an image of at least that size, with
    // what was dirty and what the refresh added to the uploaded_bytes statistic (counted_mib:
    // whole and by-layer uploads, not partial-page ones or async decodes; lane H boot storms).
    static const u64 upload_trace_min = [] {
        const char* value = std::getenv("EDEN_NX2_UPLOAD_TRACE");
        return value != nullptr ? std::strtoull(value, nullptr, 10) << 20 : ~u64{0};
    }();
    struct UploadTrace {
        size_t dirty_layers;
        size_t partial_pages;
        size_t partial_remaps;
        u32 flags;
        u64 uploaded_bytes;
        u64 layer_uploads;
        u64 zero_cleared_bytes;
    };
    std::optional<UploadTrace> trace;
    if (image.guest_size_bytes >= upload_trace_min) [[unlikely]] {
        size_t dirty = 0;
        for (const u64 word : image.dirty_layers) {
            dirty += static_cast<size_t>(std::popcount(word));
        }
        trace = UploadTrace{dirty, image.partial_dirty_pages.size(), image.partial_remapped.size(),
                            static_cast<u32>(image.flags), uploaded_bytes, layer_uploads,
                            zero_cleared_bytes};
    }
    SCOPE_EXIT {
        if (trace) [[unlikely]] {
            LOG_INFO(HW_GPU,
                     "nx2upload gpu={:#x} cpu={:#x} size_mib={} type={} dims={}x{}x{} layers={} "
                     "levels={} format={} flags={:#x} dirty_layers={} partial_pages={} "
                     "partial_remaps={} sparse_region={} written_mib={} counted_mib={} by_layer={} "
                     "zeroed_mib={}",
                     image.gpu_addr, image.cpu_addr, image.guest_size_bytes >> 20,
                     static_cast<u32>(image.info.type), image.info.size.width,
                     image.info.size.height, image.info.size.depth, image.info.resources.layers,
                     image.info.resources.levels, static_cast<u32>(image.info.format), trace->flags,
                     trace->dirty_layers, trace->partial_pages, trace->partial_remaps,
                     Tegra::Nx2InSparseRegion(image.gpu_addr, image.guest_size_bytes) ? 1 : 0,
                     Tegra::Nx2SparseWrittenBytes(image.gpu_addr, image.guest_size_bytes) >> 20,
                     (uploaded_bytes - trace->uploaded_bytes) >> 20,
                     layer_uploads - trace->layer_uploads,
                     (zero_cleared_bytes - trace->zero_cleared_bytes) >> 20);
        }
    };

    if (!image.partial_dirty_pages.empty() || !image.partial_remapped.empty()) {
        // Only some pages changed and the rest of the image is still tracked. The pages are
        // tracked again (NoteTrackedAgain) before their bytes are read: a CPU store marked before
        // the read and stored after it then sees the change and marks them again.
        const std::vector<u32> dirty_pages = image.partial_dirty_pages;
        const std::vector<std::pair<u64, u64>> remapped = image.partial_remapped;
        RestorePartialPages(image);
        const bool uploaded = RefreshPartialContents(image, dirty_pages, remapped);
        if (uploaded) {
            image.flags &= ~ImageFlagBits::CpuModified;
            return;
        }
        if (True(image.flags & ImageFlagBits::Tracked)) {
            UntrackImage(image, image_id); // the layout is not handled: upload it whole below
        }
    }

    image.flags &= ~ImageFlagBits::CpuModified;

    // Images uploaded by layer stay tracked while some of their layers are dirty.
    if (False(image.flags & ImageFlagBits::Tracked)) {
        TrackImage(image, image_id);
    } else {
        Core::NoteTrackedAgain(); // pages that stayed tracked: before the reads below, see above
    }

    if (True(image.flags & ImageFlagBits::SparseLayers)) {
        RefreshSparseLayers(image);
        return;
    }
    if (!image.dirty_layers.empty() && UploadWrittenLayers(image)) {
        runtime.InsertUploadMemoryBarrier();
        return;
    }
    image.dirty_layers.clear();

    if (True(image.flags & ImageFlagBits::Unbacked)) {
        // Nothing to upload into (and staging it could take tens of GB).
        runtime.TransitionImageLayout(image);
        return;
    }

    if (image.info.num_samples > 1 && !runtime.CanUploadMSAA()) {
        LOG_WARNING(HW_GPU, "MSAA image uploads are not implemented");
        runtime.TransitionImageLayout(image);
        return;
    }
    if (True(image.flags & ImageFlagBits::AsynchronousDecode)) {
        QueueAsyncDecode(image, image_id);
        return;
    }

    const bool gpu_unswizzle_enabled = Settings::values.gpu_unswizzle_enabled.GetValue();

    if (gpu_unswizzle_enabled &&
        IsPixelFormatBCn(image.info.format) &&
        image.info.type == ImageType::e3D &&
        image.info.resources.levels == 1 &&
        image.info.resources.layers == 1 &&
        MapSizeBytes(image) >= gpu_unswizzle_maxsize &&
        False(image.flags & ImageFlagBits::GpuModified) &&
        !(image.hinted && Coh::Ingress::active)) {

        QueueAsyncUnswizzle(image, image_id);
        return;
    }
    if constexpr (requires { runtime.ClearImageToZero(image); }) {
        // A large image over Switch 2 sparse blocks nobody wrote reads all zeros: clear it on the
        // GPU instead of reading and unswizzling hundreds of MB. Drivers without sparse residency
        // (KosmicKrisp) can't make it unbacked (UnwrittenSparse), so title 1's terrain pools
        // (R8/R16/RG16, 170-341 MB each) were uploaded whole at boot.
        // Invariant: a sparse block not marked written reads zero through the GPU mapping. A
        // block is marked before it gets memory (BackSparseWrite, also reached by flushes and
        // downloads through WriteBlockUnsafe -> Nx2BackSparseWrite), before ordinary memory is
        // mapped over it (Nx2GpuMemoryRegistry::MapAt; the mappings already there when the
        // region is created; nvhost-as-gpu's direct maps and remaps), when an image is joined
        // from GPU-modified ones (JoinImages) and when an unwritten sparse image is replaced
        // (ReplaceUnwrittenSparse). Render, blit, copy and compute writes into a host image don't
        // mark: they stay in the image. Marks are never cleared while the region lives.
        if (image.guest_size_bytes >= Tegra::Nx2UnwrittenSparseMinSize) {
            if (Tegra::Nx2SparseUnwritten(image.gpu_addr, image.guest_size_bytes) &&
                runtime.ClearImageToZero(image)) {
                ++zero_cleared_images;
                zero_cleared_bytes += image.guest_size_bytes;
                return;
            }
            // Partly written (title 1's ASTC and BC6H terrain arrays: 1.4-1.7 GB, 9-24% of it
            // written at boot): cleared, then only the written blocks uploaded. A hinted image
            // decides its order on a whole read instead.
            if (!(image.hinted && Coh::Ingress::active) && UploadWrittenSparse(image)) {
                return;
            }
        }
    }
    image.flags |= ImageFlagBits::GuestLoaded; // all of it, from guest memory
    // EDEN_NX2_COH_DIR: the whole image is refreshed from guest memory
#ifdef NX2_COH_DIAG
    L5::Publication l5_publish{&image, image.gpu_addr,
                               False(image.flags & ImageFlagBits::AcceleratedUpload)};
#endif
    CohDir::FeedImageUpload(reinterpret_cast<u64>(image.Handle()), image.cpu_addr,
                            image.cpu_addr + image.guest_size_bytes);
    CohCaptureDiscard(image);
    ++images_uploaded;
    uploaded_bytes += image.guest_size_bytes;
    largest_upload = (std::max<u64>)(largest_upload, image.guest_size_bytes);
    if (!UploadTrimmedOrInChunks(image)) {
        // (Size 0: MapSizeBytes is taken there. A call after the inlined size computation
        // would change this function's profiled control flow.)
        NoteBigUpload(image, 0, 1);
        auto staging = UploadStaging(MapSizeBytes(image));
        UploadImageContents(image, staging);
        runtime.InsertUploadMemoryBarrier();
    }
}

template <class P>
bool TextureCache<P>::UploadsByLayer(const ImageBase& image) const noexcept {
    // Title 1's terrain arrays (8192x8192x68 ASTC, 1.45 GB each) get a few layers streamed in at a
    // time; re-decoding all of them for each took a 2 GiB staging buffer and stalled the GPU.
    if constexpr (requires { &Runtime::AccelerateImageUploadLayers; }) {
        if (True(image.flags & ImageFlagBits::SparseLayers)) {
            return true;
        }
        return True(image.flags & ImageFlagBits::AcceleratedUpload) &&
               image.info.type == ImageType::e2D && image.info.resources.layers > 1 &&
               image.guest_size_bytes >= LayerUploadMinSize &&
               False(image.flags & (ImageFlagBits::Unbacked | ImageFlagBits::Sparse |
                                    ImageFlagBits::Remapped));
    } else {
        return false;
    }
}

template <class P>
void TextureCache<P>::MarkLayersWritten(Image& image, DAddr cpu_addr, size_t size) {
    NoteTileWrite(image, cpu_addr, size);
    if (True(image.flags & ImageFlagBits::CpuModified) && image.dirty_layers.empty()) {
        return; // all of it is dirty already
    }
    const u32 layers = static_cast<u32>(image.info.resources.layers);
    if (False(image.flags & ImageFlagBits::CpuModified)) {
        image.flags |= ImageFlagBits::CpuModified;
        image.dirty_layers.assign(Common::DivCeil(layers, 64U), 0);
    }
    const DAddr begin = (std::max<DAddr>)(cpu_addr, image.cpu_addr) - image.cpu_addr;
    const DAddr end = (std::min<DAddr>)(cpu_addr + size, image.cpu_addr + image.guest_size_bytes) -
                      image.cpu_addr;
    const u32 stride = image.info.layer_stride;
    if (end <= begin || stride == 0) {
        return;
    }
    const u32 last = (std::min)(static_cast<u32>((end - 1) / stride), layers - 1);
    for (u32 layer = static_cast<u32>(begin / stride); layer <= last; ++layer) {
        image.dirty_layers[layer / 64] |= u64{1} << (layer % 64);
    }
}

template <class P>
bool TextureCache<P>::UploadWrittenLayers(Image& image) {
    if constexpr (requires { &Runtime::AccelerateImageUploadLayers; }) {
        const u32 num_layers = static_cast<u32>(image.info.resources.layers);
        std::vector<u32> layers;
        for (u32 layer = 0; layer < num_layers; ++layer) {
            if ((image.dirty_layers[layer / 64] >> (layer % 64)) & 1) {
                layers.push_back(layer);
            }
        }
        image.dirty_layers.clear();
        if (layers.empty() || layers.size() == num_layers) {
            return false;
        }
        // EDEN_NX2_COH_DIR: these layers of the image are refreshed from guest memory
#ifdef NX2_COH_DIAG
        L5::Publication l5_publish{&image, image.gpu_addr,
                                   False(image.flags & ImageFlagBits::AcceleratedUpload)};
#endif
        CohDir::FeedImageLayerUploads(reinterpret_cast<u64>(image.Handle()), image.cpu_addr,
                                      image.info.layer_stride, layers);
        CohCaptureDiscard(image);
        UploadLayers(image, layers);
        return true;
    } else {
        return false;
    }
}

template <class P>
void TextureCache<P>::NoteTileWrite(Image& image, DAddr cpu_addr, size_t size) noexcept {
    if constexpr (requires { image.UsesSparseTiles(); }) {
        if (!image.UsesSparseTiles() ||
            (True(image.flags & ImageFlagBits::CpuModified) && image.dirty_layers.empty())) {
            return; // not by tile, or all of it is due already
        }
        const u64 begin = (std::max<DAddr>)(cpu_addr, image.cpu_addr) - image.cpu_addr;
        const u64 end = (std::min<DAddr>)(cpu_addr + size, image.cpu_addr + image.guest_size_bytes) -
                        image.cpu_addr;
        if (cpu_addr + size <= image.cpu_addr || end <= begin) {
            return;
        }
        auto& ranges = image.TileDirtyRanges();
        try {
            constexpr size_t MaxRanges = 16384;
            if (!ranges.empty() && begin <= ranges.back().second && ranges.back().first <= end) {
                ranges.back().first = (std::min)(ranges.back().first, begin);
                ranges.back().second = (std::max)(ranges.back().second, end);
            } else if (ranges.size() < MaxRanges) {
                ranges.emplace_back(begin, end);
            } else {
                // Too many to keep apart: one range over all of them (more is looked at, and
                // uploaded where mapped, than was written).
                u64 low = begin, high = end;
                for (const auto& [range_begin, range_end] : ranges) {
                    low = (std::min)(low, range_begin);
                    high = (std::max)(high, range_end);
                }
                ranges.assign(1, {low, high});
            }
        } catch (...) {
            // Out of memory for the note: every layer's bit is still set by the caller, and a
            // dirty layer without a range is due whole.
            ranges.clear();
        }
    }
}

template <class P>
void TextureCache<P>::SplitByMapping(const ImageBase& image, u64 begin, u64 end,
                                     std::vector<std::pair<u64, u64>>& mapped,
                                     std::vector<std::pair<u64, u64>>& unmapped) const {
    constexpr u64 page = u64{1} << 12; // device pages
    u64 run_begin = begin;
    bool run_mapped = false;
    // In a GPU-only region every page is mapped: to the game's memory where it mapped a tile,
    // else to the region's own, which only the GPU writes and which counts as nothing here.
    std::vector<std::pair<u64, u64>> game_tiles; // [begin, end) GPU addresses, sorted
    const bool gpu_only = Tegra::Nx2InGpuOnlyRegion(image.gpu_addr, image.guest_size_bytes);
    if (gpu_only) {
        Tegra::Nx2GpuOnlyTilesIn(image.gpu_addr + begin, end - begin, game_tiles);
    }
    size_t tile = 0;
    for (u64 offset = Common::AlignDown(begin, page); offset < end; offset += page) {
        // (The page the way the uploader's read reaches it: through the GPU page table, a small
        // mapping under a reserved big page not counted, then the device page table. Not the
        // image's first device address plus an offset.)
        const std::optional<DAddr> device = gpu_memory->GpuToCpuAddressWalked(image.gpu_addr + offset);
        bool is_mapped = device && device_memory.GetPhysicalRawAddressFromDAddr(*device) != 0;
        if (gpu_only) {
            const GPUVAddr address = image.gpu_addr + (std::max)(offset, begin);
            while (tile < game_tiles.size() && game_tiles[tile].second <= address) {
                ++tile;
            }
            is_mapped &= tile < game_tiles.size() && game_tiles[tile].first <= address;
        }
        const u64 at = (std::max)(offset, begin);
        if (at == begin) {
            run_mapped = is_mapped;
        } else if (is_mapped != run_mapped) {
            (run_mapped ? mapped : unmapped).emplace_back(run_begin, at);
            run_begin = at;
            run_mapped = is_mapped;
        }
    }
    if (run_begin < end) {
        (run_mapped ? mapped : unmapped).emplace_back(run_begin, end);
    }
}

template <class P>
void TextureCache<P>::RefreshSparseTiles(Image& image) {
#ifdef NX2_COH_DIAG
    L5::Texture l5_texture{L5::Tile};
#endif
    // (What is due, in one number: the count and the last of the noted ranges and the dirty
    // layers. A write noted since changes it, except one inside a range that is due already.)
    const auto due_mark = [&image]() -> u64 {
        u64 mark = 0;
        if constexpr (requires { image.TileDirtyRanges(); }) {
            const auto& noted = image.TileDirtyRanges();
            mark = noted.size();
            if (!noted.empty()) {
                mark = (mark * 0x9E3779B97F4A7C15ULL + noted.back().first) * 31 +
                       noted.back().second;
            }
            for (const u64 word : image.dirty_layers) {
                mark = mark * 0x100000001B3ULL + word;
            }
        }
        return mark;
    };
    if constexpr (requires { image.SparseRemapsHeld(); }) {
        if (image.SparseRemapsHeld() && image.SparseHeldDue() == due_mark()) {
            // Tiles wait for their new memory (Image::HoldTileRemaps) and cannot get it before
            // the next tick, and nothing else has become due since: what is due stays due, at
            // no cost for this use. (With new writes or mappings the refresh runs: those
            // tiles get their memory and texels now, the held ones are held again.)
            image.flags |= ImageFlagBits::CpuModified;
            return;
        }
    }
    if constexpr (requires { image.UsesSparseTiles(); }) {
        const u32 num_layers = static_cast<u32>(image.info.resources.layers);
        const u64 stride = image.info.layer_stride;
        // 1. What is due: everything for a new image, else the ranges noted (NoteTileWrite) and,
        //    whole, each dirty layer none of them lies in (a write found without its range).
        std::vector<std::pair<u64, u64>> ranges;
        if (image.dirty_layers.empty()) {
            ranges.emplace_back(0, image.guest_size_bytes);
        } else {
            ranges = std::move(image.TileDirtyRanges());
            std::ranges::sort(ranges);
            std::vector<std::pair<u64, u64>> whole_layers;
            for (u32 layer = 0; layer < num_layers; ++layer) {
                if (((image.dirty_layers[layer / 64] >> (layer % 64)) & 1) == 0) {
                    continue;
                }
                const u64 layer_begin = layer * stride;
                const bool noted = std::ranges::any_of(ranges, [&](const auto& range) {
                    return range.first < layer_begin + stride && layer_begin < range.second;
                });
                if (!noted) {
                    whole_layers.emplace_back(layer_begin, layer_begin + stride);
                }
            }
            ranges.insert(ranges.end(), whole_layers.begin(), whole_layers.end());
            std::ranges::sort(ranges);
        }
        image.TileDirtyRanges().clear();
        image.dirty_layers.clear();
        // 2. Of each layer only the levels the host keeps (an array trimmed for the memory
        //    profile), and merged.
        const s32 first_level = static_cast<s32>(image.host_level_offset);
        const u64 kept_from =
            first_level != 0 ? FullUploadSwizzles(image.info)[first_level].buffer_offset : 0;
        std::vector<std::pair<u64, u64>> due;
        const auto add_due = [&due](u64 begin, u64 end) {
            if (begin >= end) {
                return;
            }
            if (!due.empty() && begin <= due.back().second) {
                due.back().second = (std::max)(due.back().second, end);
            } else {
                due.emplace_back(begin, end);
            }
        };
        for (const auto& [range_begin, range_end] : ranges) {
            const u64 end = (std::min<u64>)(range_end, image.guest_size_bytes);
            for (u64 begin = range_begin; begin < end;) {
                const u64 layer_begin = begin / stride * stride;
                const u64 layer_end = (std::min)(layer_begin + stride, end);
                add_due((std::max)(begin, layer_begin + kept_from), layer_end);
                begin = layer_end;
            }
        }
        // 3. By the device page map: what the game maps memory at, and what it maps nothing at.
        std::vector<std::pair<u64, u64>> mapped;
        std::vector<std::pair<u64, u64>> unmapped;
        for (const auto& [begin, end] : due) {
            SplitByMapping(image, begin, end, mapped, unmapped);
        }
        const auto host_levels = [first_level](std::vector<ImageRect>& rects) {
            for (ImageRect& rect : rects) {
                rect.level -= first_level;
            }
        };
        // 4. Tiles wholly under unmapped blocks keep their memory for now.
        if (!unmapped.empty()) {
            std::vector<ImageRect> rects = ImageRowRects(image.info, unmapped, first_level, true);
            host_levels(rects);
            image.MarkTilesUnmapped(rects);
        }
        // 4b. Shared tile memory: tiles that are on the slot of memory the game has replaced
        //     keep it for now (Image::HoldTileRemaps). The guest bytes they are made of leave
        //     this refresh (no upload may reach those tiles while they are on the old slot)
        //     and are due again.
        std::function<u64(u32, u32, u32, u32)> tile_key;
        std::vector<std::pair<u64, u64>> held_ranges;
        std::vector<ImageRect> shared_tiles; // (4c: one texel each, to take their slots in 5b)
        [[maybe_unused]] const u64 shared_upload_before = tile_shared_upload_bytes;
        if constexpr (requires { image.SparseAliased(); }) {
            if (image.SparseAliased() && !mapped.empty()) {
                // One key per tile for the whole refresh: the hold (here), the dedup (4c) and
                // the bind (5) decide on the same answer, also when the game changes a mapping
                // while this runs.
                tile_key = [key = MakeTileKey(image),
                            memo = std::make_shared<std::unordered_map<u64, u64>>()](
                               u32 layer, u32 level, u32 x, u32 y) -> u64 {
                    if (x >= 1024 || y >= 1024 || level >= 16) {
                        return 0;
                    }
                    const u64 tile =
                        (u64{layer} << 24) | (u64{level} << 20) | (u64{y} << 10) | u64{x};
                    const auto [entry, is_new] = memo->try_emplace(tile, 0);
                    if (is_new) {
                        entry->second = key(layer, level, x, y);
                    }
                    return entry->second;
                };
                std::vector<ImageRect> rects = ImageRowRects(image.info, mapped, first_level);
                host_levels(rects);
                const std::vector<ImageRect> held = image.HoldTileRemaps(rects, tile_key);
                if (!held.empty()) {
                    const TileSpans spans = MakeTileSpans(image);
                    std::vector<std::pair<u64, u64>> out;
                    for (const ImageRect& rect : held) {
                        spans.BandSpans(static_cast<u32>(rect.layer),
                                        static_cast<u32>(rect.level), rect.x / spans.tile.width,
                                        rect.y / spans.tile.height, out);
                    }
                    std::ranges::sort(out);
                    out.erase(std::unique(out.begin(), out.end()), out.end());
                    // The tiles' blocks are due again in full, not only where they were due
                    // now: when a tile moves, its whole footprint is uploaded into the new
                    // slot. (Band by band: what lies between a tile's rows in the image's
                    // bytes belongs to other tiles, which are not uploaded for this one.)
                    held_ranges = out;
                    // `mapped` without those blocks.
                    std::vector<std::pair<u64, u64>> kept;
                    size_t cut = 0;
                    for (auto [begin, end] : mapped) {
                        while (cut < out.size() && out[cut].second <= begin) {
                            ++cut;
                        }
                        for (size_t at = cut; at < out.size() && out[at].first < end; ++at) {
                            const u64 hole_begin = (std::max)(out[at].first, begin);
                            const u64 hole_end = (std::min)(out[at].second, end);
                            if (hole_begin >= hole_end) {
                                continue; // (spans may overlap: already cut)
                            }
                            if (begin < hole_begin) {
                                kept.emplace_back(begin, hole_begin);
                            }
                            begin = hole_end;
                        }
                        if (begin < end) {
                            kept.emplace_back(begin, end);
                        }
                    }
                    mapped = std::move(kept);
                }
                // 4c. One upload per slot: where several tiles that are due show the same
                //     memory (a write the game made shows at every layer its pool is mapped
                //     at), the first uploads and the others only take the slot afterwards
                //     (step 5b). By column: the tiles one above the other in a band are made
                //     of the same blocks, so their bytes are left out only when all of them
                //     have an earlier tile with their key. Levels where a tile is not a whole
                //     part of a band are not looked at.
                const TileSpans spans = MakeTileSpans(image);
                std::unordered_set<u64> owned;
                std::unordered_set<u64> seen_columns;
                std::vector<std::pair<u64, u64>> shared_spans;
                rects = ImageRowRects(image.info, mapped, first_level);
                host_levels(rects);
                for (const ImageRect& rect : rects) {
                    const u32 level = static_cast<u32>(rect.level);
                    const size_t guest_level = level + static_cast<u32>(first_level);
                    if (guest_level >= spans.bands.size()) {
                        continue;
                    }
                    const LevelBands& band = spans.bands[guest_level];
                    // (Nor in the mip tail: a layer's own memory, never a shared slot.)
                    if (level >= image.SparseTailLevel() || band.band_px < spans.tile.height ||
                        band.band_px % spans.tile.height != 0 ||
                        spans.tile.width % band.block_px != 0) {
                        continue;
                    }
                    const u32 per_band = band.band_px / spans.tile.height;
                    const u32 layer = static_cast<u32>(rect.layer);
                    const u32 x1 = Common::DivCeil(rect.x + rect.width, spans.tile.width);
                    const u32 y1 = Common::DivCeil(rect.y + rect.height, spans.tile.height);
                    for (u32 y = rect.y / spans.tile.height / per_band * per_band; y < y1;
                         y += per_band) {
                        for (u32 x = rect.x / spans.tile.width; x < x1; ++x) {
                            u64 begin = 0, end = 0;
                            if (!spans.Span(layer, level, x, y, begin, end) ||
                                !seen_columns.insert(begin).second) {
                                continue;
                            }
                            // Due in full? Only then does its upload fill its tiles' slots
                            // entirely, and only then may another column lean on it.
                            const auto range = std::ranges::upper_bound(
                                mapped, begin, {}, &std::pair<u64, u64>::first);
                            const bool whole = range != mapped.begin() &&
                                               std::prev(range)->second >= end;
                            // The column's keys: all there and all owned already?
                            boost::container::small_vector<u64, 8> keys;
                            bool all_owned = true;
                            for (u32 row = y; row < y + per_band; ++row) {
                                u64 row_begin = 0, row_end = 0;
                                if (!spans.Span(layer, level, x, row, row_begin, row_end)) {
                                    break; // past the level's last row
                                }
                                const u64 key = tile_key(layer, level, x, row);
                                keys.push_back(key);
                                all_owned &= key != 0 && owned.contains(key);
                            }
                            if (all_owned && !keys.empty()) {
                                shared_spans.emplace_back(begin, end);
                                for (u32 row = y; row < y + static_cast<u32>(keys.size()); ++row) {
                                    shared_tiles.push_back({
                                        .level = static_cast<s32>(level),
                                        .layer = static_cast<s32>(layer),
                                        .x = x * spans.tile.width,
                                        .y = row * spans.tile.height,
                                        .width = 1,
                                        .height = 1,
                                    });
                                }
                                continue;
                            }
                            for (const u64 key : keys) {
                                if (whole && key != 0) {
                                    owned.insert(key);
                                }
                            }
                        }
                    }
                }
                if (!shared_spans.empty()) {
                    std::ranges::sort(shared_spans);
                    std::vector<std::pair<u64, u64>> kept;
                    size_t cut = 0;
                    for (auto [begin, end] : mapped) {
                        while (cut < shared_spans.size() && shared_spans[cut].second <= begin) {
                            ++cut;
                        }
                        for (size_t at = cut;
                             at < shared_spans.size() && shared_spans[at].first < end; ++at) {
                            const u64 hole_begin = (std::max)(shared_spans[at].first, begin);
                            const u64 hole_end = (std::min)(shared_spans[at].second, end);
                            if (hole_begin >= hole_end) {
                                continue;
                            }
                            if (begin < hole_begin) {
                                kept.emplace_back(begin, hole_begin);
                            }
                            tile_shared_upload_bytes += hole_end - hole_begin;
                            begin = hole_end;
                        }
                        if (begin < end) {
                            kept.emplace_back(begin, end);
                        }
                    }
                    mapped = std::move(kept);
                }
            }
        }
        // 5. Mapped ranges, in groups of upload batches (at most batch_size each) that the
        //    staging budget admits together: a group's tiles get memory in one sparse bind,
        //    then its batches upload. Only what is uploaded here is bound: a tile with memory
        //    and no upload would show what its heap slot held before. A refresh within the
        //    budget is one group, so one bind.
        const u64 batch_size = (std::min<u64>)(32_MiB, StagingBudget());
        std::vector<std::pair<u64, u64>> pieces;
        u64 mapped_bytes = 0;
        for (const auto& [begin, end] : mapped) {
            for (u64 low = begin; low < end; low += batch_size) {
                pieces.emplace_back(low, (std::min)(low + batch_size, end));
            }
            mapped_bytes += end - begin;
        }
        RowsLease rows{*this};
        Common::ScratchBuffer<u8>& data = *rows;
        std::vector<size_t> batch_ends;
        bool uploaded = false;
        bool put_off = false; // part of what is due was left for the next use
        for (size_t next = 0; next < pieces.size();) {
            const size_t group_first = next;
            u64 group_bytes = 0;
            batch_ends.clear();
            while (next < pieces.size()) {
                size_t end = next;
                u64 bytes = 0;
                while (end < pieces.size() &&
                       (end == next ||
                        bytes + pieces[end].second - pieces[end].first <= batch_size)) {
                    bytes += pieces[end].second - pieces[end].first;
                    ++end;
                }
                if (group_bytes != 0 && group_bytes + bytes > StagingBudget()) {
                    break; // the next group, once this one is in flight
                }
                if (!ReserveStaging(group_bytes + bytes)) {
                    staging_deferrals -= group_bytes != 0 ? 1 : 0; // (asked again below)
                    break;
                }
                group_bytes += bytes;
                batch_ends.push_back(end);
                next = end;
            }
            if (batch_ends.empty()) {
                // No room in the staging budget now (a dispatch is being set up: what is in
                // flight can be neither submitted nor waited for). The rest is due again and
                // comes with the image's next use; its tiles get memory then.
                put_off = true;
                image.flags |= ImageFlagBits::CpuModified;
                image.dirty_layers.assign(Common::DivCeil(num_layers, 64U), 0);
                auto& dirty = image.TileDirtyRanges();
                for (size_t piece = group_first; piece < pieces.size(); ++piece) {
                    dirty.push_back(pieces[piece]);
                    mapped_bytes -= pieces[piece].second - pieces[piece].first;
                    const u32 last = static_cast<u32>((pieces[piece].second - 1) / stride);
                    for (u32 layer = static_cast<u32>(pieces[piece].first / stride);
                         layer <= last && layer < num_layers; ++layer) {
                        image.dirty_layers[layer / 64] |= u64{1} << (layer % 64);
                    }
                }
                break;
            }
            {
                std::vector<ImageRect> tiles = ImageRowRects(
                    image.info, std::span{pieces}.subspan(group_first, next - group_first),
                    first_level);
                host_levels(tiles);
                const u64 bound_bytes = ImageMemoryBytes(image);
                bool bound = false;
                if constexpr (requires { image.SparseAliased(); }) {
                    if (image.SparseAliased()) {
                        if (!tile_key) {
                            tile_key = MakeTileKey(image);
                        }
                        bound = image.BindTilesAliased(tiles, tile_key);
                    } else {
                        bound = image.BindTiles(tiles);
                    }
                } else {
                    bound = image.BindTiles(tiles);
                }
                if (True(image.flags & ImageFlagBits::Registered)) {
                    total_used_memory += ImageMemoryBytes(image) - bound_bytes;
                }
                if (bound) {
                    tile_oom_frame = 0;
                } else {
                    // No device memory for some of the group's tiles (they read zero; the
                    // group still uploads into those that got memory). The group and what
                    // follows it is due again; NoteTileOutOfMemory makes room meanwhile, or
                    // ends the session when that did not help.
                    NoteTileOutOfMemory(image);
                    put_off = true;
                    image.flags |= ImageFlagBits::CpuModified;
                    image.dirty_layers.assign(Common::DivCeil(num_layers, 64U), 0);
                    auto& dirty = image.TileDirtyRanges();
                    for (size_t piece = group_first; piece < pieces.size(); ++piece) {
                        dirty.push_back(pieces[piece]);
                        const u32 last = static_cast<u32>((pieces[piece].second - 1) / stride);
                        for (u32 layer = static_cast<u32>(pieces[piece].first / stride);
                             layer <= last && layer < num_layers; ++layer) {
                            image.dirty_layers[layer / 64] |= u64{1} << (layer % 64);
                        }
                    }
                    for (size_t piece = next; piece < pieces.size(); ++piece) {
                        mapped_bytes -= pieces[piece].second - pieces[piece].first;
                    }
                    next = pieces.size(); // (this group's batches, then the loop ends)
                }
            }
            size_t first = group_first;
            for (const size_t end : batch_ends) {
                rows.Reset();
#ifdef NX2_COH_DIAG
                L5::ReadScope l5_read{L5::ReadRows, image.gpu_addr, image.guest_size_bytes};
#endif
                auto plan = PlanImageRows(*gpu_memory, image.gpu_addr, image.info,
                                          std::span{pieces}.subspan(first, end - first),
                                          draw_setup_in_progress, data);
                auto& copies = plan.copies;
                first = end;
                if (copies.empty()) {
                    continue; // padding between levels or layers
                }
                for (BufferImageCopy& copy : copies) {
                    copy.image_subresource.base_level -= first_level;
                }
                auto staging = StageImageRows(image, plan, data);
                image.UploadMemory(staging, copies);
                uploaded = true;
                ++tile_uploads;
            }
        }
        // 5b. The tiles 4c left without an upload take the slot of their key, which a tile
        //     uploaded above (or earlier) holds. Where there is none after all (its upload
        //     was put off, or memory ran out) the tile's bytes are due again. So are all of
        //     them when any upload was put off: the tile they lean on may have got its slot
        //     and only the first part of its texels (a staging group ends inside it), and a
        //     slot filled in part must not show at more tiles than the one that waits for
        //     the rest.
        if constexpr (requires { image.SparseAliased(); }) {
            if (!shared_tiles.empty()) {
                std::vector<ImageRect> left;
                const u64 bound_bytes = ImageMemoryBytes(image);
                if (put_off) {
                    left = shared_tiles;
                    tile_shared_upload_bytes = shared_upload_before; // (uploaded after all)
                } else if (!image.BindTilesAliased(shared_tiles, tile_key, nullptr, &left)) {
                    NoteTileOutOfMemory(image); // (a layer's mip tail found no memory)
                }
                if (True(image.flags & ImageFlagBits::Registered)) {
                    total_used_memory += ImageMemoryBytes(image) - bound_bytes;
                }
                if (!left.empty()) {
                    const TileSpans spans = MakeTileSpans(image);
                    for (const ImageRect& rect : left) {
                        u64 begin = 0, end = 0;
                        if (spans.Span(static_cast<u32>(rect.layer), static_cast<u32>(rect.level),
                                       rect.x / spans.tile.width, rect.y / spans.tile.height,
                                       begin, end)) {
                            held_ranges.emplace_back(begin, end);
                        }
                    }
                }
            }
        }
        tile_upload_bytes += mapped_bytes;
        if (uploaded) {
            ++images_uploaded;
            uploaded_bytes += mapped_bytes;
            runtime.InsertUploadMemoryBarrier();
        } else {
            runtime.TransitionImageLayout(image);
        }
        if (!held_ranges.empty()) {
            // (After the branches above, which set the dirty layers anew.)
            image.flags |= ImageFlagBits::CpuModified;
            if (image.dirty_layers.empty()) {
                image.dirty_layers.assign(Common::DivCeil(num_layers, 64U), 0);
            }
            auto& dirty = image.TileDirtyRanges();
            for (const auto& [begin, end] : held_ranges) {
                dirty.emplace_back(begin, end);
                const u32 last = static_cast<u32>((end - 1) / stride);
                for (u32 layer = static_cast<u32>(begin / stride);
                     layer <= last && layer < num_layers; ++layer) {
                    image.dirty_layers[layer / 64] |= u64{1} << (layer % 64);
                }
            }
            ++tile_remaps_held;
            if constexpr (requires { image.SparseHeldDue(); }) {
                image.SparseHeldDue() = due_mark();
            }
        }
        // 6. Unmapped tiles keep their memory until all the images' together are over the
        //    slack: ApplyMemoryPressure (the 30-frame step) looks.
        tile_unbind_due |= image.SparseUnmappedBytes() != 0;
    }
}

template <class P>
TileSpans TextureCache<P>::MakeTileSpans(const Image& image) {
    TileSpans spans{};
    if constexpr (requires { image.SparseTileSize(); }) {
        spans.bands = ImageRowBands(image.info);
        spans.tile = image.SparseTileSize();
        spans.size = image.info.size;
        spans.layer_stride = image.info.layer_stride;
        spans.first_level = image.host_level_offset;
    }
    return spans;
}

template <class P>
std::function<u64(u32, u32, u32, u32)> TextureCache<P>::MakeTileKey(const Image& image) {
    // A tile's backing key: where in the host's memory the guest bytes it is made of lie, with
    // its place in the level. The game maps the same memory at several layers of an array (a
    // pool of a few layers behind many virtual ones): their tiles at the same place then have
    // the same bytes, unswizzle to the same texels and share one heap slot. The bytes are the
    // blocks the tile's rectangle touches (LevelBands); they must be one run in host memory, or
    // the tile is not shared (key 0).
    if constexpr (requires { image.SparseTileSize(); }) {
        auto spans = std::make_shared<const TileSpans>(MakeTileSpans(image));
        // The host address of a guest byte the way the uploader reaches it: the image's GPU
        // address through the GPU page table, then the device page table. (Not the image's
        // first device address plus an offset: that holds only for a mapping that is linear.)
        Tegra::MemoryManager* const memory = gpu_memory;
        const GPUVAddr base = image.gpu_addr;
        struct Run {
            GPUVAddr begin;
            GPUVAddr end;
            u64 host;
        };
        auto run = std::make_shared<Run>();
        return [this, spans, memory, base, run](u32 layer, u32 level, u32 x, u32 y) -> u64 {
            constexpr u64 Page = u64{1} << 12;
            u64 begin = 0, end = 0;
            if (x >= 1024 || y >= 1024 || level >= 16 ||
                !spans->Span(layer, level, x, y, begin, end)) {
                return 0;
            }
            const auto raw = [&](GPUVAddr address) -> u64 {
                const std::optional<DAddr> device = memory->GpuToCpuAddressWalked(address);
                return device ? device_memory.GetPhysicalRawAddressFromDAddr(*device) : 0;
            };
            const GPUVAddr from = base + begin;
            const GPUVAddr to = base + end;
            // One run in host memory: found once, page by page on absolute page boundaries, a
            // good way past the tile, and kept for the tiles that follow (they are asked in
            // order; the mappings do not change while this function lives).
            if (from < run->begin || to > run->end) {
                constexpr u64 MaxRun = 4_MiB;
                const GPUVAddr start = Common::AlignDown(from, Page);
                const u64 host = raw(start);
                GPUVAddr at = start + Page;
                if (host != 0) {
                    while (at < start + MaxRun && raw(at) == host + (at - start)) {
                        at += Page;
                    }
                }
                *run = {start, host != 0 ? at : start, host};
                if (to > run->end) {
                    return 0;
                }
            }
            const u64 first = run->host + (from - run->begin);
            if (first >= (u64{1} << 40)) {
                return 0;
            }
            return (first << 24) | (u64{level} << 20) | (u64{y} << 10) | u64{x};
        };
    } else {
        return {};
    }
}

template <class P>
void TextureCache<P>::NoteTileOutOfMemory(const Image& image) noexcept {
    // First: make room. The collector runs at the next frame tick against thresholds a
    // quarter under what is in use, and every unmapped tile is unbound as on a pressure
    // warning; the image's next use tries again. Still nothing after TileOomFrames: the
    // session ends cleanly (what an allocation failure means everywhere else).
    constexpr u64 TileOomFrames = 120;
    try {
        if (tile_oom_frame == 0) {
            tile_oom_frame = (std::max<u64>)(frame_tick, 1);
            tile_oom_limit = total_used_memory - total_used_memory / 4;
            critical_memory = (std::min)(critical_memory, tile_oom_limit);
            expected_memory = (std::min)(expected_memory, tile_oom_limit - tile_oom_limit / 16);
            tile_pressure_due = true;
            LOG_WARNING(HW_GPU, "Sparse image {:#x}: no device memory for its tiles; collecting "
                                "down to {} MiB and trying again",
                        image.gpu_addr, tile_oom_limit >> 20);
            return;
        }
        if (frame_tick - tile_oom_frame < TileOomFrames) {
            return;
        }
        Common::HostFault::Report(
            Common::HostFault::Kind::OutOfMemory,
            fmt::format("sparse image {:#x}: no device memory for its tiles after {} frames of "
                        "collecting (VK_ERROR_OUT_OF_DEVICE_MEMORY)",
                        image.gpu_addr, frame_tick - tile_oom_frame));
    } catch (...) {
    }
}

template <class P>
void TextureCache<P>::ApplyMemoryPressure() noexcept {
    namespace Pressure = Common::MemoryPressure;
    try {
        const u64 events = Pressure::Events();
        // A new warning: tiles the game has unmapped go now, whatever the slack. Without one,
        // those over the slack that a refresh could not unbind yet (marked in its own tick).
        const bool warned = std::exchange(pressure_events_seen, events) != events;
        // (A warning is served only when every image could unbind: tiles marked in a tick the
        // GPU has not finished wait, and the warning waits with them.)
        const bool all = warned || tile_pressure_due;
        if (all || tile_unbind_due) {
            if constexpr (requires(Image& image) { image.UnbindUnmappedTiles(); }) {
                // The slack is one total for all the images with memory by tile.
                const u64 slack = Common::MemProfile::Get().sparse_tile_slack;
                tile_unbind_due = false;
                tile_pressure_due = false;
                boost::container::small_vector<Image*, 8> tiled;
                u64 unmapped = 0;
                for (const auto [image_id, image] : slot_images) {
                    if (!image->UsesSparseTiles()) {
                        continue;
                    }
                    // (Heap slots of earlier unbinds come free once the GPU is done with them.)
                    tile_unbind_due |= image->SettleTileSlots();
                    if (True(image->flags & ImageFlagBits::Registered)) {
                        tiled.push_back(image);
                        unmapped += image->SparseUnmappedBytes();
                    }
                }
                u64 unbound = 0;
                if (all || unmapped > slack) {
                    for (Image* const image : tiled) {
                        const u64 bytes = image->UnbindUnmappedTiles();
                        tile_unbind_due |= bytes != 0; // (their slots are to settle)
                        unbound += bytes;
                    }
                    // What could not go yet (marked in a tick the GPU has not finished).
                    // (Counted again: with shared slots an unbind may free no memory.)
                    u64 left = 0;
                    for (Image* const image : tiled) {
                        left += image->SparseUnmappedBytes();
                    }
                    tile_unbind_due |= left > slack;
                    tile_pressure_due = all && left != 0;
                    tile_unbind_due |= tile_pressure_due;
                }
                tile_unbound_bytes += unbound;
                total_used_memory -= (std::min)(total_used_memory, unbound);
                if (warned) {
                    LOG_INFO(HW_GPU, "Memory pressure: {} MiB of unmapped sparse tiles unbound",
                             unbound >> 20);
                }
            }
        }
        // (Memory pressure does not move the collector's thresholds. The Low profile lowered
        // them to under what the cache used for as long as the pressure lasted: the collector
        // then wrote GPU-written textures back to guest memory and evicted textures after 10
        // to 25 idle frames, which under a forced warning cost three to ten times the
        // re-creations and uploads and gave no memory back that a run without it did not.
        // Textures that can be loaded again go after IdleFrames in any case.)
        // NoteTileOutOfMemory's clamp, while a tile bind still waits for memory (and a while
        // after: the collector's frees take frames to arrive).
        if (tile_oom_frame != 0) {
            if (frame_tick - tile_oom_frame > 600) {
                tile_oom_frame = 0;
            } else if (tile_oom_limit < critical_memory) {
                critical_memory = tile_oom_limit;
                expected_memory = (std::min)(expected_memory, tile_oom_limit - tile_oom_limit / 16);
            }
        }
    } catch (...) {
    }
}

template <class P>
u64 TextureCache<P>::VerifyTileContents(Image& image,
                                        std::span<const std::pair<u64, u64>> mapped,
                                        u64& checked) {
    // Reads spans of the top level the host keeps back from the host image and compares them
    // with what guest memory unswizzles to now. First the spans of tiles that are on one slot
    // (two layers the game maps the same memory at): each must show what its own layer's
    // memory holds, which they only both do when the slot is the right one for both. Where
    // nothing is shared yet, a few mapped spans in different places instead.
    // The level is filled from the game's memory in the games known (their GPU writes go to the
    // lower levels); a game that writes it on the GPU would show differences that are none,
    // which is why the log line says when the GPU has written the image.
    u64 differ = 0;
    if constexpr (requires { runtime.DownloadStagingBuffer(size_t{}); }) {
        if (mapped.empty()) {
            return 0;
        }
        constexpr size_t Samples = 4;
        constexpr u64 Span = 64_KiB;
        struct Sample {
            std::vector<u8> expected;
            decltype(runtime.DownloadStagingBuffer(size_t{})) staging;
        };
        std::vector<Sample> samples;
        const TileSpans spans = MakeTileSpans(image);
        const s32 first_level = static_cast<s32>(image.host_level_offset);
        const size_t top = static_cast<size_t>(first_level);
        if (top + 1 >= spans.bands.size() || spans.layer_stride == 0) {
            return 0;
        }
        // One span read back; false when it is not whole rows of whole blocks (a clipped copy
        // leaves padding unwritten) or lies in a level the host does not keep.
        const auto take = [&](u64 at, u64 size) {
            const std::array range{std::pair<u64, u64>{at, at + size}};
            Sample sample;
            auto copies = UnswizzleImageRows(*gpu_memory, image.gpu_addr, image.info, range,
                                             sample.expected);
            const bool whole = std::ranges::all_of(copies, [&](const BufferImageCopy& copy) {
                return copy.image_subresource.base_level >= first_level &&
                       copy.buffer_row_length == copy.image_extent.width &&
                       copy.buffer_image_height == copy.image_extent.height;
            });
            if (copies.empty() || sample.expected.empty() || !whole) {
                return false;
            }
            for (BufferImageCopy& copy : copies) {
                copy.image_subresource.base_level -= first_level;
            }
            sample.staging = runtime.DownloadStagingBuffer(sample.expected.size());
            image.DownloadMemory(sample.staging, copies);
            samples.push_back(std::move(sample));
            return true;
        };
        // (A tile's span takes in its neighbours in the band: all of it has to be mapped.)
        const auto is_mapped = [&](u64 begin, u64 end) {
            const auto next = std::ranges::upper_bound(
                mapped, begin, {}, [](const std::pair<u64, u64>& range) { return range.first; });
            return next != mapped.begin() && std::prev(next)->second >= end;
        };
        u64 shared_taken = 0;
        for (const auto& [layer, other, x, y] : image.SparseSharedPairs(Samples)) {
            for (const u32 pair_layer : {layer, other}) {
                u64 begin = 0, end = 0;
                if (spans.Span(pair_layer, 0, x, y, begin, end) && is_mapped(begin, end)) {
                    shared_taken += take(begin, end - begin) ? 1 : 0;
                }
            }
        }
        if (samples.empty()) {
            // The stretches of whole blocks of the level that are mapped, layer by layer (the
            // game maps the upper levels in pieces of a few tiles, most of which have nothing
            // of this level in them), and of those a few, in different places.
            const u64 level_begin = spans.bands[top].offset;
            const u64 level_end = spans.bands[top + 1].offset;
            const u64 block = (std::max<u64>)(spans.bands[top].block_bytes, 1);
            const u64 stride = spans.layer_stride;
            std::vector<std::pair<u64, u64>> stretches;
            for (const auto& [begin, end] : mapped) {
                for (u64 layer = begin / stride; layer * stride < end; ++layer) {
                    const u64 base = layer * stride + level_begin;
                    const u64 low = (std::max)(begin, base);
                    const u64 high = (std::min)(end, layer * stride + level_end);
                    if (low >= high) {
                        continue;
                    }
                    const u64 first = base + Common::AlignUp(low - base, block);
                    const u64 last = base + Common::AlignDown(high - base, block);
                    if (first < last) {
                        stretches.emplace_back(first, last);
                    }
                }
            }
            for (size_t index = 0; index < Samples && !stretches.empty(); ++index) {
                const auto& [first, last] = stretches[stretches.size() * index / Samples];
                const u64 size = (std::min)(Common::AlignUp(Span, block), last - first);
                const u64 room = last - first - size;
                take(first + Common::AlignDown((std::min)(room, index * 5 * Span), block), size);
            }
        }
        if (samples.empty()) {
            LOG_INFO(HW_GPU, "Sparse tiles readback: image {:#x} layers {} spans 0 bad 0 shared 0",
                     image.gpu_addr, image.info.resources.layers);
            return 0;
        }
        if (!runtime.Finish()) [[unlikely]] {
            return 0;
        }
        for (const Sample& sample : samples) {
            ++checked;
            differ += std::memcmp(sample.expected.data(), sample.staging.mapped_span.data(),
                                  sample.expected.size()) != 0;
        }
        if (differ != 0) {
            LOG_ERROR(HW_GPU, "Sparse tiles verify: image {:#x}{}: {} of {} sampled spans differ "
                              "from guest memory ({} of the spans are of tiles on a shared slot)",
                      image.gpu_addr,
                      True(image.flags & ImageFlagBits::GpuModified) ? " (written by the GPU)" : "",
                      differ, samples.size(), shared_taken);
        }
        // (Per image and pass, so that a run can say which images were read back at all.)
        LOG_INFO(HW_GPU, "Sparse tiles readback: image {:#x} layers {} spans {} bad {} shared {}",
                 image.gpu_addr, image.info.resources.layers, samples.size(), differ,
                 shared_taken);
        verify_shared += shared_taken;
    }
    return differ;
}

template <class P>
void TextureCache<P>::VerifySparseTiles() noexcept {
    static const bool enabled = [] {
        const char* const value = std::getenv("EDEN_NX2_SPARSE_TILES_VERIFY");
        return value != nullptr && value[0] == '1';
    }();
    if (!enabled) {
        return;
    }
    if constexpr (requires(Image& image) { image.UsesSparseTiles(); }) {
        try {
            u64 arrays = 0, pending = 0, mapped_bytes = 0, bound_bytes = 0, unmapped_bytes = 0;
            u64 missing = 0;
            u64 alias_stale = 0, alias_tiles = 0, alias_slots = 0, alias_differ = 0;
            u64 alias_alone = 0;
            u64 alias_checked = 0;
            verify_shared = 0;
            for (const auto [image_id, image] : slot_images) {
                if (!image->UsesSparseTiles() || False(image->flags & ImageFlagBits::Registered)) {
                    continue;
                }
                ++arrays;
                bound_bytes += image->SparseBoundBytes();
                unmapped_bytes += image->SparseUnmappedBytes();
                std::vector<std::pair<u64, u64>> mapped;
                std::vector<std::pair<u64, u64>> unmapped;
                SplitByMapping(*image, 0, image->guest_size_bytes, mapped, unmapped);
                for (const auto& [begin, end] : mapped) {
                    mapped_bytes += end - begin;
                }
                if (True(image->flags & ImageFlagBits::CpuModified)) {
                    ++pending; // written since its last upload: its new tiles come with that
                    continue;
                }
                const s32 first_level = static_cast<s32>(image->host_level_offset);
                std::vector<ImageRect> rects = ImageRowRects(image->info, mapped, first_level);
                for (ImageRect& rect : rects) {
                    rect.level -= first_level;
                }
                const u64 image_missing = image->MissingTiles(rects);
                if (image_missing != 0) {
                    LOG_ERROR(HW_GPU, "Sparse tiles verify: image {:#x} has {} mapped tiles "
                                      "without memory",
                              image->gpu_addr, image_missing);
                }
                missing += image_missing;
                if (image->SparseAliased()) {
                    // Sharing: every mapped tile is on the slot of what backs it now (so tiles
                    // with the same backing are on one slot and read the same).
                    const auto key = MakeTileKey(*image);
                    const Extent2D tile = image->SparseTileSize();
                    u64 stale = 0;
                    for (const ImageRect& rect : rects) {
                        const u32 x1 = Common::DivCeil(rect.x + rect.width, tile.width);
                        const u32 y1 = Common::DivCeil(rect.y + rect.height, tile.height);
                        for (u32 y = rect.y / tile.height; y < y1; ++y) {
                            for (u32 x = rect.x / tile.width; x < x1; ++x) {
                                const u32 layer = static_cast<u32>(rect.layer);
                                const u32 level = static_cast<u32>(rect.level);
                                const auto [held, bound] =
                                    image->SparseTileSlotKey(layer, level, x, y);
                                if (!bound) {
                                    continue;
                                }
                                // (On a slot of its own although it could share: a layer bound
                                // whole for a GPU write. Counted, no fault.)
                                // (Nor a tile on a shared slot that is partly unmapped now,
                                // so has no key: it keeps the old texels there, as accepted.)
                                const u64 wanted = key(layer, level, x, y);
                                alias_alone += held == 0 && wanted != 0 ? 1 : 0;
                                stale += held != 0 && wanted != 0 && held != wanted ? 1 : 0;
                            }
                        }
                    }
                    if (stale != 0) {
                        LOG_ERROR(HW_GPU, "Sparse tiles verify: image {:#x} has {} mapped tiles "
                                          "on the slot of other memory than backs them now",
                                  image->gpu_addr, stale);
                    }
                    alias_stale += stale;
                    const auto [tiles, slots] = image->SparseTileCounts();
                    alias_tiles += tiles;
                    alias_slots += slots;
                    alias_differ += VerifyTileContents(*image, mapped, alias_checked);
                }
            }
            LOG_INFO(HW_GPU, "Sparse tiles verify: {} arrays ({} with writes pending), mapped {} "
                             "MiB, bound {} MiB, of it unmapped {} MiB, unbound so far {} MiB, "
                             "missing tiles {}",
                     arrays, pending, mapped_bytes >> 20, bound_bytes >> 20, unmapped_bytes >> 20,
                     tile_unbound_bytes >> 20, missing);
            if (alias_tiles != 0) {
                LOG_INFO(HW_GPU, "Sparse tiles verify, sharing: {} tiles on {} slots, {} on a "
                                 "stale slot, {} alone that could share, {} of {} sampled spans "
                                 "differ from guest memory ({} of the spans are of tiles on a "
                                 "shared slot)",
                         alias_tiles, alias_slots, alias_stale, alias_alone, alias_differ,
                         alias_checked, verify_shared);
            }
        } catch (...) {
        }
    }
}

template <class P>
void TextureCache<P>::RefreshSparseLayers(Image& image) {
    if constexpr (requires { image.UsesSparseTiles(); }) {
        if (image.UsesSparseTiles()) {
            RefreshSparseTiles(image);
            return;
        }
    }
    if constexpr (requires { &Image::BindLayers; }) {
        // The layers written since the last upload, or, for a new image, every layer any of whose
        // blocks has been written.
        const u32 num_layers = static_cast<u32>(image.info.resources.layers);
        const u64 stride = image.info.layer_stride;
        std::vector<u32> layers;
        for (u32 layer = 0; layer < num_layers; ++layer) {
            const bool written =
                image.dirty_layers.empty()
                    ? !Tegra::Nx2SparseUnwritten(image.gpu_addr + layer * stride, stride)
                    : ((image.dirty_layers[layer / 64] >> (layer % 64)) & 1) != 0;
            if (written) {
                layers.push_back(layer);
            }
        }
        image.dirty_layers.clear();
        const std::vector<u32> bound =
            layers.empty() ? std::vector<u32>{} : BindSparseLayers(image, layers);
        // Uploaded as far as the staging budget has room now; the rest with the next use.
        const size_t uploaded = bound.empty() ? 0 : UploadLayers(image, bound, true);
        if (bound.size() < layers.size() || uploaded < bound.size()) {
            // Without memory, the layers read as zero although written (over the cap or out of
            // memory, logged there); those and the ones not uploaded yet are due again, so the
            // next use of the image tries again.
            omitted_written_layers += layers.size() - bound.size();
            image.flags |= ImageFlagBits::CpuModified;
            image.dirty_layers.assign(Common::DivCeil(num_layers, 64U), 0);
            for (const u32 layer : layers) {
                const auto at = std::ranges::find(bound, layer);
                if (at == bound.end() || static_cast<size_t>(at - bound.begin()) >= uploaded) {
                    image.dirty_layers[layer / 64] |= u64{1} << (layer % 64);
                }
            }
        }
        if (uploaded == 0) {
            runtime.TransitionImageLayout(image);
            return;
        }
        runtime.InsertUploadMemoryBarrier();
    }
}

template <class P>
void TextureCache<P>::CheckSparseWrites(Image& image) {
    const u64 generation = Tegra::Nx2SparseWriteGeneration();
    if (image.sparse_write_generation == generation) {
        return;
    }
    image.sparse_write_generation = generation;
    if (True(image.flags & ImageFlagBits::UnwrittenSparse)) {
        if (False(image.flags & ImageFlagBits::Remapped) &&
            !Tegra::Nx2SparseUnwritten(image.gpu_addr, image.guest_size_bytes)) {
            // Written at last: a backed image replaces it where it is used next (as WriteMemory).
            image.flags |= ImageFlagBits::CpuModified | ImageFlagBits::Remapped;
            ++unnotified_unwritten;
            Nx2Diag::Note(Nx2Diag::Counter::SparseWriteNotificationMissed, [&] {
                return fmt::format("unwritten sparse image {:#x} written without a notification",
                                   image.gpu_addr);
            });
        }
        return;
    }
    // SparseLayers: the layers whose written bytes changed are uploaded again. The first check
    // (before the image's first upload, which reads every written layer) only takes them down.
    const u32 num_layers = static_cast<u32>(image.info.resources.layers);
    const u64 stride = image.info.layer_stride;
    const bool first = image.sparse_layer_written.empty();
    image.sparse_layer_written.resize(num_layers);
    for (u32 layer = 0; layer < num_layers; ++layer) {
        const u64 written = Tegra::Nx2SparseWrittenBytes(image.gpu_addr + layer * stride, stride);
        if (std::exchange(image.sparse_layer_written[layer], written) == written || first) {
            continue;
        }
        if (True(image.flags & ImageFlagBits::CpuModified) && image.dirty_layers.empty()) {
            continue; // all of it is due already
        }
        if (False(image.flags & ImageFlagBits::CpuModified)) {
            image.flags |= ImageFlagBits::CpuModified;
            image.dirty_layers.assign(Common::DivCeil(num_layers, 64U), 0);
        }
        if (((image.dirty_layers[layer / 64] >> (layer % 64)) & 1) == 0) {
            image.dirty_layers[layer / 64] |= u64{1} << (layer % 64);
            ++unnotified_sparse_layers;
            Nx2Diag::Note(Nx2Diag::Counter::SparseWriteNotificationMissed, [&] {
                return fmt::format("sparse image {:#x} layer {} written without a notification",
                                   image.gpu_addr, layer);
            });
        }
    }
}

template <class P>
void TextureCache<P>::PrepareSparseLayersWrite(Image& image, std::span<const u32> layers) {
    if constexpr (requires { &Image::BindLayers; }) {
        if (False(image.flags & ImageFlagBits::SparseLayers)) {
            return;
        }
        std::vector<u32> fresh;
        // (With memory by tile a layer the game maps part of has some memory: every tile of it.)
        const auto has_memory = [&image](u32 layer) {
            if constexpr (requires { image.SparseLayerWhole(layer); }) {
                return image.SparseLayerWhole(layer);
            } else {
                return image.SparseLayerBound(layer);
            }
        };
        for (const u32 layer : layers) {
            if (layer < static_cast<u32>(image.info.resources.layers) && !has_memory(layer) &&
                std::ranges::find(fresh, layer) == fresh.end()) {
                fresh.push_back(layer);
            }
        }
        // A direct GPU write into a layer that has memory, while the array's refresh is
        // incomplete: tiles there may wait for other memory (Image::HoldTileRemaps), and the
        // write reaches them through the slot they are about to leave, which other tiles
        // show. No game known does this (their GPU writes into the arrays are alias copies,
        // which wait: SynchronizeUsedAliases), so it is only counted, to know if one does.
        if (AliasCopiesHeld(image) && !image.dirty_layers.empty()) {
            u64 pending = 0;
            for (const u32 layer : layers) {
                pending += layer < static_cast<u32>(image.info.resources.layers) &&
                           has_memory(layer) &&
                           ((image.dirty_layers[layer / 64] >> (layer % 64)) & 1) != 0;
            }
            Common::MemCensus::Add(Common::MemCensus::Gauge::GpuWritesHeldLayers, pending);
        }
        if (fresh.empty()) {
            return;
        }
        const std::vector<u32> bound = BindSparseLayers(image, fresh);
        gpu_write_sparse_layers += bound.size();
        // A GPU write into a layer without memory is lost (over the cap or out of memory).
        omitted_written_layers += fresh.size() - bound.size();
        if (!bound.empty()) {
            UploadLayers(image, bound);
            runtime.InsertUploadMemoryBarrier();
        }
    }
}

template <class P>
void TextureCache<P>::PrepareSparseLayersWrite(Image& image, s32 base, s32 count) {
    if (False(image.flags & ImageFlagBits::SparseLayers)) {
        return;
    }
    const s32 num_layers = image.info.resources.layers;
    const s32 first = std::clamp(base, 0, num_layers);
    const s32 last = count < 0 ? num_layers : std::clamp(first + count, first, num_layers);
    std::vector<u32> layers(static_cast<size_t>(last - first));
    std::iota(layers.begin(), layers.end(), static_cast<u32>(first));
    PrepareSparseLayersWrite(image, layers);
}

template <class P>
std::vector<u32> TextureCache<P>::BindSparseLayers(Image& image, std::span<const u32> layers) {
    if constexpr (requires { &Image::BindLayers; }) {
        const u64 bound_bytes = ImageMemoryBytes(image);
        std::vector<u32> bound = image.BindLayers(layers);
        // RegisterImage counts what an image has bound by then; later binds are added here.
        if (True(image.flags & ImageFlagBits::Registered)) {
            total_used_memory += ImageMemoryBytes(image) - bound_bytes;
        }
        return bound;
    } else {
        return {};
    }
}

template <class P>
auto TextureCache<P>::UploadStaging(size_t bytes)
    -> decltype(std::declval<Runtime&>().UploadStagingBuffer(size_t{})) {
#ifdef NX2_COH_DIAG
    L5::Timer l5_alloc{L5::Alloc};
#endif
    if constexpr (requires { runtime.ReserveStaging(bytes, true); }) {
        runtime.ReserveStaging(bytes, !draw_setup_in_progress);
    }
    return runtime.UploadStagingBuffer(bytes);
}

template <class P>
bool TextureCache<P>::ReserveStaging(size_t bytes) {
#ifdef NX2_COH_DIAG
    L5::Timer l5_alloc{L5::Alloc};
#endif
    if constexpr (requires { runtime.ReserveStaging(bytes, true); }) {
        if (!runtime.ReserveStaging(bytes, !draw_setup_in_progress)) {
#ifdef NX2_COH_DIAG
            L5::Note(L5::ReserveRefused, L5::site, bytes);
#endif
            ++staging_deferrals;
            return false;
        }
    }
    return true;
}

template <class P>
u64 TextureCache<P>::StagingBudget() const noexcept {
    if constexpr (requires { runtime.StagingBudget(); }) {
        return runtime.StagingBudget();
    } else {
        return u64{512} << 20;
    }
}

template <class P>
size_t TextureCache<P>::UploadLayers(Image& image, std::span<const u32> layers, bool may_defer) {
#ifdef NX2_COH_DIAG
    L5::Texture l5_texture{L5::Layer};
#endif
    size_t done = 0;
    if constexpr (requires { &Runtime::AccelerateImageUploadLayers; }) {
#ifdef NX2_COH_DIAG
        SCOPE_EXIT {
            if (!may_defer && done != layers.size()) {
                L5::Note(L5::ShortLayers, image.gpu_addr, layers.size(), done);
            }
        };
#endif
        if (False(image.flags & ImageFlagBits::AcceleratedUpload)) {
            // Plain formats: each layer unswizzled on its own into its layer of the image, in
            // staging buffers of at most the staging budget (title 1's BC6H layers are 85 MiB
            // each; UploadStaging waits for the GPU over it). Of an array trimmed for the memory
            // profile only the levels the host keeps (host_level_offset on) are read and
            // unswizzled.
            ImageInfo layer_info = image.info;
            layer_info.resources.layers = 1;
            const s32 first_level = static_cast<s32>(image.host_level_offset);
            const size_t level_offset = FullUploadSwizzles(image.info)[first_level].buffer_offset;
            const size_t tail = image.info.layer_stride - level_offset;
            const size_t layer_size = CalculateUnswizzledSizeBytes(layer_info, first_level);
            const size_t batch = (std::max<size_t>)(1, StagingBudget() / layer_size);
            for (size_t first = 0; first < layers.size(); first += batch) {
                const size_t count = (std::min)(batch, layers.size() - first);
                if (may_defer && !ReserveStaging(layer_size * count)) {
                    break;
                }
                done = first + count;
                NoteBigUpload(image, layer_size * count, 2);
                auto staging = UploadStaging(layer_size * count);
                std::vector<BufferImageCopy> copies;
                for (size_t i = 0; i < count; ++i) {
                    const u32 layer = layers[first + i];
                    const GPUVAddr layer_addr = image.gpu_addr + u64{layer} * image.info.layer_stride;
                    // Copied, not read in place: the layer's sparse blocks nobody wrote have no
                    // memory, and ReadBlockUnsafe reads them as zero.
                    swizzle_data_buffer.resize_destructive(tail);
#ifdef NX2_COH_DIAG
                    L5::ReadScope l5_read{L5::ReadLayer, layer_addr + level_offset, tail};
#endif
                    gpu_memory->ReadBlockUnsafe(layer_addr + level_offset,
                                                swizzle_data_buffer.data(), tail);
                    const std::span<const u8> swizzle_data{swizzle_data_buffer.data(), tail};
                    auto layer_copies =
                        UnswizzleImage(*gpu_memory, layer_addr, layer_info, swizzle_data,
                                       staging.mapped_span.subspan(i * layer_size, layer_size),
                                       first_level);
                    for (BufferImageCopy copy : layer_copies) {
                        copy.buffer_offset += i * layer_size;
                        copy.image_subresource.base_layer = static_cast<s32>(layer);
                        copies.push_back(copy);
                    }
                }
                image.UploadMemory(staging, copies);
            }
            ++images_uploaded;
            uploaded_bytes += u64{tail} * done;
            ++layer_uploads;
            return done;
        }
        // Each layer's mip chain from the first level the host keeps on (as UploadImageContents).
        // In staging buffers of at most the staging budget, as above.
        auto uploads = FullUploadSwizzles(image.info);
        const size_t level_offset = uploads[image.host_level_offset].buffer_offset;
        const size_t tail = image.info.layer_stride - level_offset;
        uploads.erase(uploads.begin(), uploads.begin() + image.host_level_offset);
        for (auto& upload : uploads) {
            upload.buffer_offset -= level_offset;
        }
        const size_t batch = (std::max<size_t>)(1, StagingBudget() / tail);
        for (size_t first = 0; first < layers.size(); first += batch) {
            const size_t count = (std::min)(batch, layers.size() - first);
            if (may_defer && !ReserveStaging(tail * count)) {
                break;
            }
            done = first + count;
            NoteBigUpload(image, tail * count, 3);
            auto staging = UploadStaging(tail * count);
            for (size_t i = 0; i < count; ++i) {
#ifdef NX2_COH_DIAG
                L5::ReadScope l5_read{L5::ReadAccelerated,
                    image.gpu_addr + u64{layers[first + i]} * image.info.layer_stride + level_offset,
                    tail};
#endif
                gpu_memory->ReadBlock(image.gpu_addr +
                                          u64{layers[first + i]} * image.info.layer_stride +
                                          level_offset,
                                      staging.mapped_span.data() + i * tail, tail,
                                      VideoCommon::CacheType::NoTextureCache);
            }
            Nx2Perf::Add(Nx2Perf::Counter::CcTexGpuDecodeBytes, tail * count); // copycensus
            runtime.AccelerateImageUploadLayers(image, staging, uploads,
                                                layers.subspan(first, count));
        }
        ++images_uploaded;
        uploaded_bytes += tail * done;
        ++layer_uploads;
    }
    return done;
}

template <class P>
bool TextureCache<P>::MaxwellOrderAt(GPUVAddr gpu_addr, size_t size) {
    bool any = false, all = true, covered = false;
    ForEachImageInRegionGPU(channel_state->gpu_memory.GetID(), gpu_addr, size,
                            [&](ImageId, Image& image) {
        any = true;
        all &= image.info.maxwell_order;
        covered |= image.gpu_addr <= gpu_addr &&
                   gpu_addr + size <= image.gpu_addr + image.guest_size_bytes;
    });
    return any && all && covered;
}

template <class P>
void TextureCache<P>::OrderChanged([[maybe_unused]] Image& image) noexcept {
#ifdef NX2_COH_DIAG
    if (CohCensus::on) [[unlikely]] {
        CohCensus::ImageOrder(reinterpret_cast<u64>(image.Handle()),
                              gpu_memory->UsesNativeTiling() && !image.info.maxwell_order);
    }
#endif
}

template <class P>
void TextureCache<P>::DecideOrder(Image& image, std::span<const u8> guest) {
    // Paths that read in pieces or elsewhere are not admitted (design-5 section 10).
    constexpr ImageFlagBits excluded =
        ImageFlagBits::AcceleratedUpload | ImageFlagBits::AsynchronousDecode |
        ImageFlagBits::Sparse | ImageFlagBits::SparseLayers | ImageFlagBits::UnwrittenSparse |
        ImageFlagBits::Unbacked | ImageFlagBits::TrimmedLevels | ImageFlagBits::NonContiguous;
    const auto refused = True(image.flags & excluded) || image.host_level_offset != 0
                             ? Coh::Ingress::Reason::Shape
                             : Coh::Ingress::Refusal(image.info);
    const bool was_maxwell = image.info.maxwell_order;
    if (refused != Coh::Ingress::Reason::None) {
#ifdef NX2_COH_DIAG
        Coh::Ingress::NoteRefused(refused);
#endif
        image.info.maxwell_order = false;
    } else {
        Coh::Ingress::Reason reason{};
        image.info.maxwell_order = Coh::Ingress::Decide(*gpu_memory, image.gpu_addr,
                                                        image.guest_size_bytes, image.info, guest,
                                                        reason, image.order_decisions++);
    }
    if (was_maxwell != image.info.maxwell_order) {
        OrderChanged(image);
    }
}

template <class P>
template <typename StagingBuffer>
void TextureCache<P>::UploadImageContents(Image& image, StagingBuffer& staging) {
#ifdef NX2_COH_DIAG
    L5::ReadScope l5_read{L5::ReadTexture, image.gpu_addr, image.guest_size_bytes};
#endif
    const std::span<u8> mapped_span = staging.mapped_span;
    const GPUVAddr gpu_addr = image.gpu_addr;

    if (True(image.flags & ImageFlagBits::AcceleratedUpload) && image.host_level_offset != 0) {
        // Only levels >= host_level_offset exist on the host: read each layer's tail of the mip
        // chain into a compact buffer (layer stride = that tail's size) and decode those levels.
        auto uploads = FullUploadSwizzles(image.info);
        const size_t level_offset = uploads[image.host_level_offset].buffer_offset;
        const size_t tail = image.info.layer_stride - level_offset;
        for (s32 layer = 0; layer < image.info.resources.layers; ++layer) {
            gpu_memory->ReadBlock(gpu_addr + u64{static_cast<u32>(layer)} * image.info.layer_stride +
                                      level_offset,
                                  mapped_span.data() + layer * tail, tail,
                                  VideoCommon::CacheType::NoTextureCache);
        }
        uploads.erase(uploads.begin(), uploads.begin() + image.host_level_offset);
        for (auto& upload : uploads) {
            upload.buffer_offset -= level_offset;
        }
        Nx2Perf::Add(Nx2Perf::Counter::CcTexGpuDecodeBytes,
                     tail * static_cast<u64>(image.info.resources.layers)); // copycensus
        runtime.AccelerateImageUpload(image, staging, uploads, 0, 0);
        return;
    }
    if (True(image.flags & ImageFlagBits::AcceleratedUpload)) {
        gpu_memory->ReadBlock(gpu_addr, mapped_span.data(), mapped_span.size_bytes(),
                              VideoCommon::CacheType::NoTextureCache);
        Nx2Perf::Add(Nx2Perf::Counter::CcTexGpuDecodeBytes, mapped_span.size_bytes()); // copycensus
        const auto uploads = FullUploadSwizzles(image.info);
        runtime.AccelerateImageUpload(image, staging, uploads, 0, 0);
        return;
    }

    if (image.hinted && Coh::Ingress::active) [[unlikely]] {
        // mxw-ord: read (a copy: a guest span is live memory, not a read), then Decide fences
        // and walks the evidence, then the copy is unswizzled.
        swizzle_data_buffer.resize_destructive(image.guest_size_bytes);
        gpu_memory->ReadBlockUnsafe(gpu_addr, swizzle_data_buffer.data(), image.guest_size_bytes);
        const std::span<const u8> bytes{swizzle_data_buffer.data(), image.guest_size_bytes};
        DecideOrder(image, bytes);
        if (True(image.flags & ImageFlagBits::Converted)) {
            unswizzle_data_buffer.resize_destructive(image.unswizzled_size_bytes);
            auto copies = UnswizzleImage(*gpu_memory, gpu_addr, image.info, bytes, unswizzle_data_buffer);
            ConvertImage(unswizzle_data_buffer, image.info, mapped_span, copies);
            image.UploadMemory(staging, copies);
        } else {
            const auto copies = UnswizzleImage(*gpu_memory, gpu_addr, image.info, bytes, mapped_span);
            image.UploadMemory(staging, copies);
        }
        return;
    }
    Tegra::Memory::GpuGuestMemory<u8, Tegra::Memory::GuestMemoryFlags::UnsafeRead> swizzle_data(
        *gpu_memory, gpu_addr, image.guest_size_bytes, &swizzle_data_buffer);
    if (True(image.flags & ImageFlagBits::Converted)) {
        unswizzle_data_buffer.resize_destructive(image.unswizzled_size_bytes);
        auto copies = UnswizzleImage(*gpu_memory, gpu_addr, image.info, swizzle_data, unswizzle_data_buffer);
        ConvertImage(unswizzle_data_buffer, image.info, mapped_span, copies);
        image.UploadMemory(staging, copies);
    } else {
        const auto copies = UnswizzleImage(*gpu_memory, gpu_addr, image.info, swizzle_data, mapped_span);
        image.UploadMemory(staging, copies);
    }
}

template <class P>
ImageViewId TextureCache<P>::CreateImageView(const TICEntry& raw_config) {
    const bool native = gpu_memory->UsesNativeTiling();
    if (native && raw_config.BaseLayer() && NativeDrawDiagnostics()) {
        static u32 texture_view_traces{};
        if (texture_view_traces++ < 8) {
            LOG_WARNING(HW_GPU, "Native texture view header: address={:#x}, dimensions={}x{}x{}, type={}, legacy_layer={}, raw={:016x}/{:016x}/{:016x}/{:016x}",
                        raw_config.Address(), raw_config.Width(), raw_config.Height(), raw_config.Depth(),
                        static_cast<u32>(raw_config.texture_type.Value()), raw_config.BaseLayer(),
                        raw_config.raw[0], raw_config.raw[1], raw_config.raw[2], raw_config.raw[3]);
        }
    }
    const TICEntry config = TextureViewHeader(raw_config, native);
    const ImageInfo info(config);
    if (info.type == ImageType::Buffer) {
        const ImageViewInfo view_info(config, 0);
        return slot_image_views.insert(runtime, info, view_info, config.Address());
    }
    const u64 layer_offset = u64{config.BaseLayer()} * info.layer_stride;
    const GPUVAddr image_gpu_addr = config.Address() - layer_offset;
    static const bool census_use = GpuCensus::On();
    if (census_use) [[unlikely]] {
        census_request_use = static_cast<u8>(GpuCensus::ImageUse::Texture);
    }
    // Unhinted descriptors pay one bit test here (Coh::Ingress order decision).
    const bool hinted = raw_config.load_store_hint && Coh::Ingress::active &&
                        raw_config.IsBlockLinear();
    if (hinted) [[unlikely]] {
        creating_hinted = true;
    }
    const ImageId image_id =
        FindOrInsertImage(info, image_gpu_addr, RelaxedOptions{}, ImageRequest::Texture);
    census_request_use = 0;
    if (hinted) [[unlikely]] {
        creating_hinted = false;
        if (image_id) {
            slot_images[image_id].hinted = true; // decided at its next whole upload
        }
    }
    if (!image_id) {
        return NULL_IMAGE_VIEW_ID;
    }
    ImageBase& image = slot_images[image_id];
    const std::optional<SubresourceBase> found_base = image.TryFindBase(config.Address());
    if (!found_base) {
        LOG_WARNING(HW_GPU, "No subresource of image {:#x} at {:#x}, dropping the view",
                    image.gpu_addr, config.Address());
        return NULL_IMAGE_VIEW_ID;
    }
    const SubresourceBase base = *found_base;
    ASSERT(base.level == 0);
    const ImageViewInfo view_info(config, base.layer);
    const ImageViewId image_view_id = FindOrEmplaceImageView(image_id, view_info);
    ImageViewBase& image_view = slot_image_views[image_view_id];
    image_view.flags |= ImageViewFlagBits::Strong;
    image.flags |= ImageFlagBits::Strong;
    return image_view_id;
}

template <class P>
ImageId TextureCache<P>::FindOrInsertImage(const ImageInfo& info, GPUVAddr gpu_addr,
                                           RelaxedOptions options, ImageRequest request) {
    if (const ImageId image_id = FindImage(info, gpu_addr, options); image_id) {
        return image_id;
    }
    return InsertImage(info, gpu_addr, options, request);
}

template <class P>
ImageId TextureCache<P>::FindImage(const ImageInfo& info, GPUVAddr gpu_addr,
                                   RelaxedOptions options) {
    const std::optional<DAddr> cpu_addr = ImageCpuAddress(gpu_addr, CalculateGuestSizeInBytes(info));
    if (!cpu_addr) {
        return ImageId{};
    }
    const bool broken_views =
        runtime.HasBrokenTextureViewFormats() || True(options & RelaxedOptions::ForceBrokenViews);
    const bool native_bgr = runtime.HasNativeBgr();
    const bool flexible_formats = True(options & RelaxedOptions::Format);
    ImageId image_id{};
    boost::container::small_vector<ImageId, 8> image_ids;
    const auto lambda = [&](ImageId existing_image_id, ImageBase& existing_image) {
        if (True(existing_image.flags & ImageFlagBits::Remapped)) {
            return false;
        }
        if (info.type == ImageType::Linear || existing_image.info.type == ImageType::Linear)
            [[unlikely]] {
            const bool strict_size = False(options & RelaxedOptions::Size) &&
                                     True(existing_image.flags & ImageFlagBits::Strong);
            const ImageInfo& existing = existing_image.info;
            if (existing_image.gpu_addr == gpu_addr && existing.type == info.type &&
                existing.pitch == info.pitch &&
                IsPitchLinearSameSize(existing, info, strict_size) &&
                IsViewCompatible(existing.format, info.format, broken_views, native_bgr)) {
                image_id = existing_image_id;
                image_ids.push_back(existing_image_id);
                return !flexible_formats && existing.format == info.format;
            }
        } else if (IsSubresource(info, existing_image, gpu_addr, options, broken_views,
                                 native_bgr)) {
            image_id = existing_image_id;
            image_ids.push_back(existing_image_id);
            return !flexible_formats && existing_image.info.format == info.format;
        }
        return false;
    };
    ForEachImageInRegion(*cpu_addr, CalculateGuestSizeInBytes(info), lambda);
    if (image_ids.size() <= 1) [[likely]] {
        return image_id;
    }
    auto image_ids_compare = [this](ImageId a, ImageId b) {
        auto& image_a = slot_images[a];
        auto& image_b = slot_images[b];
        return image_a.modification_tick < image_b.modification_tick;
    };
    return *std::ranges::max_element(image_ids, image_ids_compare);
}

template <class P>
bool TextureCache<P>::ImageCanRescale(ImageBase& image) {
    if (!image.info.rescaleable) {
        return false;
    }
    if constexpr (requires { runtime.GetMaxScaledExtent(); }) {
        // Past the device's limits the scaled image is invalid: Ocarina of Time's 12288x12288
        // sun shadow map is 18432 wide at 1.5x and 24576 at 2x, over the 16384 of KosmicKrisp.
        if (Settings::values.resolution_info.active &&
            !ScaledImageFits(image.info, Settings::values.resolution_info,
                             runtime.GetMaxScaledExtent())) {
            static std::atomic<u32> logged{};
            if (logged.fetch_add(1, std::memory_order_relaxed) < 8) {
                LOG_INFO(HW_GPU, "Image {}x{} stays unscaled: past the device limit {} when scaled",
                         image.info.size.width, image.info.size.height,
                         runtime.GetMaxScaledExtent());
            }
            return false;
        }
    }
    if (Settings::values.resolution_info.downscale && !image.info.downscaleable) {
        return false;
    }
    if (True(image.flags & (ImageFlagBits::Rescaled | ImageFlagBits::CheckingRescalable))) {
        return true;
    }
    if (True(image.flags & ImageFlagBits::IsRescalable)) {
        return true;
    }
    image.flags |= ImageFlagBits::CheckingRescalable;
    for (const auto& alias : image.aliased_images) {
        Image& other_image = slot_images[alias.id];
        if (!ImageCanRescale(other_image)) {
            image.flags &= ~ImageFlagBits::CheckingRescalable;
            return false;
        }
    }
    image.flags &= ~ImageFlagBits::CheckingRescalable;
    image.flags |= ImageFlagBits::IsRescalable;
    return true;
}

template <class P>
void TextureCache<P>::InvalidateScale(Image& image) {
    if (image.scale_tick <= frame_tick) {
        image.scale_tick = frame_tick + 1;
    }
    const std::span<const ImageViewId> image_view_ids = image.image_view_ids;
    auto& dirty = maxwell3d->dirty.flags;
    dirty[Dirty::RenderTargets] = true;
    dirty[Dirty::ZetaBuffer] = true;
    for (size_t rt = 0; rt < NUM_RT; ++rt) {
        dirty[Dirty::ColorBuffer0 + rt] = true;
    }
    for (const ImageViewId image_view_id : image_view_ids) {
        std::ranges::replace(render_targets.color_buffer_ids, image_view_id, ImageViewId{});
        if (render_targets.depth_buffer_id == image_view_id) {
            render_targets.depth_buffer_id = ImageViewId{};
        }
    }
    RemoveImageViewReferences(image_view_ids);
    RemoveFramebuffers(image_view_ids);
    for (const ImageViewId image_view_id : image_view_ids) {
        sentenced_image_view.Push(std::move(slot_image_views[image_view_id]));
        slot_image_views.erase(image_view_id);
    }
    image.image_view_ids.clear();
    image.image_view_infos.clear();
    for (size_t c : active_channel_ids) {
        auto& channel_info = channel_storage[c];

        if constexpr (ENABLE_VALIDATION) {
            for (auto& e : channel_info.image_view_ids) {
                e.second = CORRUPT_ID;
            }
            // The ID arrays: no whole-array CORRUPT_ID fill here (2 MiB per table on every
            // image deletion, and ENABLE_VALIDATION is on for Vulkan builds); the Invalidate()
            // below clears the read bits, which is what keeps array entries from being used.
        }
        channel_info.graphics_image_table.Invalidate();
        channel_info.compute_image_table.Invalidate();
    }
    has_deleted_images = true;
}

template <class P>
u64 TextureCache<P>::GetScaledImageSizeBytes(const ImageBase& image) {
    const u64 scale_up = static_cast<u64>(Settings::values.resolution_info.up_scale *
                                          Settings::values.resolution_info.up_scale);
    const u64 down_shift = static_cast<u64>(Settings::values.resolution_info.down_shift +
                                            Settings::values.resolution_info.down_shift);
    const u64 image_size_bytes =
        static_cast<u64>((std::max)(image.guest_size_bytes, image.unswizzled_size_bytes));
    const u64 tentative_size = (image_size_bytes * scale_up) >> down_shift;
    const u64 fitted_size = Common::AlignUp(tentative_size, 1024);
    return fitted_size;
}

template <class P>
u64 TextureCache<P>::ImageMemoryBytes(const Image& image) const {
    if (True(image.flags & ImageFlagBits::Unbacked)) {
        // No device memory but what BindLayers gave a SparseLayers image: at its full size (GBs
        // for title 1's sparse terrain images), deleting it would look to the collector like
        // freeing that much.
        if constexpr (requires { image.SparseBoundBytes(); }) {
            return image.SparseBoundBytes();
        }
        return 0;
    }
    u64 tentative_size = (std::max)(image.guest_size_bytes, image.unswizzled_size_bytes);
    // An image trimmed for the memory profile holds a quarter per level left out. (Arithmetic,
    // no branch: the callers are profiled. GPU-decoded ASTC keeps its estimate.)
    constexpr u32 accelerated_bit =
        std::countr_zero(static_cast<u32>(ImageFlagBits::AcceleratedUpload));
    tentative_size >>= 2 * image.host_level_offset *
                       (~(static_cast<u32>(image.flags) >> accelerated_bit) & 1u);
    if ((IsPixelFormatASTC(image.info.format) &&
         True(image.flags & ImageFlagBits::AcceleratedUpload)) ||
        True(image.flags & ImageFlagBits::Converted)) {
        tentative_size = TranscodedAstcSize(tentative_size, image.info.format);
    }
    return Common::AlignUp(tentative_size, 1024);
}

template <class P>
void TextureCache<P>::QueueAsyncDecode(Image& image, ImageId image_id) {
    UNIMPLEMENTED_IF(False(image.flags & ImageFlagBits::Converted));
    LOG_DEBUG(HW_GPU, "Queuing async texture decode {:#x}", image.gpu_addr);

    image.flags |= ImageFlagBits::IsDecoding;
    ++async_decodes_queued;
    auto decode = std::make_unique<AsyncDecodeContext>();
    auto* decode_ptr = decode.get();
    decode->image_id = image_id;
    async_decodes.push_back(std::move(decode));

    std::vector<u8> local_unswizzle_data_buffer(image.unswizzled_size_bytes, 0);
    Tegra::Memory::GpuGuestMemory<u8, Tegra::Memory::GuestMemoryFlags::UnsafeRead> swizzle_data(*gpu_memory, image.gpu_addr, image.guest_size_bytes, &swizzle_data_buffer);
    auto copies = UnswizzleImage(*gpu_memory, image.gpu_addr, image.info, swizzle_data, local_unswizzle_data_buffer);
    const size_t out_size = MapSizeBytes(image);
    if (False(image.flags & ImageFlagBits::ZeroFilled)) {
        // Until the decode lands (a second or more while title 1 streams ~40 textures a second)
        // a new image showed whatever its memory last held, often other textures. Zero blocks
        // read as opaque black (BC1) or transparent (BC3) instead.
        image.flags |= ImageFlagBits::ZeroFilled;
        auto zero_copies = copies;
        ConvertedLayout(image.info, zero_copies);
        NoteBigUpload(image, out_size, 4);
        auto staging = UploadStaging(out_size);
        std::memset(staging.mapped_span.data(), 0, out_size);
        image.UploadMemory(staging, zero_copies);
        runtime.InsertUploadMemoryBarrier();
    }

    auto func = [out_size, copies, info = image.info,
                 input = std::move(local_unswizzle_data_buffer),
                 async_decode = decode_ptr]() mutable {
        async_decode->decoded_data.resize_destructive(out_size);
        std::span copies_span{copies.data(), copies.size()};
        ConvertImage(input, info, async_decode->decoded_data, copies_span);

        // TODO: Do we need this lock?
        std::unique_lock lock{async_decode->mutex};
        async_decode->copies = std::move(copies);
        async_decode->complete = true;
    };
    texture_decode_worker.QueueWork(std::move(func));
}

template <class P>
void TextureCache<P>::QueueAsyncUnswizzle(Image& image, ImageId image_id) {
    if (True(image.flags & ImageFlagBits::IsDecoding)) {
        return;
    }

    image.flags |= ImageFlagBits::IsDecoding;
    Nx2Perf::Add(Nx2Perf::Counter::CcTexGpuUnswizzleBytes, image.guest_size_bytes); // copycensus

    unswizzle_queue.push_back({
        .image_id = image_id,
        .info = image.info
    });
}

template <class P>
void TextureCache<P>::TickAsyncDecode() {
    bool has_uploads{};
    auto i = async_decodes.begin();
    while (i != async_decodes.end()) {
        auto* async_decode = i->get();
        {
            // Release the lock before the context is erased below: unlocking it afterwards wrote
            // into freed memory (heap corruption, crashes minutes into title 1).
            std::unique_lock lock{async_decode->mutex};
            if (!async_decode->complete) {
                ++i;
                continue;
            }
        }
        if (async_decode->cancelled) {
            i = async_decodes.erase(i);
            continue;
        }
        Image& image = slot_images[async_decode->image_id];
        if (async_decode->decoded_data.size() > MapSizeBytes(image)) {
            LOG_ERROR(HW_GPU, "Async decode of {} bytes for a {}-byte image at {:#x}, dropped",
                      async_decode->decoded_data.size(), MapSizeBytes(image), image.gpu_addr);
            i = async_decodes.erase(i);
            continue;
        }
        NoteBigUpload(image, 0, 5);
        auto staging = UploadStaging(MapSizeBytes(image));
        std::memcpy(staging.mapped_span.data(), async_decode->decoded_data.data(),
                    async_decode->decoded_data.size());
        image.UploadMemory(staging, async_decode->copies);
        image.flags &= ~ImageFlagBits::IsDecoding;
        has_uploads = true;
        i = async_decodes.erase(i);
    }
    if (has_uploads) {
        runtime.InsertUploadMemoryBarrier();
    }
}

template <class P>
void TextureCache<P>::TickAsyncUnswizzle() {
    if (unswizzle_queue.empty()) {
        return;
    }

    if(current_unswizzle_frame > 0) {
        current_unswizzle_frame--;
        return;
    }

    PendingUnswizzle& task = unswizzle_queue.front();
    Image& image = slot_images[task.image_id];

    if (!task.initialized) {
        task.total_size = MapSizeBytes(image);
        NoteBigUpload(image, task.total_size, 6);
        task.staging_buffer = runtime.UploadStagingBuffer(task.total_size, true);

        const auto& info = image.info;
        const u32 bytes_per_block = BytesPerBlock(info.format);
        const u32 width_blocks = Common::DivCeil(info.size.width, 4u);
        const u32 height_blocks = Common::DivCeil(info.size.height, 4u);

        const u32 stride = width_blocks * bytes_per_block;
        const u32 aligned_height = height_blocks;
        task.bytes_per_slice = static_cast<size_t>(stride) * aligned_height;
        task.last_submitted_offset = 0;
        task.initialized = true;
    }

    // Read data
    if (task.current_offset < task.total_size) {
        const size_t remaining = task.total_size - task.current_offset;

        size_t copy_amount = (std::min)(swizzle_chunk_size, remaining);

        if (remaining > swizzle_chunk_size) {
            copy_amount = (copy_amount / task.bytes_per_slice) * task.bytes_per_slice;
            if (copy_amount == 0) copy_amount = task.bytes_per_slice;
        }

        gpu_memory->ReadBlock(image.gpu_addr + task.current_offset,
                              task.staging_buffer.mapped_span.data() + task.current_offset,
                              copy_amount);
        task.current_offset += copy_amount;
    }

    const bool is_final_batch = task.current_offset >= task.total_size;
    const size_t bytes_ready = task.current_offset - task.last_submitted_offset;
    const u32 complete_slices = static_cast<u32>(bytes_ready / task.bytes_per_slice);

    if (complete_slices >= swizzle_slices_per_batch || (is_final_batch && complete_slices > 0)) {
        const u32 z_start = static_cast<u32>(task.last_submitted_offset / task.bytes_per_slice);
        const u32 slices_to_process = (std::min)(complete_slices, swizzle_slices_per_batch);
        const u32 z_count = (std::min)(slices_to_process, image.info.size.depth - z_start);

        if (z_count > 0) {
            const auto uploads = FullUploadSwizzles(task.info);
            runtime.AccelerateImageUpload(image, task.staging_buffer, uploads, z_start, z_count);
            task.last_submitted_offset += (static_cast<size_t>(z_count) * task.bytes_per_slice);
        }
    }

    // Check if complete
    const u32 slices_submitted = static_cast<u32>(task.last_submitted_offset / task.bytes_per_slice);
    const bool all_slices_submitted = slices_submitted >= image.info.size.depth;

    if (is_final_batch && all_slices_submitted) {
        runtime.FreeDeferredStagingBuffer(task.staging_buffer);
        image.flags &= ~ImageFlagBits::IsDecoding;
        unswizzle_queue.pop_front();

        // Wait 4 frames to process the next entry
        current_unswizzle_frame = 4u;
    }
}

template <class P>
bool TextureCache<P>::ScaleUp(Image& image) {
    const bool has_copy = image.HasScaled();
    const bool rescaled = image.ScaleUp();
    if (!has_copy && image.HasScaled()) {
        total_used_memory += GetScaledImageSizeBytes(image);
    }
    if (!rescaled) {
        return false;
    }
    InvalidateScale(image);
    return true;
}

template <class P>
bool TextureCache<P>::ScaleDown(Image& image) {
    const bool rescaled = image.ScaleDown();
    if (!rescaled) {
        return false;
    }
    InvalidateScale(image);
    return true;
}

template <class P>
std::optional<DAddr> TextureCache<P>::ImageCpuAddress(GPUVAddr gpu_addr, size_t size) const {
    if (const std::optional<DAddr> cpu_addr = gpu_memory->GpuToCpuAddress(gpu_addr)) {
        return cpu_addr;
    }
    if (const std::optional<DAddr> cpu_addr = gpu_memory->GpuToCpuAddress(gpu_addr, size)) {
        return cpu_addr;
    }
    // No CPU backing (title 1 renders a bloom chain at GPU 0xf0000-0x15b600): a stand-in address
    // fixed by the GPU address, at or above ~(1 << 40) so TrackImage skips it. A fresh address per
    // lookup made every use create another image (thousands a minute, never found again).
    constexpr GPUVAddr StandInRange = 1ULL << 40;
    if (gpu_addr >= StandInRange || size > StandInRange - gpu_addr - 1) {
        return std::nullopt;
    }
    return ~(1ULL << 40ULL) + gpu_addr;
}

template <class P>
ImageId TextureCache<P>::InsertImage(const ImageInfo& info, GPUVAddr gpu_addr,
                                     RelaxedOptions options, ImageRequest request) {
    std::optional<DAddr> cpu_addr = ImageCpuAddress(gpu_addr, CalculateGuestSizeInBytes(info));
    if (!cpu_addr) {
        const DAddr fake_addr = ~(1ULL << 40ULL) + virtual_invalid_space;
        virtual_invalid_space += Common::AlignUp(CalculateGuestSizeInBytes(info), 32);
        cpu_addr = std::optional<DAddr>(fake_addr);
    }
    ASSERT_MSG(cpu_addr, "Tried to insert an image to an invalid gpu_addr={:#x}", gpu_addr);
    ImageInfo storage_info = info;
    storage_info.native_tiling = gpu_memory->UsesNativeTiling();
    if (storage_info.native_tiling && info.type == ImageType::e3D) {
        // Switch 2 3D images (lighting/fog volumes) are rare: log each one's shape.
        LOG_DEBUG(HW_GPU, "3D image at {:#x}: {}x{}x{} levels {} format {} block {}x{}x{}",
                 gpu_addr, info.size.width, info.size.height, info.size.depth, info.resources.levels,
                 static_cast<u32>(info.format), info.block.width, info.block.height, info.block.depth);
    }
    const ImageId image_id = JoinImages(storage_info, gpu_addr, *cpu_addr, request);
    const Image& image = slot_images[image_id];
    // Using "image.gpu_addr" instead of "gpu_addr" is important because it might be different
    const auto [it, is_new] = image_allocs_table.try_emplace(image.gpu_addr);
    if (is_new) {
        it->second = slot_image_allocs.insert();
    }
    slot_image_allocs[it->second].images.push_back(image_id);
    return image_id;
}

template <class P>
bool TextureCache<P>::WroteAfter(const ImageBase& newer, const ImageBase& older) noexcept {
    // GpuModified alone means "bound for writing": the draw may not have been recorded, or it
    // runs under a predicate. (A FirstUse image holds nothing yet.)
    return True(newer.flags & older.flags & ImageFlagBits::GpuModified) &&
           False((newer.flags | older.flags) & ImageFlagBits::Sparse) &&
           False(newer.flags & ImageFlagBits::FirstUse) &&
           newer.written_tick > older.modification_tick;
}

template <class P>
u64 TextureCache<P>::UncoveredBytes(DAddr begin, u64 size, std::span<std::pair<DAddr, DAddr>> ranges) {
    std::ranges::sort(ranges);
    const DAddr end = begin + size;
    u64 uncovered = 0;
    DAddr covered = begin;
    for (const auto& [range_begin, range_end] : ranges) {
        if (range_begin >= end) {
            break;
        }
        if (range_begin > covered) {
            uncovered += range_begin - covered;
        }
        covered = (std::max)(covered, range_end);
    }
    if (covered < end) {
        uncovered += end - covered;
    }
    return uncovered;
}

template <class P>
u64 TextureCache<P>::BytesNotSuperseded(const ImageBase& image) const {
    if (True(image.flags & ImageFlagBits::Overwritten)) {
        return 0;
    }
    boost::container::small_vector<std::pair<DAddr, DAddr>, 16> ranges;
    for (const ImageId overlap_id : image.overlapping_images) {
        const ImageBase& overlap = slot_images[overlap_id];
        if (WroteAfter(overlap, image)) {
            ranges.emplace_back(overlap.cpu_addr, overlap.cpu_addr_end);
        }
    }
    return ranges.empty() ? image.guest_size_bytes
                          : UncoveredBytes(image.cpu_addr, image.guest_size_bytes, ranges);
}

template <class P>
void TextureCache<P>::KeepSupersession(const ImageBase& writer) {
    for (const ImageId overlap_id : writer.overlapping_images) {
        ImageBase& other = slot_images[overlap_id];
        if (False(other.flags & ImageFlagBits::Overwritten) && WroteAfter(writer, other) &&
            ContentsSuperseded(other)) {
            other.flags |= ImageFlagBits::Overwritten;
        }
    }
}

template <class P>
void TextureCache<P>::NoteGpuDropped(const ImageBase& image) {
    if (TcStaleSkipFrames() == 0 || image.cpu_addr >= ~(1ULL << 40) ||
        True(image.flags & ImageFlagBits::Sparse) || image.info.type != ImageType::e2D ||
        image.info.resources.levels != 1 || image.info.resources.layers != 1) {
        return;
    }
    gpu_dropped_ranges.push_back({image.cpu_addr, image.cpu_addr_end, frame_tick});
    gpu_dropped_begin = (std::min)(gpu_dropped_begin, image.cpu_addr);
    gpu_dropped_end = (std::max)(gpu_dropped_end, image.cpu_addr_end);
}

template <class P>
void TextureCache<P>::ForgetGpuDropped(DAddr cpu_addr, size_t size) {
    // The bounds stay a superset until TickFrame's pruning (or the last range goes).
    if (cpu_addr >= gpu_dropped_end || cpu_addr + size <= gpu_dropped_begin) {
        return;
    }
    std::erase_if(gpu_dropped_ranges, [&](const GpuDroppedRange& range) {
        return range.begin < cpu_addr + size && cpu_addr < range.end;
    });
    if (gpu_dropped_ranges.empty()) {
        gpu_dropped_begin = ~DAddr{};
        gpu_dropped_end = 0;
    }
}

template <class P>
u64 TextureCache<P>::BytesNotGpuWritten(DAddr cpu_addr, u64 size, std::span<const ImageId> overlaps,
                                        bool dropped) const {
    const DAddr end = cpu_addr + size;
    boost::container::small_vector<std::pair<DAddr, DAddr>, 32> ranges;
    for (const ImageId overlap_id : overlaps) {
        const ImageBase& overlap = slot_images[overlap_id];
        // (One level and layer: the guest range of a layered or mipmapped image has gaps the
        // GPU never writes, where the guest may keep something of its own.)
        if (GuestIsStale(overlap) && False(overlap.flags & ImageFlagBits::Sparse) &&
            overlap.info.type == ImageType::e2D && overlap.info.resources.levels == 1 &&
            overlap.info.resources.layers == 1) {
            ranges.emplace_back(overlap.cpu_addr, overlap.cpu_addr_end);
        }
    }
    if (dropped) {
        for (const GpuDroppedRange& range : gpu_dropped_ranges) {
            if (range.begin < end && cpu_addr < range.end) {
                ranges.emplace_back(range.begin, range.end);
            }
        }
    }
    return UncoveredBytes(cpu_addr, size, ranges);
}

template <class P>
Tegra::MemoryManager* TextureCache<P>::WriteBackMemory(
    const ImageBase& image, std::shared_ptr<Tegra::MemoryManager>& hold) {
    if (image.address_space == current_address_space && gpu_memory != nullptr) {
        return gpu_memory;
    }
    // The garbage collector and CPU-side downloads reach images of every address space, so the
    // bound channel's memory may map image.gpu_addr to other memory.
    boost::container::small_vector<std::pair<size_t, std::shared_ptr<Tegra::MemoryManager>>, 4>
        live;
    {
        std::scoped_lock lock{config_mutex};
        for (const auto& [id, ref] : address_spaces) {
            if (std::shared_ptr<Tegra::MemoryManager> memory = ref.owner.lock()) {
                live.emplace_back(id, std::move(memory));
            }
        }
    }
    const bool one_range = False(image.flags & (ImageFlagBits::Sparse | ImageFlagBits::NonContiguous |
                                                ImageFlagBits::Remapped));
    bool fallback = false;
    hold = ChooseWriteBackMemory<Tegra::MemoryManager>(live, image.address_space, one_range,
                                                       image.gpu_addr, image.cpu_addr,
                                                       image.guest_size_bytes, fallback);
    using Tegra::UpCensus::C;
    Tegra::UpCensus::Add(!hold ? C::WritebackDropped
                         : fallback ? C::WritebackFallback
                                    : C::WritebackOtherSpace);
    return hold.get();
}

template <class P>
bool TextureCache<P>::WriteBackImage(ImageBase& image,
                                     std::span<const BufferImageCopy> copies,
                                     std::span<const u8> data, const CohDir::Ticket& ticket) {
    std::shared_ptr<Tegra::MemoryManager> hold;
    Tegra::MemoryManager* const memory = WriteBackMemory(image, hold);
    if (memory == nullptr) {
        return false;
    }
    if (CohDir::settle) {
        const bool current = SwizzleImage(*memory, image.gpu_addr, image.info, copies, data,
                                          swizzle_data_buffer, ticket);
        if (current) {
            image.flags = (image.flags & ~(ImageFlagBits::StaleGuest | ImageFlagBits::GpuModified)) |
                          ImageFlagBits::GuestLoaded;
        }
        return current;
    }
    // EDEN_NX2_COH_CENSUS: the image's bytes go to guest memory (noted first: a call before
    // the write keeps this function's shape)
    CohCensus::NoteImageLanding(image.cpu_addr, image.guest_size_bytes);
    Coh::R1NoteWriteBack(image.cpu_addr, image.guest_size_bytes);
    // Judge the actual runs before the legacy shadow feed consumes the snapshot's owed id.
    SwizzleImage(*memory, image.gpu_addr, image.info, copies, data, swizzle_data_buffer, ticket);
    // EDEN_NX2_COH_DIR: the same landing, with the image it comes from
    CohDir::FeedLanding(CohDir::Kind::Image,
                        reinterpret_cast<u64>(static_cast<const Image&>(image).Handle()),
                        image.cpu_addr, image.cpu_addr + image.guest_size_bytes);
    return true;
}

template <class P>
void TextureCache<P>::CohImageWrite(ImageBase& image, bool certain, u8 kind) noexcept {
    // Its stamp (every mode): the accepted operation's number, or the one a write of its own
    // took just before, with the class bit the rasterizer set for this commit (coh_stamp_may:
    // 1, a "may", unless the write is proven to cover its target whole). `certain` says the
    // write executes, not what it covers. (One load and one or: this function keeps its shape.)
    image.coh_stamp = (Coh::g_op.stamp << 1) | coh_stamp_may;
    // EDEN_NX2_COH_R1: an accepted image write: a constant recorded over its bytes goes
    Coh::R1ImageModified(image.cpu_addr, image.guest_size_bytes);
    // EDEN_NX2_COH_DIR, the production feed: the write in every fabric mode
    if (!CohDir::PublishImage(image.coh_slot, image.coh_stamp, coh_reads_after_commit)) [[unlikely]] {
        CohDir::ProdImageWrite(image.coh_slot, reinterpret_cast<u64>(static_cast<Image&>(image).Handle()),
                               image.cpu_addr, image.guest_size_bytes, image.coh_stamp,
                               kind == Coh::KindClear, coh_reads_after_commit);
    }
    if (Coh::mode == Coh::Mode::Off) {
        return;
    }
    Coh::EmitImage(kind, certain,
                   reinterpret_cast<u64>(static_cast<Image&>(image).Handle()), image.cpu_addr,
                   image.guest_size_bytes, image.coh_stamp);
}

template <class P>
void TextureCache<P>::CohInheritStamp(ImageBase& successor, const ImageBase& source,
                                      std::span<const ImageCopy> copies, bool block_units) noexcept {
    if (!source.coh_stamp || copies.empty()) return;
    constexpr auto scattered = ImageFlagBits::Sparse | ImageFlagBits::NonContiguous |
        ImageFlagBits::Remapped | ImageFlagBits::Unbacked | ImageFlagBits::UnwrittenSparse |
        ImageFlagBits::SparseLayers;
#ifndef NX2_COH_LAZY_JOINS
    CopySpans spans;
#endif
    s32 trim = 0;
    if (CohDir::on && False(successor.flags & scattered)) {
        const u64 begin = (std::max)(source.cpu_addr, successor.cpu_addr);
        const u64 end = (std::min)(source.cpu_addr + source.guest_size_bytes,
                                    successor.cpu_addr + successor.guest_size_bytes);
        if (begin >= end) return;
        // AddImageAlias already uses block units, even for identical compressed formats.
        // Alias and shrink copies address the trimmed host image, not guest mip zero.
        trim = True(source.flags & ImageFlagBits::TrimmedLevels) &&
               False(source.flags & ImageFlagBits::AcceleratedUpload)
                   ? static_cast<s32>(source.host_level_offset) : 0;
#ifndef NX2_COH_LAZY_JOINS
        spans = CohCopySpans(source.info, source.cpu_addr, begin, end, copies, block_units, trim);
#endif
    }
    const auto inherited = CohDir::FeedCopy({
        .from = reinterpret_cast<u64>(static_cast<const Image&>(source).Handle()),
        .from_begin = source.cpu_addr,
        .from_end = source.cpu_addr + source.guest_size_bytes,
        .from_stamp = source.coh_stamp,
        .to = reinterpret_cast<u64>(static_cast<Image&>(successor).Handle()),
        .to_begin = successor.cpu_addr,
        .to_end = successor.cpu_addr + successor.guest_size_bytes,
        .from_format = static_cast<u32>(source.info.format),
        .to_format = static_cast<u32>(successor.info.format),
        .from_samples = static_cast<u32>(source.info.num_samples),
        .to_samples = static_cast<u32>(successor.info.num_samples),
        .from_levels = static_cast<u32>(source.info.resources.levels),
        .to_levels = static_cast<u32>(successor.info.resources.levels),
        .from_layers = static_cast<u32>(source.info.resources.layers),
        .to_layers = static_cast<u32>(successor.info.resources.layers),
        .from_astc = source.info.astc_opaque,
        .to_astc = successor.info.astc_opaque,
        .scattered_destination = True(successor.flags & scattered),
        .source_slot = source.coh_slot,
        .source_birth = source.coh_birth,
#ifdef NX2_COH_LAZY_JOINS
        .info = &source.info,
        .descriptors = copies.data(),
        .count = copies.size(),
        .block_units = block_units,
        .trim = trim,
#else
        .spans = spans,
#endif
    });
    successor.coh_stamp = (std::max)(successor.coh_stamp, inherited);
}

template <class P>
void TextureCache<P>::CohDmaImageWrite(ImageBase& image, bool modifies_image) noexcept {
    if (modifies_image) {
        Coh::StampStandalone(); // (a write of its own: its number first)
        Coh::SetEmitClass(Coh::FaultDmaUpload);
        CohImageWrite(image, false, Coh::KindDma);
        Coh::SetEmitClass(Coh::FaultNone);
    }
}

template <class P>
u64 TextureCache<P>::CohImageEndAt(DAddr cpu_addr) noexcept {
    u64 end = 0;
    try {
        // The furthest end among the images that hold the address in one piece (the reach
        // rule; an image whose bytes are scattered or remapped has no single extent from
        // there: it does not count)
        constexpr ImageFlagBits scattered = ImageFlagBits::Sparse | ImageFlagBits::NonContiguous |
                                            ImageFlagBits::Remapped | ImageFlagBits::Unbacked |
                                            ImageFlagBits::UnwrittenSparse |
                                            ImageFlagBits::SparseLayers;
        ForEachImageInRegion(cpu_addr, 1, [&](ImageId, ImageBase& image) {
            const u64 image_end = image.cpu_addr + image.guest_size_bytes;
            if (False(image.flags & scattered) && image.cpu_addr <= cpu_addr &&
                cpu_addr < image_end && image_end > end) {
                end = image_end;
            }
        });
    } catch (...) {
    }
    return end;
}

template <class P>
void TextureCache<P>::CohCommitWrites(u32 slot_mask, bool certain, bool storage_images,
                                      u8 kind) noexcept {
    if (Coh::mode == Coh::Mode::Off && !coh_track_images) {
        return; // (EDEN_NX2_COH_R1 alone: the writes reach CohImageWrite for its drops)
    }
    for (; slot_mask != 0; slot_mask &= slot_mask - 1) {
        const u32 slot = static_cast<u32>(std::countr_zero(slot_mask));
        if (slot > NUM_RT) {
            break;
        }
        const ImageViewId view_id = slot < NUM_RT ? render_targets.color_buffer_ids[slot]
                                                  : render_targets.depth_buffer_id;
        if (!view_id || view_id == NULL_IMAGE_VIEW_ID) {
            continue;
        }
        const ImageViewBase& view = slot_image_views[view_id];
        if (view.IsBuffer()) {
            continue;
        }
        CohImageWrite(slot_images[view.image_id], certain, kind);
    }
    if (storage_images) {
        for (const ImageId image_id : storage_writes_pending) {
            CohImageWrite(slot_images[image_id], certain, kind);
        }
    }
}

template <class P>
void TextureCache<P>::CohDirImageBorn(ImageId image_id) noexcept {
    if (!CohDir::on) {
        return;
    }
    Image& image = slot_images[image_id];
    constexpr ImageFlagBits scattered = ImageFlagBits::Sparse | ImageFlagBits::NonContiguous |
                                        ImageFlagBits::Remapped | ImageFlagBits::Unbacked |
                                        ImageFlagBits::UnwrittenSparse |
                                        ImageFlagBits::SparseLayers;
    u64 prefix = 0;
    if ((image.flags & scattered) == ImageFlagBits::NonContiguous &&
        gpu_memory->GpuToCpuAddressWalked(image.gpu_addr) == image.cpu_addr) {
        prefix = gpu_memory->MaxContinuousRange(image.gpu_addr, image.guest_size_bytes);
    }
    image.coh_slot = CohDir::ProdImageBorn(reinterpret_cast<u64>(image.Handle()), image.cpu_addr,
                          image.cpu_addr + image.guest_size_bytes, image.coh_stamp,
                          True(image.flags & scattered), prefix);
    image.coh_birth = image.coh_slot ? image.coh_slot->birth : 0;
}

template <class P>
void TextureCache<P>::CohImageBorn(ImageId image_id) noexcept {
    CohDirImageBorn(image_id);
    if (!CohCensus::on) { return; }
    const Image& image = slot_images[image_id];
    constexpr ImageFlagBits scattered = ImageFlagBits::Sparse | ImageFlagBits::NonContiguous |
        ImageFlagBits::Remapped | ImageFlagBits::Unbacked | ImageFlagBits::UnwrittenSparse | ImageFlagBits::SparseLayers;
    CohCensus::ImageBorn({
        .handle = reinterpret_cast<u64>(image.Handle()),
        .gpu_addr = image.gpu_addr,
        .cpu_addr = image.cpu_addr,
        .guest_size = image.guest_size_bytes,
        .width = image.info.size.width,
        .height = image.info.size.height,
        .depth = image.info.size.depth,
        .format = static_cast<u32>(image.info.format),
        .levels = static_cast<u32>(image.info.resources.levels),
        .layers = static_cast<u32>(image.info.resources.layers),
        .flags = static_cast<u32>(image.flags),
        .id = image_id.index,
        .type = static_cast<u8>(image.info.type),
        .scattered = True(image.flags & scattered),
        .coh_stamp = image.coh_stamp,
#ifdef NX2_COH_DIAG
        .block_height = image.info.type == ImageType::e2D ? image.info.block.height : 0,
        .block_depth = image.info.type == ImageType::e2D ? image.info.block.depth : 0,
        .tile_spacing = image.info.tile_width_spacing, .samples = image.info.num_samples, .native_tiling = gpu_memory->UsesNativeTiling() && !image.info.maxwell_order,
#endif
    });
}

template <class P>
std::string TextureCache<P>::CohGpuModifiedIn(DAddr cpu_addr, u64 size) {
    std::string list = "[";
    ForEachImageInRegion(cpu_addr, size, [&](ImageId, Image& image) {
        if (False(image.flags & ImageFlagBits::GpuModified)) {
            return;
        }
        list += fmt::format(R"({}{{"va":"{:x}","da":"{:x}","sz":{},"w":{},"h":{},"d":{},"fmt":{},)"
                            R"("lv":{},"ly":{},"fl":"{:x}","tick":{}}})",
                            list.size() > 1 ? "," : "", image.gpu_addr, image.cpu_addr,
                            image.guest_size_bytes, image.info.size.width, image.info.size.height,
                            image.info.size.depth, static_cast<u32>(image.info.format),
                            image.info.resources.levels, image.info.resources.layers,
                            static_cast<u32>(image.flags), image.modification_tick);
    });
    return list + "]";
}

template <class P>
std::pair<bool, u64> TextureCache<P>::CohConflictReach(DAddr cpu_addr, u64 size) {
    bool inside = false;
    u64 covered = 0;
    ForEachImageInRegion(cpu_addr, size, [&](ImageId, Image& image) {
        if (False(image.flags & ImageFlagBits::GpuModified)) {
            return;
        }
        // (a sparse image by its whole span, not its mapped views)
        const DAddr begin = image.cpu_addr;
        const DAddr end = image.cpu_addr + image.guest_size_bytes;
        if (begin <= cpu_addr && cpu_addr < end) {
            inside = true;
        } else {
            const DAddr lo = (std::max)(begin, cpu_addr);
            const DAddr hi = (std::min)(end, cpu_addr + size);
            covered += hi > lo ? hi - lo : 0;
        }
    });
    return {inside, covered};
}

template <class P>
void TextureCache<P>::CohDirectWriteConflict(DAddr cpu_addr, u64 size) noexcept {
    if (!CohCensus::on) {
        return;
    }
    try {
        CohCensus::NoteDirectConflict(cpu_addr, size, false, CohGpuModifiedIn(cpu_addr, size));
    } catch (...) {
    }
}

template <class P>
std::string TextureCache<P>::Nx2CohCompare(GPUVAddr gpu_addr, u32 image_id,
                                           std::span<const u8> host, std::span<const u8> buffer,
                                           std::span<const u8> guest) {
    std::scoped_lock lock{mutex};
    // The image the host bytes came from (Nx2HostDumpImage's choice)
    GuestImageFacts facts = GuestImageAt(gpu_addr);
    ForEachImageInRegionGPU(channel_state->gpu_memory.GetID(), gpu_addr, 1,
                            [&](ImageId id, Image& image) {
        if (image.gpu_addr == gpu_addr && id.index == image_id) {
            facts.found = true;
            facts.guest_size = image.guest_size_bytes;
            facts.flags = image.flags;
            facts.info = &image.info;
        }
    });
    if (!facts.found) {
        return R"("cmp":"no image")";
    }
    const ImageInfo& info = *facts.info;
    constexpr ImageFlagBits unusable =
        ImageFlagBits::Converted | ImageFlagBits::Sparse | ImageFlagBits::NonContiguous |
        ImageFlagBits::Remapped | ImageFlagBits::Unbacked | ImageFlagBits::TrimmedLevels |
        ImageFlagBits::Rescaled | ImageFlagBits::UnwrittenSparse | ImageFlagBits::SparseLayers;
    if (True(facts.flags & unusable) || info.num_samples != 1 ||
        buffer.size() < facts.guest_size || guest.size() < facts.guest_size) {
        return fmt::format(R"("cmp":"unsupported","flags":"{:x}","samples":{})",
                           static_cast<u32>(facts.flags), info.num_samples);
    }
    // Both guest-layout copies in the layout the host image was read in (level 0, linear)
    const u64 linear_size = CalculateUnswizzledSizeBytes(info);
    // Only formats the host holds byte for byte as the guest does: plain colour formats, not
    // the packed 16-bit ones, RGB32F and E5B9G9R9 (stored in another host format), block
    // compressed ones or depth and stencil (downloaded in the host's layout)
    using VideoCore::Surface::PixelFormat;
    const PixelFormat format = info.format;
    const bool plain =
        VideoCore::Surface::GetFormatType(format) == VideoCore::Surface::SurfaceType::ColorTexture &&
        VideoCore::Surface::DefaultBlockWidth(format) == 1 &&
        VideoCore::Surface::DefaultBlockHeight(format) == 1 &&
        format != PixelFormat::R5G6B5_UNORM && format != PixelFormat::B5G6R5_UNORM &&
        format != PixelFormat::A1R5G5B5_UNORM && format != PixelFormat::A1B5G5R5_UNORM &&
        format != PixelFormat::A5B5G5R1_UNORM && format != PixelFormat::A4B4G4R4_UNORM &&
        format != PixelFormat::G4R4_UNORM && format != PixelFormat::R32G32B32_FLOAT &&
        format != PixelFormat::E5B9G9R9_FLOAT;
    if (!plain) {
        return fmt::format(R"("cmp":"unsupported","why":"format","host_bytes":{},)"
                           R"("linear_bytes":{})",
                           host.size(), linear_size);
    }
    const auto level0 = [&](std::span<const u8> in, std::vector<u8>& out) -> u64 {
        out.assign(linear_size, 0);
        if (info.type == ImageType::Linear) {
            const u64 size = (std::min<u64>)(in.size(), out.size());
            std::memcpy(out.data(), in.data(), size);
            return size;
        }
        const auto copies =
            UnswizzleImage(*gpu_memory, gpu_addr, info, in.first(facts.guest_size), out);
        return copies.empty() || copies[0].buffer_offset != 0 ? 0 : copies[0].buffer_size;
    };
    std::vector<u8> buffer_linear;
    std::vector<u8> guest_linear;
    // Level 0 as downloaded must be level 0 as unswizzled: no silent cut
    const u64 buffer_size = level0(buffer, buffer_linear);
    const u64 guest_size = level0(guest, guest_linear);
    const u64 size = host.size();
    if (size == 0 || buffer_size != size || guest_size != size) {
        return fmt::format(R"("cmp":"unsupported","why":"layout","host_bytes":{},)"
                           R"("linear_bytes":{},"level0_bytes":{})",
                           host.size(), linear_size, (std::min)(buffer_size, guest_size));
    }
    const auto differ = [size](const u8* a, const u8* b) {
        u64 count = 0;
        u64 first = ~u64{0};
        for (u64 i = 0; i < size; ++i) {
            if (a[i] != b[i]) {
                if (count++ == 0) {
                    first = i;
                }
            }
        }
        return std::pair{count, first};
    };
    const auto nonzero = [size](const u8* a) {
        u64 count = 0;
        for (u64 i = 0; i < size; ++i) {
            count += a[i] != 0;
        }
        return count;
    };
    const auto [ib, ib_first] = differ(host.data(), buffer_linear.data());
    const auto [ig, ig_first] = differ(host.data(), guest_linear.data());
    const auto [bg, bg_first] = differ(buffer_linear.data(), guest_linear.data());
    return fmt::format(R"("cmp":"ok","cmp_bytes":{},"img_buf":{},"img_ram":{},"buf_ram":{},)"
                       R"("img_buf_first":{},"img_ram_first":{},"buf_ram_first":{},)"
                       R"("nz_img":{},"nz_buf":{},"nz_ram":{},"img_levels":{},"img_layers":{},)"
                       R"("img_type":{})",
                       size, ib, ig, bg, static_cast<s64>(ib_first), static_cast<s64>(ig_first),
                       static_cast<s64>(bg_first), nonzero(host.data()),
                       nonzero(buffer_linear.data()), nonzero(guest_linear.data()),
                       info.resources.levels, info.resources.layers,
                       static_cast<u32>(info.type));
}

template <class P>
void TextureCache<P>::NoteWrittenBack(DAddr cpu_addr, u64 size) {
    ForgetGpuDropped(cpu_addr, size);
    if (CohDir::settle) {
        return; // the proven source was credited above; aliases may have newer content
    }
    // No image there is evidence of stale guest memory any more: not one made over such a range
    // (StaleGuest), nor a GPU-written one (the one written back when it keeps GpuModified, an
    // older one its bytes replaced), until something is written into it again (GuestLoaded
    // stands for "nothing guest memory lacks"; one only partly in the range loses its evidence
    // for the rest too, which costs an upload at most).
    ForEachImageInRegion(cpu_addr, size, [](ImageId, ImageBase& image) {
        image.flags = (image.flags & ~ImageFlagBits::StaleGuest) | ImageFlagBits::GuestLoaded;
    });
}

template <class P>
ImageId TextureCache<P>::JoinImages(const ImageInfo& info, GPUVAddr gpu_addr, DAddr cpu_addr,
                                    ImageRequest request) {
    ImageInfo new_info = info;
    const size_t size_bytes = CalculateGuestSizeInBytes(new_info);
    const bool broken_views = runtime.HasBrokenTextureViewFormats();
    const bool native_bgr = runtime.HasNativeBgr();
    join_overlap_ids.clear();
    join_overlaps_found.clear();
    join_left_aliased_ids.clear();
    join_right_aliased_ids.clear();
    join_ignore_textures.clear();
    join_bad_overlap_ids.clear();
    join_copies_to_do.clear();
    join_alias_indices.clear();
    // Memory profile: a trimmed array serves sampling only and stands alone. One that another
    // image is made over goes before the scan below sees it (an unconditional out-of-line call:
    // this function's control flow is profiled).
    ReplaceTrimmedOverlaps(cpu_addr, size_bytes, &info, static_cast<s32>(request));
    const bool this_is_linear = info.type == ImageType::Linear;
    const auto region_check = [&](ImageId overlap_id, ImageBase& overlap) {
        if (True(overlap.flags & ImageFlagBits::Remapped)) {
            join_ignore_textures.insert(overlap_id);
            return;
        }
        const bool overlap_is_linear = overlap.info.type == ImageType::Linear;
        if (this_is_linear != overlap_is_linear) {
            return;
        }
        if (this_is_linear && overlap_is_linear) {
            if (info.pitch == overlap.info.pitch && gpu_addr == overlap.gpu_addr) {
                // Alias linear images with the same pitch
                join_left_aliased_ids.push_back(overlap_id);
            }
            return;
        }
        join_overlaps_found.insert(overlap_id);
        constexpr bool strict_size = true;
        const std::optional<OverlapResult> solution = ResolveOverlap(
            new_info, gpu_addr, cpu_addr, overlap, strict_size, broken_views, native_bgr);
        if (solution) {
            gpu_addr = solution->gpu_addr;
            cpu_addr = solution->cpu_addr;
            new_info.resources = solution->resources;
            join_overlap_ids.push_back(overlap_id);
            join_copies_to_do.emplace_back(JoinCopy{false, overlap_id});
            return;
        }
        constexpr auto options = RelaxedOptions::Size | RelaxedOptions::Format;
        const ImageBase new_image_base(new_info, gpu_addr, cpu_addr);
        if (IsSubresource(new_info, overlap, gpu_addr, options, broken_views, native_bgr)) {
            join_left_aliased_ids.push_back(overlap_id);
            overlap.flags |= ImageFlagBits::Alias;
            join_copies_to_do.emplace_back(JoinCopy{true, overlap_id});
        } else if (IsSubresource(overlap.info, new_image_base, overlap.gpu_addr, options,
                                 broken_views, native_bgr)) {
            join_right_aliased_ids.push_back(overlap_id);
            overlap.flags |= ImageFlagBits::Alias;
            join_copies_to_do.emplace_back(JoinCopy{true, overlap_id});
        } else {
            join_bad_overlap_ids.push_back(overlap_id);
        }
    };
    ForEachImageInRegion(cpu_addr, size_bytes, region_check);
    const auto region_check_gpu = [&](ImageId overlap_id, ImageBase& overlap) {
        if (!join_overlaps_found.contains(overlap_id)) {
            if (True(overlap.flags & ImageFlagBits::Remapped)) {
                join_ignore_textures.insert(overlap_id);
            }
            if (overlap.gpu_addr == gpu_addr && overlap.guest_size_bytes == size_bytes) {
                join_ignore_textures.insert(overlap_id);
            }
        }
    };
    ForEachSparseImageInRegion(channel_state->gpu_memory.GetID(), gpu_addr, size_bytes,
                               region_check_gpu);
    // ... and an array made beside aliases, overlaps or GPU data that is copied in keeps all its
    // mip levels (out of line as above).
    KeepJoinedUntrimmed(new_info, gpu_addr, request);

    // The new image's guest range (a join may have moved its base and grown it).
    const u64 new_size = CalculateGuestSizeInBytes(new_info);
    const DAddr new_end = cpu_addr + new_size;
    const auto plain = [](const ImageInfo& image_info) {
        return image_info.type == ImageType::e2D && image_info.resources.levels == 1 &&
               image_info.resources.layers == 1;
    };
    u32 census_evicted = 0;
    ImageId relocated{};
    if (const u64 evict_frames = TcOverlapEvictFrames();
        evict_frames != 0 && !join_bad_overlap_ids.empty() && plain(new_info) &&
        (request == ImageRequest::ColorTarget || request == ImageRequest::DepthTarget)) {
        // EDEN_NX2_TC_OVERLAP_EVICT: the images this render target overlaps without fitting them
        // share its memory on the console: once it is drawn nothing can expect their old contents.
        // An overlap within the padding of the two shares no texel. One used in the current
        // frame stays whatever the age asked for (this draw's textures were prepared before its
        // render targets; and a target made in this frame is never deleted by the next lookup).
        const u64 new_padding = new_size - (std::min)(new_size, CalculateUnswizzledSizeBytes(new_info));
        constexpr auto keep_flags = ImageFlagBits::IsDecoding | ImageFlagBits::Remapped |
                                    ImageFlagBits::Sparse | ImageFlagBits::SparseLayers |
                                    ImageFlagBits::Unbacked | ImageFlagBits::UnwrittenSparse;
        boost::container::small_vector<ImageId, 16> evicted;
        for (const ImageId overlap_id : join_bad_overlap_ids) {
            const ImageBase& overlap = slot_images[overlap_id];
            // (A Recurring one is at a placement the game returns to: the collector's.)
            if (True(overlap.flags & (keep_flags | ImageFlagBits::Recurring)) ||
                !plain(overlap.info) || frame_tick - LruStamp(overlap) < evict_frames) {
                continue;
            }
            const DAddr begin = (std::max)(cpu_addr, overlap.cpu_addr);
            const DAddr end = (std::min)(new_end, overlap.cpu_addr_end);
            if (end <= begin || end - begin <= new_padding + GuestPadding(overlap)) {
                continue;
            }
            // One with GPU writes (also a partly CPU-written one: the rest of it is still the
            // only copy) goes only when newer GPU writes already replaced them (the new target
            // may never be written, or not all of it).
            if (False(overlap.flags & ImageFlagBits::GpuModified)) {
                evicted.push_back(overlap_id);
                continue;
            }
            const u64 left = BytesNotSuperseded(overlap);
            if (TcChurnCensus()) [[unlikely]] {
                const u64 bytes = overlap.guest_size_bytes;
                ++cover_census[left == 0 ? 0 : left <= bytes / 16 ? 1 : left <= bytes / 8 ? 2 : 3];
            }
            if (const u64 tolerance = TcCoverTol();
                left <= (tolerance != 0 ? overlap.guest_size_bytes / tolerance : 0)) {
                evicted.push_back(overlap_id);
            }
        }
        // An image goes with all of its aliases or stays (the collector brings a surviving
        // alias up to date before it deletes one).
        for (bool removed = true; removed;) {
            removed = false;
            for (auto it = evicted.begin(); it != evicted.end();) {
                const bool alias_stays = std::ranges::any_of(
                    slot_images[*it].aliased_images, [&](const AliasedImage& alias) {
                        return std::ranges::find(evicted, alias.id) == evicted.end();
                    });
                if (alias_stays) {
                    it = evicted.erase(it);
                    removed = true;
                } else {
                    ++it;
                }
            }
        }
        for (const ImageId overlap_id : evicted) {
            Image& overlap = slot_images[overlap_id];
            if (TcChurnCensus() && churn_detail_left != 0) [[unlikely]] {
                --churn_detail_left;
                LOG_INFO(HW_GPU,
                         "TC evict: {} target {:#x}+{:#x} {}x{} format {} over {:#x}+{:#x} {}x{} "
                         "format {} flags {:#x} age {} mod {} (shared {:#x}, padding {:#x}+{:#x})",
                         request == ImageRequest::ColorTarget ? "colour" : "depth", cpu_addr,
                         new_size, new_info.size.width, new_info.size.height,
                         static_cast<u32>(new_info.format), overlap.cpu_addr,
                         overlap.guest_size_bytes, overlap.info.size.width,
                         overlap.info.size.height, static_cast<u32>(overlap.info.format),
                         static_cast<u32>(overlap.flags), frame_tick - LruStamp(overlap),
                         modification_tick - overlap.modification_tick,
                         (std::min)(new_end, overlap.cpu_addr_end) -
                             (std::max)(cpu_addr, overlap.cpu_addr),
                         new_padding, GuestPadding(overlap));
            }
            if (GuestIsStale(overlap)) {
                NoteGpuDropped(overlap);
            }
            NoteEvicted(overlap);
            join_bad_overlap_ids.erase(std::ranges::find(join_bad_overlap_ids, overlap_id));
            if (True(overlap.flags & ImageFlagBits::Tracked)) {
                UntrackImage(overlap, overlap_id);
            }
            UnregisterImage(overlap_id);
            if (TcRelocate() && CanPark(overlap_id)) {
                // EDEN_NX2_TC_RELOCATE: kept for a new image of its shape (below, or one of
                // the next lookups: its neighbour's successor often deletes it first).
                ParkImage(overlap_id);
            } else {
                churn_reason = ChurnOverlapEvict;
                DeleteImage(overlap_id);
            }
        }
        overlap_evictions += evicted.size();
        census_evicted = static_cast<u32>(evicted.size());
    }
    // EDEN_NX2_TC_RELOCATE: a parked image of exactly this shape becomes the new image. Only
    // where the new image's first refresh defines all of it (one level and layer: zeroed,
    // uploaded whole, or fully cleared first), with nothing to copy in from other images.
    if (!parked_images.empty() && plain(new_info) && join_overlap_ids.empty() &&
        join_copies_to_do.empty() && join_left_aliased_ids.empty() &&
        join_right_aliased_ids.empty() && cpu_addr < ~(1ULL << 40) &&
        !Tegra::Nx2InSparseRegion(gpu_addr, new_size)) {
        relocated = TakeParked(new_info, gpu_addr, cpu_addr);
    }
    // EDEN_NX2_TC_STALE_SKIP: no upload where the GPU wrote the range last. The bytes between
    // the images of a transient heap (its allocation alignment) are under none of them: with
    // EDEN_NX2_TC_COVER_TOL=n up to 1/2n of the range may be uncovered (none by default).
    bool stale_guest = false;
    u64 census_uncovered = 0;
    // Not with resolution scaling: RescaleRenderTargets may scale a new target before its
    // first prepare, which reads it.
    if (TcStaleSkipFrames() != 0 && request != ImageRequest::Other && join_copies_to_do.empty() &&
        !Settings::values.resolution_info.active &&
        join_left_aliased_ids.empty() && join_right_aliased_ids.empty() &&
        cpu_addr < ~(1ULL << 40) && new_info.type != ImageType::Linear &&
        new_info.type != ImageType::Buffer &&
        (!join_bad_overlap_ids.empty() ||
         (cpu_addr < gpu_dropped_end && new_end > gpu_dropped_begin))) {
        // A texture's bytes may be the guest's own (written where no tracked image saw it):
        // only live images count for it, whose tracking sees guest writes.
        const bool target =
            request == ImageRequest::ColorTarget || request == ImageRequest::DepthTarget;
        const u64 tolerance = TcCoverTol() != 0 ? new_size / TcCoverTol() / 2 : 0;
        census_uncovered = BytesNotGpuWritten(cpu_addr, new_size, join_bad_overlap_ids, target);
        stale_guest = census_uncovered <= tolerance;
        if (TcChurnCensus()) [[unlikely]] {
            ++cover_census[4 + (census_uncovered == 0               ? 0
                                : census_uncovered <= new_size / 16 ? 1
                                : census_uncovered <= new_size / 8  ? 2
                                                                    : 3)];
            if (!stale_guest && !target &&
                BytesNotGpuWritten(cpu_addr, new_size, join_bad_overlap_ids, true) <= tolerance) {
                ++stale_texture_dropped_only;
            }
        }
    }

    bool can_rescale = info.rescaleable;
    bool any_rescaled = false;
    for (const auto& copy : join_copies_to_do) {
        if (!can_rescale) {
            break;
        }
        Image& sibling = slot_images[copy.id];
        can_rescale &= ImageCanRescale(sibling);
        any_rescaled |= True(sibling.flags & ImageFlagBits::Rescaled);
    }

    can_rescale &= any_rescaled;

    if (can_rescale) {
        for (const auto& copy : join_copies_to_do) {
            Image& sibling = slot_images[copy.id];
            ScaleUp(sibling);
        }
    } else {
        for (const auto& copy : join_copies_to_do) {
            Image& sibling = slot_images[copy.id];
            ScaleDown(sibling);
        }
    }

    if constexpr (requires { runtime.UseOpaqueAstcFormat(); }) {
        // Opaque ASTC goes to BC1 rather than BC3 when it is re-compressed (the Vulkan runtime
        // decides). The guest data is already there when an image is first used.
        constexpr size_t MaxScanBytes = 64_MiB;
        if (IsPixelFormatASTC(new_info.format) && runtime.UseOpaqueAstcFormat()) {
            const size_t scan_bytes = CalculateGuestSizeInBytes(new_info);
            if (scan_bytes <= MaxScanBytes) {
                astc_scan_buffer.resize(scan_bytes);
                gpu_memory->ReadBlockUnsafe(gpu_addr, astc_scan_buffer.data(), scan_bytes);
                new_info.astc_opaque = AstcDataLooksOpaque(astc_scan_buffer);
                ++(new_info.astc_opaque ? astc_opaque_images : astc_alpha_images);
            }
        }
    }
    if (std::ranges::any_of(join_copies_to_do, [this](const JoinCopy& copy) {
            return True(slot_images[copy.id].flags & ImageFlagBits::GpuModified);
        })) {
        // The GPU's data is copied into the new image: it must not be made without memory.
        Tegra::Nx2SparseMarkWritten(gpu_addr, CalculateGuestSizeInBytes(new_info));
    }
    const ImageId new_image_id =
        relocated ? relocated : slot_images.insert(runtime, new_info, gpu_addr, cpu_addr);
    Image& new_image = slot_images[new_image_id];
    // EDEN_NX2_GPU_CENSUS: the request that makes it, for its join copies' `use=`.
    new_image.census_use = census_request_use;
    new_image.hinted = creating_hinted && request == ImageRequest::Texture;

    new_image.allocation_tick = frame_tick;
    NoteTrimmedImage(new_image);
    Common::MemCensus::NoteEvent(new_image.guest_size_bytes, false);
    {
        // Which shapes are being created (periodic log): format, type, levels, layers, size.
        const u64 key = (u64{static_cast<u32>(new_info.format)} << 56) |
                        (u64{static_cast<u32>(new_info.type)} << 52) |
                        (u64{static_cast<u32>(new_info.resources.levels) & 0xF} << 48) |
                        (u64{static_cast<u32>(new_info.resources.layers) & 0xFFF} << 36) |
                        (u64{new_info.size.width & 0x3FFFF} << 18) | (new_info.size.height & 0x3FFFF);
        auto& shape = created_shapes[key];
        ++shape.first;
        shape.second = gpu_addr;
        images_created += relocated ? 0 : 1;
        if (TcChurnCensus()) [[unlikely]] {
            ChurnShape& churn = churn_shapes[key];
            ++churn.count;
            churn.relocated += relocated ? 1 : 0;
            ++churn.requests[static_cast<size_t>(request)];
            churn.addrs.insert(gpu_addr);
            churn.min_addr = (std::min)(churn.min_addr, gpu_addr);
            churn.max_addr = (std::max)(churn.max_addr, gpu_addr);
            if (churn.samples.size() < 6) {
                churn.samples.emplace_back(gpu_addr, cpu_addr);
            }
            churn.fake_cpu += cpu_addr >= (~(1ULL << 40ULL)) ? 1 : 0;
            churn.joined += join_overlap_ids.empty() ? 0 : 1;
            churn.aliased += join_left_aliased_ids.empty() && join_right_aliased_ids.empty() ? 0 : 1;
            churn.bad_overlap += join_bad_overlap_ids.empty() ? 0 : 1;
            churn.overlaps += static_cast<u32>(join_overlaps_found.size());
            churn.stale += stale_guest ? 1 : 0;
            churn.evicted += census_evicted;
            churn.uncovered += census_uncovered;
            if (const auto it = churn_deleted_at.find(gpu_addr); it != churn_deleted_at.end()) {
                ++churn.redo[it->second];
            }
            // Images at this address the lookup did not take and this one does not replace.
            bool coexist = false, remapped = false, same = false;
            if (const auto alloc = image_allocs_table.find(gpu_addr);
                alloc != image_allocs_table.end()) {
                for (const ImageId other_id : slot_image_allocs[alloc->second].images) {
                    if (other_id == new_image_id ||
                        std::ranges::find(join_overlap_ids, other_id) != join_overlap_ids.end() ||
                        join_ignore_textures.contains(other_id)) {
                        continue;
                    }
                    const ImageBase& other = slot_images[other_id];
                    coexist = true;
                    remapped |= True(other.flags & ImageFlagBits::Remapped);
                    same |= other.info.format == new_info.format &&
                            other.info.size == new_info.size;
                }
            }
            churn.coexist += coexist ? 1 : 0;
            churn.coexist_remapped += remapped ? 1 : 0;
            churn.coexist_same += same ? 1 : 0;
            if (request == ImageRequest::Texture && churn_detail_left != 0 &&
                (!join_bad_overlap_ids.empty() || churn_deleted_at.contains(gpu_addr))) {
                // A sampled image made beside images that do not fit it, or where one was deleted.
                --churn_detail_left;
                std::string overlaps;
                for (const ImageId overlap_id : join_bad_overlap_ids) {
                    const ImageBase& overlap = slot_images[overlap_id];
                    overlaps += fmt::format(" [{:#x}+{:#x} {}x{}x{} layers {} levels {} format {} "
                                            "flags {:#x} age {} mod {}]",
                                            overlap.cpu_addr, overlap.guest_size_bytes,
                                            overlap.info.size.width, overlap.info.size.height,
                                            overlap.info.size.depth, overlap.info.resources.layers,
                                            overlap.info.resources.levels,
                                            static_cast<u32>(overlap.info.format),
                                            static_cast<u32>(overlap.flags),
                                            frame_tick - LruStamp(overlap),
                                            modification_tick - overlap.modification_tick);
                }
                const auto deleted = churn_deleted_at.find(gpu_addr);
                LOG_INFO(HW_GPU,
                         "TC texture: {:#x} cpu {:#x}+{:#x} {}x{}x{} layers {} levels {} format {} "
                         "stale {} uncovered {:#x}, deleted here before by {}, {} aliases, "
                         "overlaps:{}",
                         gpu_addr, cpu_addr, new_size, new_info.size.width, new_info.size.height,
                         new_info.size.depth, new_info.resources.layers, new_info.resources.levels,
                         static_cast<u32>(new_info.format), stale_guest, census_uncovered,
                         deleted != churn_deleted_at.end() ? static_cast<int>(deleted->second) : -1,
                         join_left_aliased_ids.size() + join_right_aliased_ids.size(), overlaps);
            }
        }
    }
    if (True(new_image.flags & ImageFlagBits::SparseLayers)) {
        ++created_sparse_layers;
    } else if (True(new_image.flags & ImageFlagBits::UnwrittenSparse)) {
        ++created_unwritten_sparse;
    } else if (True(new_image.flags & ImageFlagBits::Unbacked)) {
        ++created_unbacked;
    }

    if (!gpu_memory->IsContinuousRange(new_image.gpu_addr, new_image.guest_size_bytes)) {
        new_image.flags |= ImageFlagBits::NonContiguous;
        if (new_info.is_sparse) {
            new_image.flags |= ImageFlagBits::Sparse;
        }
    }

    for (const ImageId overlap_id : join_ignore_textures) {
        Image& overlap = slot_images[overlap_id];
        if (True(overlap.flags & ImageFlagBits::GpuModified)) {
            UNIMPLEMENTED();
        }
        if (True(overlap.flags & ImageFlagBits::Tracked)) {
            UntrackImage(overlap, overlap_id);
        }
        UnregisterImage(overlap_id);
        churn_reason = ChurnJoinIgnored;
        DeleteImage(overlap_id);
    }

    static const bool census_uploads = GpuCensus::On();
    if (census_uploads) [[unlikely]] {
        // Step 7c: the creation upload below, its joined overlaps, and an earlier image of
        // 4 MiB or more created at this address in the frame.
        census_creating = true;
        census_join_count = join_overlap_ids.size();
        census_pair = false;
        if (new_image.guest_size_bytes >= 4_MiB) {
            if (census_creations_tick != frame_tick) {
                census_creations_tick = frame_tick;
                census_creations.clear();
            }
            census_pair = std::ranges::find(census_creations, gpu_addr) != census_creations.end();
            if (!census_pair && census_creations.size() < 256) {
                census_creations.push_back(gpu_addr);
            }
        }
    }
    ImageBase& new_image_base = new_image;
    for (const ImageId aliased_id : join_right_aliased_ids) {
        ImageBase& aliased = slot_images[aliased_id];
        size_t alias_index = new_image_base.aliased_images.size();
        if (!AddImageAlias(new_image_base, aliased, new_image_id, aliased_id)) {
            continue;
        }
        join_alias_indices.emplace(aliased_id, alias_index);
        new_image.flags |= ImageFlagBits::Alias;
    }
    for (const ImageId aliased_id : join_left_aliased_ids) {
        ImageBase& aliased = slot_images[aliased_id];
        size_t alias_index = new_image_base.aliased_images.size();
        if (!AddImageAlias(aliased, new_image_base, aliased_id, new_image_id)) {
            continue;
        }
        join_alias_indices.emplace(aliased_id, alias_index);
        new_image.flags |= ImageFlagBits::Alias;
    }
    constexpr auto no_stale_flags = ImageFlagBits::Sparse | ImageFlagBits::SparseLayers |
                                    ImageFlagBits::UnwrittenSparse | ImageFlagBits::Unbacked;
    // An alias copy below that writes all of the new image (a GPU-written image at least as large
    // over the same texels, such as the padded depth target a shadow map is sampled from) leaves
    // nothing of an upload: exact, but under the same switch.
    // EDEN_NX2_TC_OVERLAP_EVICT: back at a placement an image of this shape was deleted from.
    // (EDEN_NX2_TC_RECUR_MIB limits it to small images.)
    if (recent_evictions_used != 0 && plain(new_info) && request != ImageRequest::Other &&
        (TcRecurMib() == 0 || new_size <= TcRecurMib() << 20)) {
        const std::span recent{recent_evictions.data(), recent_evictions_used};
        const u64 shape = EvictionShape(new_info);
        if (std::ranges::any_of(recent, [&](const RecentEviction& entry) {
                return entry.cpu_addr == cpu_addr && entry.shape == shape;
            })) {
            new_image.flags |= ImageFlagBits::Recurring;
            ++images_recurring;
        }
    }
    bool alias_covers = false;
    if (TcStaleSkipFrames() != 0 && plain(new_info) && False(new_image.flags & no_stale_flags) &&
        VideoCore::Surface::DefaultBlockWidth(new_info.format) == 1 &&
        VideoCore::Surface::DefaultBlockHeight(new_info.format) == 1) {
        for (const auto& [aliased_id, alias_index] : join_alias_indices) {
            const ImageBase& source = slot_images[aliased_id];
            // The same format: a plain copy (a conversion may not be supported, and writes nothing).
            if (!source.IsSafeGpuCopy() || source.info.num_samples != new_info.num_samples ||
                source.info.format != new_info.format) {
                continue;
            }
            for (const ImageCopy& copy : new_image.aliased_images[alias_index].copies) {
                alias_covers |= copy.src_offset == Offset3D{} && copy.dst_offset == Offset3D{} &&
                                copy.extent.width >= new_info.size.width &&
                                copy.extent.height >= new_info.size.height;
            }
        }
    }
    if (alias_covers) {
        new_image.flags &= ~ImageFlagBits::CpuModified;
        TrackImage(new_image, new_image_id);
        runtime.TransitionImageLayout(new_image);
        ++alias_skips;
    } else if (stale_guest && False(new_image.flags & no_stale_flags)) {
        // Left CPU-modified: its first use zeroes it (RefreshContents; a render target's first
        // pass by its load op, ZeroPendingTargets). Tracked from now on, so a guest write
        // until then is seen (WriteMemory) and it is uploaded instead.
        new_image.flags |= ImageFlagBits::StaleGuest | ImageFlagBits::FirstUse;
        TrackImage(new_image, new_image_id);
        ++stale_skips;
        stale_skip_bytes += new_image.guest_size_bytes;
        if (request == ImageRequest::Texture) {
            // A sampled image the guest did not write: its texels are the GPU's, held by live
            // images that do not fit it. It reads zero, where an upload read what guest memory
            // held before those writes.
            ++stale_skip_textures;
        }
    } else {
        // TODO: Only upload what we need
        RefreshContents(new_image, new_image_id);
    }
    census_creating = false;

    if (can_rescale) {
        ScaleUp(new_image);
    } else {
        ScaleDown(new_image);
    }

    std::ranges::sort(join_copies_to_do, [this](const JoinCopy& lhs, const JoinCopy& rhs) {
        const ImageBase& lhs_image = slot_images[lhs.id];
        const ImageBase& rhs_image = slot_images[rhs.id];
        return lhs_image.modification_tick < rhs_image.modification_tick;
    });

    for (const ImageId aliased_id : join_bad_overlap_ids) {
        ImageBase& aliased = slot_images[aliased_id];
        aliased.overlapping_images.push_back(new_image_id);
        new_image.overlapping_images.push_back(aliased_id);
        if (aliased.info.resources.levels == 1 && aliased.info.block.depth == 0 &&
            aliased.overlapping_images.size() > 1) {
            aliased.flags |= ImageFlagBits::BadOverlap;
        }
        if (new_image.info.resources.levels == 1 && new_image.info.block.depth == 0 &&
            new_image.overlapping_images.size() > 1) {
            new_image.flags |= ImageFlagBits::BadOverlap;
        }
    }

    bool stale_copy_source = false;
    for (const auto& copy_object : join_copies_to_do) {
        Image& overlap = slot_images[copy_object.id];
        stale_copy_source |= GuestIsStale(overlap);
        if (copy_object.is_alias) {
            if (!overlap.IsSafeGpuCopy()) {
                continue;
            }
            if (overlap.info.num_samples != new_image.info.num_samples) {
                continue;
            }
            const auto alias_pointer = join_alias_indices.find(copy_object.id);
            if (alias_pointer == join_alias_indices.end()) {
                continue;
            }
            const AliasedImage& aliased = new_image.aliased_images[alias_pointer->second];
            CopyImage(new_image_id, aliased.id, aliased.copies);
            CohInheritStamp(new_image, overlap, aliased.copies, true); // EDEN_NX2_COH
            new_image.modification_tick = overlap.modification_tick;
            if (new_image.info.astc_opaque == overlap.info.astc_opaque) {
                // The GPU-written texels it now holds (IsSafeGpuCopy) stay downloadable if the
                // source goes first: a read-only bound alias is never marked modified.
                new_image.flags |= ImageFlagBits::GpuModified;
            }
            if (GuestIsStale(overlap)) {
                new_image.flags &= ~ImageFlagBits::GuestLoaded; // GPU data guest memory lacks
            }
            continue;
        }
        // (A FirstUse source was bound for writing but holds nothing yet: nothing to keep.)
        if (True(overlap.flags & ImageFlagBits::GpuModified) &&
            False(overlap.flags & ImageFlagBits::FirstUse)) {
            new_image.flags |= ImageFlagBits::GpuModified;
            if (GuestIsStale(overlap)) {
                new_image.flags &= ~ImageFlagBits::GuestLoaded; // GPU data guest memory lacks
            }
            const auto& resolution = Settings::values.resolution_info;
            const SubresourceBase base = new_image.TryFindBase(overlap.gpu_addr).value();
            const u32 up_scale = can_rescale ? resolution.up_scale : 1;
            const u32 down_shift = can_rescale ? resolution.down_shift : 0;
            auto copies =
                JoinShrinkCopies(new_image, new_info, overlap, base, up_scale, down_shift);
            Nx2Perf::BreakSite nx2_site{Nx2Perf::Counter::SiteTexJoinCopy};
            if (True(new_image.flags & ImageFlagBits::SparseLayers)) {
                std::vector<u32> layers;
                for (const auto& copy : copies) {
                    for (s32 layer = 0; layer < copy.dst_subresource.num_layers; ++layer) {
                        layers.push_back(static_cast<u32>(copy.dst_subresource.base_layer + layer));
                    }
                }
                PrepareSparseLayersWrite(new_image, layers);
            }
            if (overlap.info.num_samples != new_image.info.num_samples) {
                runtime.CopyImageMSAA(new_image, overlap, copies);
            } else {
                runtime.CopyImage(new_image, overlap, copies);
            }
            CohInheritStamp(new_image, overlap, copies, false); // EDEN_NX2_COH
            new_image.modification_tick = overlap.modification_tick;
        }
        if (True(overlap.flags & ImageFlagBits::Tracked)) {
            UntrackImage(overlap, copy_object.id);
        }
        UnregisterImage(copy_object.id);
        churn_reason = ChurnJoined;
        DeleteImage(copy_object.id);
    }
    if (alias_covers && !stale_copy_source) {
        // The copy that stood in for the upload brought what guest memory holds too (a source
        // loaded from it and only bound for writing since): no evidence that it is stale.
        new_image.flags |= ImageFlagBits::GuestLoaded;
    }

    RegisterImage(new_image_id);
    return new_image_id;
}

template <class P>
std::optional<typename TextureCache<P>::BlitImages> TextureCache<P>::GetBlitImages(
    const Tegra::Engines::Fermi2D::Surface& dst, const Tegra::Engines::Fermi2D::Surface& src,
    const Tegra::Engines::Fermi2D::Config& copy) {

    constexpr auto FIND_OPTIONS = RelaxedOptions::Samples;
    const GPUVAddr dst_addr = dst.Address();
    const GPUVAddr src_addr = src.Address();
    ImageInfo dst_info(dst);
    ImageInfo src_info(src);
    const bool can_be_depth_blit =
        dst_info.format == src_info.format && copy.filter == Tegra::Engines::Fermi2D::Filter::Point;
    ImageId dst_id;
    ImageId src_id;
    RelaxedOptions try_options = FIND_OPTIONS;
    if (can_be_depth_blit) {
        try_options |= RelaxedOptions::Format;
    }
    bool replaced_unwritten = false;
    do {
        has_deleted_images = false;
        // (An image trimmed for the memory profile serves sampling only: not found below.)
        ReplaceTrimmedAt(src_info, src_addr);
        ReplaceTrimmedAt(dst_info, dst_addr);
        src_id = FindImage(src_info, src_addr, try_options);
        dst_id = FindImage(dst_info, dst_addr, try_options);
        if (!replaced_unwritten && dst_id && ReplaceUnwrittenSparse(dst_id)) {
            replaced_unwritten = true;
            has_deleted_images = true;
            continue;
        }
        if (!copy.must_accelerate) {
            do {
                if (!src_id && !dst_id) {
                    return std::nullopt;
                }
                if (src_id && True(slot_images[src_id].flags & ImageFlagBits::GpuModified)) {
                    break;
                }
                if (dst_id && True(slot_images[dst_id].flags & ImageFlagBits::GpuModified)) {
                    break;
                }
                return std::nullopt;
            } while (false);
        }
        const ImageBase* const src_image = src_id ? &slot_images[src_id] : nullptr;
        if (src_image && src_image->info.num_samples > 1) {
            RelaxedOptions find_options{FIND_OPTIONS | RelaxedOptions::ForceBrokenViews};
            src_id = FindOrInsertImage(src_info, src_addr, find_options);
            dst_id = FindOrInsertImage(dst_info, dst_addr, find_options);
            if (has_deleted_images) {
                continue;
            }
            break;
        }
        if (can_be_depth_blit) {
            const ImageBase* const dst_image = dst_id ? &slot_images[dst_id] : nullptr;
            DeduceBlitImages(dst_info, src_info, dst_image, src_image);
            if (GetFormatType(dst_info.format) != GetFormatType(src_info.format)) {
                continue;
            }
        }
        if (!src_id) {
            src_id = InsertImage(src_info, src_addr, RelaxedOptions{});
        }
        if (!dst_id) {
            dst_id = InsertImage(dst_info, dst_addr, RelaxedOptions{});
        }
    } while (has_deleted_images);
    const ImageBase& src_image = slot_images[src_id];
    const ImageBase& dst_image = slot_images[dst_id];
    const bool native_bgr = runtime.HasNativeBgr();
    if (GetFormatType(dst_info.format) != GetFormatType(dst_image.info.format) ||
        GetFormatType(src_info.format) != GetFormatType(src_image.info.format) ||
        !VideoCore::Surface::IsViewCompatible(dst_info.format, dst_image.info.format, false,
                                              native_bgr) ||
        !VideoCore::Surface::IsViewCompatible(src_info.format, src_image.info.format, false,
                                              native_bgr)) {
        // Make sure the images match the expected format.
        do {
            has_deleted_images = false;
            src_id = FindOrInsertImage(src_info, src_addr, RelaxedOptions{});
            dst_id = FindOrInsertImage(dst_info, dst_addr, RelaxedOptions{});
        } while (has_deleted_images);
    }
    return {BlitImages{
        .dst_id = dst_id,
        .src_id = src_id,
        .dst_format = dst_info.format,
        .src_format = src_info.format,
    }};
}

template <class P>
ImageId TextureCache<P>::FindDMAImage(const ImageInfo& info, GPUVAddr gpu_addr) {
    const std::optional<DAddr> cpu_addr = ImageCpuAddress(gpu_addr, CalculateGuestSizeInBytes(info));
    if (!cpu_addr) {
        return ImageId{};
    }
    ImageId image_id{};
    boost::container::small_vector<ImageId, 8> image_ids;
    const auto lambda = [&](ImageId existing_image_id, ImageBase& existing_image) {
        if (True(existing_image.flags & ImageFlagBits::Remapped)) {
            return false;
        }
        if (info.type == ImageType::Linear || existing_image.info.type == ImageType::Linear)
            [[unlikely]] {
            const bool strict_size = True(existing_image.flags & ImageFlagBits::Strong);
            const ImageInfo& existing = existing_image.info;
            if (existing_image.gpu_addr == gpu_addr && existing.type == info.type &&
                existing.pitch == info.pitch &&
                IsPitchLinearSameSize(existing, info, strict_size) &&
                IsViewCompatible(existing.format, info.format, false, true)) {
                image_id = existing_image_id;
                image_ids.push_back(existing_image_id);
                return true;
            }
        } else if (IsSubCopy(info, existing_image, gpu_addr)) {
            if (True(existing_image.flags & ImageFlagBits::Unbacked)) {
                Nx2Diag::Note(Nx2Diag::Counter::UnbackedWrites, [&] {
                    return fmt::format("DMA copy at {:#x} into unbacked image {:#x}", gpu_addr,
                                       existing_image.gpu_addr);
                });
                static u32 logged{};
                if (logged++ < 64) {
                    LOG_INFO(HW_GPU, "DMA copy at {:#x} ({}x{}) into unbacked image {:#x}", gpu_addr,
                             info.size.width, info.size.height, existing_image.gpu_addr);
                }
            }
            image_id = existing_image_id;
            image_ids.push_back(existing_image_id);
            return true;
        }
        return false;
    };
    ForEachImageInRegion(*cpu_addr, CalculateGuestSizeInBytes(info), lambda);
    if (image_ids.size() <= 1) [[likely]] {
        return image_id;
    }
    auto image_ids_compare = [this](ImageId a, ImageId b) {
        auto& image_a = slot_images[a];
        auto& image_b = slot_images[b];
        return image_a.modification_tick < image_b.modification_tick;
    };
    return *std::ranges::max_element(image_ids, image_ids_compare);
}

template <class P>
std::pair<u32, u32> TextureCache<P>::PrepareDmaImage(ImageId dst_id, GPUVAddr base_addr,
                                                     bool mark_as_modified) {
    const auto& image = slot_images[dst_id];
    const auto base = image.TryFindBase(base_addr);
    PrepareImage(dst_id, mark_as_modified, false, base ? base->layer : 0, base ? 1 : -1);
    auto& new_image = slot_images[dst_id];
    lru_cache.Touch(new_image.lru_index, frame_tick);
    new_image.lru_stamp = static_cast<u32>(frame_tick); // LruStamp
    if (!base) {
        return std::make_pair(0U, 0U);
    }
    return std::make_pair(static_cast<u32>(base->level), static_cast<u32>(base->layer));
}

template <class P>
SamplerId TextureCache<P>::FindSampler(const TSCEntry& config, bool compute) {
    if (std::ranges::all_of(config.raw, [](u64 value) { return value == 0; })) {
        return NULL_SAMPLER_ID;
    }
    const auto [pair, is_new] = channel_state->samplers.try_emplace(config);
    if (is_new) {
        pair->second = slot_samplers.insert(runtime, config);
    }
    return pair->second;
}

template <class P>
void TextureCache<P>::NoteRecordedWrites(u32 slot_mask, bool storage_images) {
    // Supersession evidence only from an image of one level and layer: a write into a layered
    // or mipmapped one reaches one of them, and its guest range has gaps between them (layer
    // stride) where another image may live.
    const auto written = [this](ImageBase& image) {
        if (image.info.type == ImageType::e2D && image.info.resources.levels == 1 &&
            image.info.resources.layers == 1) {
            image.written_tick = image.modification_tick;
        }
        image.flags &= ~ImageFlagBits::GuestLoaded;
    };
    if (noted_writes_serial != render_targets_serial || noted_writes_tick != frame_tick) {
        noted_writes_serial = render_targets_serial;
        noted_writes_tick = frame_tick;
        noted_writes_mask = 0;
    }
    noted_writes_mask |= slot_mask;
    u32 bound = render_targets.depth_buffer_id ? 1U << NUM_RT : 0U;
    for (u32 slot = 0; slot < NUM_RT; ++slot) {
        bound |= render_targets.color_buffer_ids[slot] ? 1U << slot : 0U;
    }
    noted_writes_full = (bound & ~noted_writes_mask) == 0;
    for (; slot_mask != 0; slot_mask &= slot_mask - 1) {
        const u32 slot = static_cast<u32>(std::countr_zero(slot_mask));
        if (slot > NUM_RT) {
            break;
        }
        const ImageViewId view_id = slot < NUM_RT ? render_targets.color_buffer_ids[slot]
                                                  : render_targets.depth_buffer_id;
        if (!view_id || view_id == NULL_IMAGE_VIEW_ID) {
            continue;
        }
        const ImageViewBase& view = slot_image_views[view_id];
        if (view.IsBuffer()) {
            continue;
        }
        written(slot_images[view.image_id]);
    }
    if (storage_images) {
        for (const ImageId image_id : storage_writes_pending) {
            written(slot_images[image_id]);
        }
    }
    // (Without: what a draw that was not recorded left is not this clear's or blit's.)
    storage_writes_pending.clear();
}

template <class P>
void TextureCache<P>::NoteDrawn(u32 slot_mask) {
    // Draws in a row mostly write the same targets: stamped once per frame.
    if (frame_tick == noted_tick && (slot_mask & ~noted_mask) == 0 &&
        render_targets == noted_targets) {
        return;
    }
    if (frame_tick != noted_tick || render_targets != noted_targets) {
        noted_mask = 0;
    }
    noted_tick = frame_tick;
    noted_targets = render_targets;
    noted_mask |= slot_mask;
    for (; slot_mask != 0; slot_mask &= slot_mask - 1) {
        const u32 slot = static_cast<u32>(std::countr_zero(slot_mask));
        const ImageViewId view_id = slot < NUM_RT ? render_targets.color_buffer_ids[slot]
                                                  : render_targets.depth_buffer_id;
        if (!view_id || view_id == NULL_IMAGE_VIEW_ID) {
            continue;
        }
        const ImageViewBase& view = slot_image_views[view_id];
        ImageBase& image = slot_images[view.image_id];
        if (image.info.type == ImageType::e3D || view.range.base.layer != 0 ||
            view.range.extent.layers != image.info.resources.layers ||
            view.range.base.level < 0 || view.range.extent.levels < 1 ||
            view.range.base.level + view.range.extent.levels > 32) {
            continue;
        }
        const u32 levels =
            ((view.range.extent.levels >= 32 ? ~0U : (1U << view.range.extent.levels) - 1U))
            << view.range.base.level;
        StampDrawn(image, levels);
    }
}

template <class P>
void TextureCache<P>::StampDrawn(ImageBase& image, u32 levels) {
    if (image.drawn_levels_tick != frame_tick) {
        // Only the frame right before this one carries over.
        image.drawn_levels_prev =
            image.drawn_levels_tick + 1 == frame_tick ? image.drawn_levels_cur : 0U;
        image.drawn_levels_cur = 0;
        image.drawn_levels_tick = frame_tick;
    }
    image.drawn_levels_cur |= levels;
}

template <class P>
void TextureCache<P>::NoteSkipped(u32 slot_mask) {
    std::scoped_lock lock{mutex};
    for (; slot_mask != 0; slot_mask &= slot_mask - 1) {
        const u32 slot = static_cast<u32>(std::countr_zero(slot_mask));
        if (slot <= NUM_RT && skip_eval_images[slot]) {
            // Skipped only into level 0 of a target cleared this frame: the draw would have
            // written it, so it stays a target redrawn every frame.
            ImageBase& image = slot_images[skip_eval_images[slot]];
            image.skipped_tick = frame_tick;
            StampDrawn(image, 1U);
        }
    }
}

template <class P>
void TextureCache<P>::NoteCleared(u32 slot, u32 width, u32 height, u32 layers) {
    const ImageViewId view_id =
        slot < NUM_RT ? render_targets.color_buffer_ids[slot] : render_targets.depth_buffer_id;
    if (slot > NUM_RT || !view_id || view_id == NULL_IMAGE_VIEW_ID) {
        return;
    }
    const ImageViewBase& view = slot_image_views[view_id];
    ImageBase& image = slot_images[view.image_id];
    if (view.range.base.level == 0 && view.range.base.layer == 0 &&
        layers >= image.info.resources.layers && width >= view.size.width &&
        height >= view.size.height) {
        image.cleared_tick = frame_tick;
    }
}

template <class P>
u32 TextureCache<P>::TargetDrawnRejects(u32 index) {
    if (!maxwell3d || index > NUM_RT) {
        return DrawnNoView;
    }
    std::scoped_lock lock{mutex};
    const auto& regs = maxwell3d->regs;
    if (index < NUM_RT && index >= regs.rt_control.count) {
        return DrawnRtCount;
    }
    u32 rejects = 0;
    ImageId image_id{};
    s32 level = 0;
    const bool dirty = maxwell3d->dirty.flags[Dirty::RenderTargets];
    if (!dirty) {
        // Not dirty: UpdateRenderTargets keeps every bound view. A clip-width target may still
        // be given back by RtClipWidthPreCheck (wait).
        if (((rt_clip_hits >> index) & 1) != 0) {
            rejects |= DrawnClipHit;
        }
        const ImageViewId view_id = index < NUM_RT ? render_targets.color_buffer_ids[index]
                                                   : render_targets.depth_buffer_id;
        if (!view_id || view_id == NULL_IMAGE_VIEW_ID) {
            return rejects | DrawnNoView;
        }
        const ImageViewBase& view = slot_image_views[view_id];
        image_id = view.image_id;
        const ImageBase& image = slot_images[image_id];
        if (view.range.base.layer != 0 || view.range.extent.layers != image.info.resources.layers ||
            view.range.extent.levels != 1) {
            rejects |= DrawnPartialView;
        }
        level = view.range.base.level;
    } else {
        // Dirty: the target FindColorBuffer/FindDepthBuffer would take, looked up only, and
        // only when that is certain: no clip-width shape, an existing image at exactly this
        // address, format, size and layer count (what FindOrInsertImage returns as is), not an
        // unwritten sparse image (which the lookup replaces).
        GPUVAddr gpu_addr = 0;
        std::optional<ImageInfo> info;
        if (index < NUM_RT) {
            const auto& rt = regs.rt[index];
            if (rt.format == Tegra::RenderTargetFormat::NONE) {
                return rejects | DrawnNoView;
            }
            gpu_addr = rt.Address();
            info.emplace(rt, regs.anti_alias_samples_mode);
        } else {
            if (regs.zeta_enable == 0) {
                return rejects | DrawnNoView;
            }
            gpu_addr = regs.zeta.Address();
            info.emplace(regs.zeta, regs.zeta_size, regs.anti_alias_samples_mode);
        }
        if (gpu_addr == 0) {
            return rejects | DrawnNoView;
        }
        if (RtClipWidthInfo(*info, gpu_addr, false)) {
            rejects |= DrawnDirtyClipShape;
        }
        ReplaceTrimmedAt(*info, gpu_addr); // (not found below, as for a render target)
        image_id = FindImage(*info, gpu_addr, RelaxedOptions{});
        if (!image_id) {
            return rejects | DrawnDirtyNotFound;
        }
        const ImageBase& image = slot_images[image_id];
        if (image.gpu_addr != gpu_addr || image.info.type != info->type ||
            image.info.format != info->format || image.info.size.width != info->size.width ||
            image.info.size.height != info->size.height ||
            image.info.size.depth != info->size.depth ||
            image.info.resources.layers != info->resources.layers ||
            True(image.flags & ImageFlagBits::UnwrittenSparse)) {
            rejects |= DrawnDirtyNotExact;
        }
        level = 0;
    }
    const ImageBase& image = slot_images[image_id];
    if (image.info.type == ImageType::e3D || level < 0 || level >= 32) {
        return rejects | Drawn3DLevel;
    }
    skip_eval_images[index] = image_id;
    // The guest read it back (GetFlushArea, or a DMA copy into a buffer): its contents are
    // guest-visible, wait.
    if (image.info.forced_flushed || image.info.dma_downloaded) {
        rejects |= DrawnGuestRead;
    }
    if (image.cleared_tick != frame_tick || level != 0) {
        rejects |= DrawnNotCleared;
    }
    // Written by a draw in the previous frame (frame_tick - 1).
    const u32 previous = image.drawn_levels_tick == frame_tick       ? image.drawn_levels_prev
                         : image.drawn_levels_tick + 1 == frame_tick ? image.drawn_levels_cur
                                                                     : 0U;
    if (((previous >> level) & 1) == 0) {
        rejects |= dirty ? DrawnNoHistoryDirty : DrawnNoHistoryClean;
    }
    return rejects;
}

template <class P>
ImageViewId TextureCache<P>::FindColorBuffer(size_t index) {
    const auto& regs = maxwell3d->regs;
    rt_clip_hits &= ~(1U << index);
    if (index >= regs.rt_control.count) {
        return ImageViewId{};
    }
    const auto& rt = regs.rt[index];
    const GPUVAddr gpu_addr = rt.Address();
    if (gpu_addr == 0) {
        return ImageViewId{};
    }
    if (rt.format == Tegra::RenderTargetFormat::NONE) {
        return ImageViewId{};
    }
    const ImageInfo info(regs.rt[index], regs.anti_alias_samples_mode);
    static const bool census = GpuCensus::On();
    if (census) [[unlikely]] {
        CensusRtClip(info, gpu_addr, false);
    }
    if (const std::optional<ImageInfo> clip_info = RtClipWidthInfo(info, gpu_addr)) {
        if (const ImageViewId view = FindRenderTargetView(*clip_info, gpu_addr);
            view && view != NULL_IMAGE_VIEW_ID && RtClipWidthLayoutMatches(view, info, gpu_addr)) {
            rt_clip_hits |= 1U << index;
            return view;
        }
    }
    return FindRenderTargetView(info, gpu_addr);
}

template <class P>
ImageViewId TextureCache<P>::FindDepthBuffer() {
    const auto& regs = maxwell3d->regs;
    rt_clip_hits &= ~(1U << NUM_RT);
    if (!regs.zeta_enable) {
        return ImageViewId{};
    }
    const GPUVAddr gpu_addr = regs.zeta.Address();
    if (gpu_addr == 0) {
        return ImageViewId{};
    }
    const ImageInfo info(regs.zeta, regs.zeta_size, regs.anti_alias_samples_mode);
    static const bool census = GpuCensus::On();
    if (census) [[unlikely]] {
        CensusRtClip(info, gpu_addr, true);
    }
    if (const std::optional<ImageInfo> clip_info = RtClipWidthInfo(info, gpu_addr)) {
        if (const ImageViewId view = FindRenderTargetView(*clip_info, gpu_addr);
            view && view != NULL_IMAGE_VIEW_ID && RtClipWidthLayoutMatches(view, info, gpu_addr)) {
            rt_clip_hits |= 1U << NUM_RT;
            return view;
        }
    }
    return FindRenderTargetView(info, gpu_addr);
}

template <class P>
std::optional<ImageInfo> TextureCache<P>::RtClipWidthInfo(const ImageInfo& info,
                                                          GPUVAddr gpu_addr, bool count) {
    const auto& clip = maxwell3d->regs.surface_clip;
    if (u32{clip.width} >= info.size.width || rt_clip_blocked) {
        return std::nullopt; // not narrower (most lookups), or this framebuffer gave it back
    }
    using Counter = Nx2Perf::Counter;
    const auto skip = [count](Counter counter) {
        if (count) {
            Nx2Perf::Add(counter);
        }
        return std::nullopt;
    };
    if (info.type != ImageType::e2D || info.num_samples != 1 ||
        Settings::values.resolution_info.active) {
        return skip(Counter::RtClipWidthSkipOther);
    }
    if (clip.x != 0 || clip.y != 0) {
        return skip(Counter::RtClipWidthSkipOffset);
    }
    if (u32{clip.height} != info.size.height) {
        return skip(Counter::RtClipWidthSkipHeight);
    }
    // Block-linear rows are whole blocks of 64-byte GOBs (block.width: log2 GOBs per block).
    const u32 bytes_per_pixel = VideoCore::Surface::BytesPerBlock(info.format);
    const u32 row_align = 64U << info.block.width;
    if (bytes_per_pixel == 0 ||
        info.size.width !=
            Common::AlignUp(u32{clip.width} * bytes_per_pixel, row_align) / bytes_per_pixel) {
        return skip(Counter::RtClipWidthSkipPad);
    }
    if (!rt_clip_feedback_blocked.empty() &&
        RtClipIsBlocked(RtClipBlocked{gpu_memory->GetID(), gpu_addr, info.format,
                                      info.size.width, info.size.height, u32{clip.width}}))
        [[unlikely]] {
        return skip(Counter::RtClipWidthSkipFeedback); // an overlap draw gave it back
    }
    ImageInfo clip_info = info;
    clip_info.size.width = clip.width;
    // Only an image, or level, of exactly that shape there (FindImage's strict size): none is
    // made for it.
    if (!FindImage(clip_info, gpu_addr, RelaxedOptions{})) {
        return skip(Counter::RtClipWidthSkipNone);
    }
    if (count) {
        Nx2Perf::Add(Counter::RtClipWidthHits);
    }
    return clip_info;
}

template <class P>
bool TextureCache<P>::RtClipWidthLayoutFits(const ImageBase& image, const ImageInfo& info,
                                            GPUVAddr gpu_addr) const {
    // FindImage's strict lookup compares sizes, not block sizes: the image or level found must
    // lay its texels out in guest memory as the target does (the same helper on both sides).
    const std::optional<SubresourceBase> base = image.TryFindBase(gpu_addr);
    return base &&
           MipBlockSize(image.info, static_cast<u32>(base->level)) == MipBlockSize(info, 0) &&
           image.info.tile_width_spacing == info.tile_width_spacing &&
           image.info.num_samples == info.num_samples;
}

template <class P>
bool TextureCache<P>::RtClipWidthLayoutMatches(ImageViewId view, const ImageInfo& info,
                                               GPUVAddr gpu_addr) {
    Image& image = slot_images[slot_image_views[view].image_id];
    if (!RtClipWidthLayoutFits(image, info, gpu_addr)) {
        Nx2Perf::Add(Nx2Perf::Counter::RtClipWidthSkipLayout);
        return false;
    }
    // For rt_clip_width_sync_t_to_p (SynchronizeAliases).
    image.flags |= ImageFlagBits::RtClipWidth;
    return true;
}

template <class P>
bool TextureCache<P>::RtClipWidthShrinks() {
    // The only guard for writes to the clip registers alone: those mark Dirty::RenderTargets,
    // not the color or zeta flags, so a target taken at an older, narrower clip stays bound (no
    // new lookup); a clip wider than it now is caught here.
    // The render area is the surface clip bounded by every attachment's extent (the framebuffer
    // takes the smallest). With their register shapes the clip-width targets are at least the
    // clip, so without them it is the clip bounded by the other attachments: a clip-width target
    // smaller than that would shrink it for all of them.
    const auto& clip = maxwell3d->regs.surface_clip;
    u32 width = clip.width;
    u32 height = clip.height;
    const auto extent = [&](ImageViewId id) -> const Extent3D* {
        if (!id || id == NULL_IMAGE_VIEW_ID) {
            return nullptr;
        }
        return &slot_image_views[id].size;
    };
    for (size_t index = 0; index <= NUM_RT; ++index) {
        const ImageViewId id = index < NUM_RT ? render_targets.color_buffer_ids[index]
                                              : render_targets.depth_buffer_id;
        if (const Extent3D* size = extent(id); size && ((rt_clip_hits >> index) & 1) == 0) {
            width = (std::min)(width, size->width);
            height = (std::min)(height, size->height);
        }
    }
    for (size_t index = 0; index <= NUM_RT; ++index) {
        const ImageViewId id = index < NUM_RT ? render_targets.color_buffer_ids[index]
                                              : render_targets.depth_buffer_id;
        if (const Extent3D* size = extent(id);
            size && ((rt_clip_hits >> index) & 1) != 0 &&
            (size->width < width || size->height < height)) {
            return true;
        }
    }
    return false;
}

template <class P>
void TextureCache<P>::CensusRtClip(const ImageInfo& info, GPUVAddr gpu_addr, bool depth) {
    // The render target's shape takes its width from the register (ImageInfo), its render area
    // from surface_clip: is the clip the true width a narrower image there was made with?
    if (info.type == ImageType::Linear) {
        return;
    }
    const size_t size = CalculateGuestSizeInBytes(info);
    const std::optional<DAddr> cpu_addr = ImageCpuAddress(gpu_addr, size);
    if (!cpu_addr) {
        return;
    }
    const auto& clip = maxwell3d->regs.surface_clip;
    std::optional<GpuCensus::RtClip> widest;
    ForEachImageInRegion(*cpu_addr, size, [&](ImageId, Image& existing) {
        if (True(existing.flags & ImageFlagBits::Remapped)) {
            return;
        }
        u32 level = 0;
        if (existing.gpu_addr != gpu_addr) {
            const std::optional<SubresourceBase> base = existing.TryFindBase(gpu_addr);
            if (!base) {
                return;
            }
            level = static_cast<u32>(base->level);
        }
        const u32 width = (std::max)(existing.info.size.width >> level, 1U);
        const u32 height = (std::max)(existing.info.size.height >> level, 1U);
        if (width >= info.size.width || (widest && width <= widest->existing_width)) {
            return;
        }
        widest = GpuCensus::RtClip{
            .reg_width = info.size.width,
            .reg_height = info.size.height,
            .clip_width = u32{clip.width},
            .clip_height = clip.height,
            .existing_width = width,
            .existing_height = height,
            .existing_level = level,
            .existing_format = static_cast<u32>(existing.info.format),
            .depth = depth,
        };
    });
    if (!widest) {
        return;
    }
    // Block-linear rows are whole blocks of 64-byte GOBs (block.width: log2 GOBs per block).
    const u32 bytes_per_pixel = VideoCore::Surface::BytesPerBlock(info.format);
    const u32 row_align = 64U << info.block.width;
    widest->reg_is_pad =
        bytes_per_pixel != 0 &&
        info.size.width ==
            Common::AlignUp(u32{clip.width} * bytes_per_pixel, row_align) / bytes_per_pixel;
    GpuCensus::NoteRtClip(*widest);
}

template <class P>
ImageViewId TextureCache<P>::FindRenderTargetView(const ImageInfo& info, GPUVAddr gpu_addr) {
    static const bool census_use = GpuCensus::On();
    const auto request_use = static_cast<u8>(
        VideoCore::Surface::GetFormatType(info.format) == VideoCore::Surface::SurfaceType::ColorTexture
            ? GpuCensus::ImageUse::Color
            : GpuCensus::ImageUse::Depth);
    if (census_use) [[unlikely]] {
        census_request_use = request_use;
    }
    ImageId image_id{};
    bool delete_state = has_deleted_images;
    bool replaced_unwritten = false;
    do {
        has_deleted_images = false;
        // (An image trimmed for the memory profile serves sampling only: not found below, so a
        // whole one is made. An unconditional out-of-line call: this function is profiled.)
        ReplaceTrimmedAt(info, gpu_addr);
        image_id = FindOrInsertImage(info, gpu_addr, RelaxedOptions{},
                                     request_use == static_cast<u8>(GpuCensus::ImageUse::Color)
                                         ? ImageRequest::ColorTarget
                                         : ImageRequest::DepthTarget);
        if (!replaced_unwritten && image_id && ReplaceUnwrittenSparse(image_id)) {
            replaced_unwritten = true;
            has_deleted_images = true;
        }
        delete_state |= has_deleted_images;
    } while (has_deleted_images);
    has_deleted_images = delete_state;
    census_request_use = 0;
    if (!image_id) {
        return NULL_IMAGE_VIEW_ID;
    }
    Image& image = slot_images[image_id];
    if (census_use) [[unlikely]] {
        image.census_use = request_use;
    }
    const ImageViewType view_type = RenderTargetImageViewType(info);
    static const bool trace_native_image = std::getenv("EDEN_NX2_IMAGE_TRACE") != nullptr;
    if (trace_native_image && info.size.width >= 1280 && info.size.height >= 720) {
        static std::vector<std::pair<GPUVAddr, DAddr>> traced;
        const std::pair<GPUVAddr, DAddr> key{gpu_addr, image.cpu_addr};
        if (traced.size() < 64 && std::ranges::find(traced, key) == traced.end()) {
            traced.push_back(key);
            LOG_INFO(HW_GPU, "Native render target view: channel={} requested_gpu={:#x} "
                     "cached_gpu={:#x} physical={:#x} backing={:#x} requested={}x{} cached={}x{} format={} "
                     "block_height={} native_tiling={}", current_channel_id, gpu_addr,
                     image.gpu_addr, image.cpu_addr,
                     device_memory.GetPhysicalRawAddressFromDAddr(image.cpu_addr),
                     info.size.width, info.size.height,
                     image.info.size.width, image.info.size.height, info.format,
                     info.block.height, info.native_tiling);
        }
    }
    SubresourceBase base;
    if (image.info.type == ImageType::Linear) {
        base = SubresourceBase{.level = 0, .layer = 0};
    } else {
        base = image.TryFindBase(gpu_addr).value();
    }
    const s32 layers = image.info.type == ImageType::e3D ? info.size.depth : info.resources.layers;
    if (True(image.flags & ImageFlagBits::Unbacked)) {
        Nx2Diag::Note(Nx2Diag::Counter::UnbackedWrites, [&] {
            return fmt::format("render target at {:#x} in unbacked image {:#x}", gpu_addr,
                               image.gpu_addr);
        });
        static u32 logged{};
        if (logged++ < 64) {
            LOG_INFO(HW_GPU, "Render target in unbacked image {:#x} at {:#x}: {}x{} level {} layer {}",
                     image.gpu_addr, gpu_addr, info.size.width, info.size.height, base.level, base.layer);
        }
    }
    const SubresourceRange range{
        .base = base,
        .extent = {.levels = 1, .layers = layers},
    };
    return FindOrEmplaceImageView(image_id, ImageViewInfo(view_type, info.format, range));
}

template <class P>
template <typename Func>
void TextureCache<P>::ForEachImageInRegion(DAddr cpu_addr, size_t size, Func&& func) {
    using FuncReturn = typename std::invoke_result<Func, ImageId, Image&>::type;
    constexpr bool BOOL_BREAK = std::is_same_v<FuncReturn, bool>;
    boost::container::small_vector<ImageId, 32> images;
    boost::container::small_vector<ImageMapId, 32> maps;
    ForEachCPUPage(cpu_addr, size, [this, &images, &maps, cpu_addr, size, func](u64 page) {
        const auto it = page_table.find(page);
        if (it == page_table.end()) {
            if constexpr (BOOL_BREAK) {
                return false;
            } else {
                return;
            }
        }
        for (const ImageMapId map_id : it->second) {
            ImageMapView& map = slot_map_views[map_id];
            if (map.picked) {
                continue;
            }
            if (!map.Overlaps(cpu_addr, size)) {
                continue;
            }
            map.picked = true;
            maps.push_back(map_id);
            Image& image = slot_images[map.image_id];
            if (True(image.flags & ImageFlagBits::Picked)) {
                continue;
            }
            image.flags |= ImageFlagBits::Picked;
            images.push_back(map.image_id);
            if constexpr (BOOL_BREAK) {
                if (func(map.image_id, image)) {
                    return true;
                }
            } else {
                func(map.image_id, image);
            }
        }
        if constexpr (BOOL_BREAK) {
            return false;
        }
    });
    for (const ImageId image_id : images) {
        slot_images[image_id].flags &= ~ImageFlagBits::Picked;
    }
    for (const ImageMapId map_id : maps) {
        slot_map_views[map_id].picked = false;
    }
}

template <class P>
template <typename Func>
void TextureCache<P>::ForEachImageInRegionGPU(size_t as_id, GPUVAddr gpu_addr, size_t size,
                                              Func&& func) {
    using FuncReturn = typename std::invoke_result<Func, ImageId, Image&>::type;
    constexpr bool BOOL_BREAK = std::is_same_v<FuncReturn, bool>;
    boost::container::small_vector<ImageId, 8> images;
    auto storage_id = getStorageID(as_id);
    if (!storage_id) {
        return;
    }
    auto& gpu_page_table = gpu_page_table_storage[*storage_id * 2];
    ForEachGPUPage(gpu_addr, size,
                   [this, &gpu_page_table, &images, gpu_addr, size, func](u64 page) {
                       const auto it = gpu_page_table.find(page);
                       if (it == gpu_page_table.end()) {
                           if constexpr (BOOL_BREAK) {
                               return false;
                           } else {
                               return;
                           }
                       }
                       for (const ImageId image_id : it->second) {
                           Image& image = slot_images[image_id];
                           if (True(image.flags & ImageFlagBits::Picked)) {
                               continue;
                           }
                           if (!image.OverlapsGPU(gpu_addr, size)) {
                               continue;
                           }
                           image.flags |= ImageFlagBits::Picked;
                           images.push_back(image_id);
                           if constexpr (BOOL_BREAK) {
                               if (func(image_id, image)) {
                                   return true;
                               }
                           } else {
                               func(image_id, image);
                           }
                       }
                       if constexpr (BOOL_BREAK) {
                           return false;
                       }
                   });
    for (const ImageId image_id : images) {
        slot_images[image_id].flags &= ~ImageFlagBits::Picked;
    }
}

template <class P>
template <typename Func>
void TextureCache<P>::ForEachSparseImageInRegion(size_t as_id, GPUVAddr gpu_addr, size_t size,
                                                 Func&& func) {
    using FuncReturn = typename std::invoke_result<Func, ImageId, Image&>::type;
    constexpr bool BOOL_BREAK = std::is_same_v<FuncReturn, bool>;
    boost::container::small_vector<ImageId, 8> images;
    auto storage_id = getStorageID(as_id);
    if (!storage_id) {
        return;
    }
    auto& sparse_page_table = gpu_page_table_storage[*storage_id * 2 + 1];
    ForEachGPUPage(gpu_addr, size,
                   [this, &sparse_page_table, &images, gpu_addr, size, func](u64 page) {
                       const auto it = sparse_page_table.find(page);
                       if (it == sparse_page_table.end()) {
                           if constexpr (BOOL_BREAK) {
                               return false;
                           } else {
                               return;
                           }
                       }
                       for (const ImageId image_id : it->second) {
                           Image& image = slot_images[image_id];
                           if (True(image.flags & ImageFlagBits::Picked)) {
                               continue;
                           }
                           if (!image.OverlapsGPU(gpu_addr, size)) {
                               continue;
                           }
                           image.flags |= ImageFlagBits::Picked;
                           images.push_back(image_id);
                           if constexpr (BOOL_BREAK) {
                               if (func(image_id, image)) {
                                   return true;
                               }
                           } else {
                               func(image_id, image);
                           }
                       }
                       if constexpr (BOOL_BREAK) {
                           return false;
                       }
                   });
    for (const ImageId image_id : images) {
        slot_images[image_id].flags &= ~ImageFlagBits::Picked;
    }
}

template <class P>
template <typename Func>
void TextureCache<P>::ForEachSparseSegment(ImageBase& image, Func&& func) {
    using FuncReturn = typename std::invoke_result<Func, GPUVAddr, DAddr, size_t>::type;
    constexpr bool RETURNS_BOOL = std::is_same_v<FuncReturn, bool>;
    const auto segments = gpu_memory->GetSubmappedRange(image.gpu_addr, image.guest_size_bytes);
    for (const auto& [gpu_addr, size] : segments) {
        const std::optional<DAddr> cpu_addr = gpu_memory->GpuToCpuAddress(gpu_addr);
        if (!cpu_addr) {
            // A segment unmapped since the list was made (a sparse tile, nx2:gpu 216).
            static std::atomic<u32> logged{};
            if (logged.fetch_add(1, std::memory_order_relaxed) < 8) {
                LOG_WARNING(HW_GPU,
                            "Skipping sparse texture segment {:#x}+{:#x}: no device address",
                            gpu_addr, size);
            }
            continue;
        }
        if constexpr (RETURNS_BOOL) {
            if (func(gpu_addr, *cpu_addr, size)) {
                break;
            }
        } else {
            func(gpu_addr, *cpu_addr, size);
        }
    }
}

template <class P>
ImageViewId TextureCache<P>::FindOrEmplaceImageView(ImageId image_id, const ImageViewInfo& info) {
    Image& image = slot_images[image_id];
    if (const ImageViewId image_view_id = image.FindView(info); image_view_id) {
        return image_view_id;
    }
    if (True(image.flags & ImageFlagBits::Unbacked) &&
        False(image.flags & ImageFlagBits::SparseLayers)) {
        // How the game uses an image too large to back (e.g. a sparse virtual texture).
        const bool written = !Tegra::Nx2SparseUnwritten(image.gpu_addr, image.guest_size_bytes);
        ++unbacked_views;
        unbacked_written_views += written ? 1 : 0;
        LOG_INFO(HW_GPU,
                 "View of unbacked image {:#x}: type {} format {} levels {}+{} layers {}+{}{}",
                 image.gpu_addr, static_cast<u32>(info.type), static_cast<u32>(info.format),
                 info.range.base.level, info.range.extent.levels, info.range.base.layer,
                 info.range.extent.layers, written ? " (WRITTEN DATA)" : "");
    }
    const ImageViewId image_view_id = slot_image_views.insert(runtime, info, image_id, image, slot_images);
    image.InsertView(info, image_view_id);
    return image_view_id;
}

template <class P>
void TextureCache<P>::RegisterImage(ImageId image_id) {
    ImageBase& image = slot_images[image_id];
    ASSERT_MSG(False(image.flags & ImageFlagBits::Registered),
               "Trying to register an already registered image");
    image.flags |= ImageFlagBits::Registered;
    image.channel = current_channel_id;
    image.address_space = current_address_space;
    total_used_memory += ImageMemoryBytes(slot_images[image_id]);
    image.lru_index = lru_cache.Insert(image_id, frame_tick);
    image.lru_stamp = static_cast<u32>(frame_tick); // LruStamp

    ForEachGPUPage(image.gpu_addr, image.guest_size_bytes, [this, image_id](u64 page) {
        (*channel_state->gpu_page_table)[page].push_back(image_id);
    });
    CohImageBorn(image_id); // EDEN_NX2_COH_CENSUS
    if (False(image.flags & ImageFlagBits::Sparse)) {
        auto map_id =
            slot_map_views.insert(image.gpu_addr, image.cpu_addr, image.guest_size_bytes, image_id);
        ForEachCPUPage(image.cpu_addr, image.guest_size_bytes,
                       [this, map_id](u64 page) { page_table[page].push_back(map_id); });
        inval_image_pages.Mark(image.cpu_addr, image.guest_size_bytes);
        image.map_view_id = map_id;
        return;
    }
    boost::container::small_vector<ImageViewId, 16> sparse_maps;
    ForEachSparseSegment(
        image, [this, image_id, &sparse_maps](GPUVAddr gpu_addr, DAddr cpu_addr, size_t size) {
            auto map_id = slot_map_views.insert(gpu_addr, cpu_addr, size, image_id);
            ForEachCPUPage(cpu_addr, size,
                           [this, map_id](u64 page) { page_table[page].push_back(map_id); });
            inval_image_pages.Mark(cpu_addr, size);
            sparse_maps.push_back(map_id);
        });
    sparse_views.emplace(image_id, std::move(sparse_maps));
    ForEachGPUPage(image.gpu_addr, image.guest_size_bytes, [this, image_id](u64 page) {
        (*channel_state->sparse_page_table)[page].push_back(image_id);
    });
}

template <class P>
void TextureCache<P>::CohCaptureDiscard(Image& image) {
    const u64 handle = reinterpret_cast<u64>(image.Handle());
    if constexpr (IMPLEMENTS_ASYNC_DOWNLOADS) {
        if (CohDir::settle && CohCensus::on &&
            Common::Nx2Direct::t_reader_mode == Common::Nx2Direct::ReaderMode::Recorder &&
            image.unswizzled_size_bytes && False(image.flags & ImageFlagBits::TrimmedLevels)) {
            if (auto sample = CohDir::SampleDiscard(handle, image.cpu_addr,
                                                    image.cpu_addr + image.guest_size_bytes)) {
                // Do not wait for the next present: teardown may unmap this guest range
                // first. SampleDiscard installed the pending value and released its lock.
                CohDir::TraceNow();
                // The image still exists here. Retain the discarded GPU value via a
                // deferred staging allocation, never by sampling its stale guest bytes.
                using Diagnostic = typename BufferDownload::Diagnostic;
                BufferDownload witness{image.gpu_addr, image.unswizzled_size_bytes};
                witness.discarded = std::make_unique<Diagnostic>(Diagnostic{
                    image.info, gpu_memory->UsesNativeTiling() && !image.info.maxwell_order,
                    std::move(sample)});
                auto map = runtime.DownloadStagingBuffer(image.unswizzled_size_bytes, true);
                image.DownloadMemory(map, FullDownloadCopies(image.info));
                const auto slot = slot_buffer_downloads.insert(std::move(witness));
                uncommitted_downloads.push_back({false, uncommitted_async_buffers.size(), slot});
                uncommitted_async_buffers.emplace_back(map);
            }
        }
    }
}

template <class P>
void TextureCache<P>::UnregisterImage(ImageId image_id) {
    Image& image = slot_images[image_id];
    ASSERT_MSG(True(image.flags & ImageFlagBits::Registered),
               "Trying to unregister an already registered image");
    if (!CohDir::settle || (!image.coh_open_download && !image.coh_download_batches)) {
        const u64 handle = reinterpret_cast<u64>(image.Handle());
        image.coh_slot = nullptr;
        CohDir::ProdImageDead(handle);
        CohCensus::ImageDead(handle);
        CohCaptureDiscard(image);
    }
    image.flags &= ~ImageFlagBits::Registered;
    image.flags &= ~ImageFlagBits::BadOverlap;
    lru_cache.Free(image.lru_index);
    // The tables of the address space it was registered in: another one may be bound by now
    // (the collector and CPU-side invalidations reach images of every address space).
    TextureCacheGPUMap* gpu_page_table = channel_state != nullptr ? channel_state->gpu_page_table : nullptr;
    TextureCacheGPUMap* sparse_page_table =
        channel_state != nullptr ? channel_state->sparse_page_table : nullptr;
    if (channel_state == nullptr || image.address_space != current_address_space) {
        const std::optional<size_t> storage_id = getStorageID(image.address_space);
        ASSERT(storage_id);
        gpu_page_table = &gpu_page_table_storage[*storage_id * 2];
        sparse_page_table = &gpu_page_table_storage[*storage_id * 2 + 1];
        Tegra::UpCensus::Add(Tegra::UpCensus::C::UnregisterOtherSpace);
    }
    const auto& clear_page_table =
        [image_id](u64 page, ::Common::unordered_map<u64, std::vector<ImageId>, Common::IdentityHash<u64>>& selected_page_table) {
            const auto page_it = selected_page_table.find(page);
            if (page_it == selected_page_table.end()) {
                ASSERT_MSG(false, "Unregistering unregistered page={:#x}", page << YUZU_PAGEBITS);
                return;
            }
            std::vector<ImageId>& image_ids = page_it->second;
            const auto vector_it = std::ranges::find(image_ids, image_id);
            if (vector_it == image_ids.end()) {
                ASSERT_MSG(false, "Unregistering unregistered image in page={:#x}",
                           page << YUZU_PAGEBITS);
                return;
            }
            image_ids.erase(vector_it);
        };
    ForEachGPUPage(image.gpu_addr, image.guest_size_bytes,
                   [&clear_page_table, gpu_page_table](u64 page) {
                       clear_page_table(page, *gpu_page_table);
                   });
    if (False(image.flags & ImageFlagBits::Sparse)) {
        const auto map_id = image.map_view_id;
        ForEachCPUPage(image.cpu_addr, image.guest_size_bytes, [this, map_id](u64 page) {
            const auto page_it = page_table.find(page);
            if (page_it == page_table.end()) {
                ASSERT_MSG(false, "Unregistering unregistered page={:#x}", page << YUZU_PAGEBITS);
                return;
            }
            std::vector<ImageMapId>& image_map_ids = page_it->second;
            const auto vector_it = std::ranges::find(image_map_ids, map_id);
            if (vector_it == image_map_ids.end()) {
                ASSERT_MSG(false, "Unregistering unregistered image in page={:#x}",
                           page << YUZU_PAGEBITS);
                return;
            }
            image_map_ids.erase(vector_it);
        });
        slot_map_views.erase(map_id);
        InvalSkipUnmarkImagePages(image.cpu_addr, image.guest_size_bytes);
        return;
    }
    ForEachGPUPage(image.gpu_addr, image.guest_size_bytes,
                   [&clear_page_table, sparse_page_table](u64 page) {
                       clear_page_table(page, *sparse_page_table);
                   });
    auto it = sparse_views.find(image_id);
    ASSERT(it != sparse_views.end());
    auto& sparse_maps = it->second;
    for (auto& map_view_id : sparse_maps) {
        const auto& map_range = slot_map_views[map_view_id];
        const DAddr cpu_addr = map_range.cpu_addr;
        const std::size_t size = map_range.size;
        ForEachCPUPage(cpu_addr, size, [this, image_id](u64 page) {
            const auto page_it = page_table.find(page);
            if (page_it == page_table.end()) {
                ASSERT_MSG(false, "Unregistering unregistered page={:#x}", page << YUZU_PAGEBITS);
                return;
            }
            std::vector<ImageMapId>& image_map_ids = page_it->second;
            auto vector_it = image_map_ids.begin();
            while (vector_it != image_map_ids.end()) {
                ImageMapView& map = slot_map_views[*vector_it];
                if (map.image_id != image_id) {
                    vector_it++;
                    continue;
                }
                if (!map.picked) {
                    map.picked = true;
                }
                vector_it = image_map_ids.erase(vector_it);
            }
        });
        slot_map_views.erase(map_view_id);
        InvalSkipUnmarkImagePages(cpu_addr, size);
    }
    sparse_views.erase(it);
}

template <class P>
void TextureCache<P>::InvalSkipUnmarkImagePages(DAddr addr, size_t size) {
    constexpr u64 page_size = InvalSkip::PageFlags::PAGE_SIZE;
    inval_image_pages.Unmark(addr, size, [this](u64 page_addr) {
        const auto it = page_table.find(page_addr >> YUZU_PAGEBITS);
        if (it == page_table.end()) {
            return false;
        }
        return std::ranges::any_of(it->second, [&](ImageMapId map_id) {
            return slot_map_views[map_id].Overlaps(page_addr, page_size);
        });
    });
}

template <class P>
void TextureCache<P>::TrackImage(ImageBase& image, ImageId image_id) {
    ASSERT(False(image.flags & ImageFlagBits::Tracked));
    image.flags |= ImageFlagBits::Tracked;
    if (False(image.flags & ImageFlagBits::Sparse)) {
        if (image.cpu_addr < ~(1ULL << 40)) {
            device_memory.UpdatePagesCachedCount(image.cpu_addr, image.guest_size_bytes, 1);
        }
        return;
    }
    if (True(image.flags & ImageFlagBits::Registered)) {
        auto it = sparse_views.find(image_id);
        ASSERT(it != sparse_views.end());
        auto& sparse_maps = it->second;
        for (auto& map_view_id : sparse_maps) {
            const auto& map = slot_map_views[map_view_id];
            const DAddr cpu_addr = map.cpu_addr;
            const std::size_t size = map.size;
            device_memory.UpdatePagesCachedCount(cpu_addr, size, 1);
        }
        return;
    }
    ForEachSparseSegment(image,
                         [this]([[maybe_unused]] GPUVAddr gpu_addr, DAddr cpu_addr, size_t size) {
                             device_memory.UpdatePagesCachedCount(cpu_addr, size, 1);
                         });
}

template <class P>
bool TextureCache<P>::MarkPartialWrite(ImageBase& image, DAddr cpu_addr, size_t size) {
    // Games stream small updates into very large textures (lookup tables, virtual texture pages)
    // every frame; re-uploading the whole image for each costs hundreds of milliseconds.
    constexpr size_t min_size = 16_MiB;
    constexpr ImageFlagBits excluded = ImageFlagBits::Sparse | ImageFlagBits::Converted |
                                       ImageFlagBits::AcceleratedUpload | ImageFlagBits::Unbacked |
                                       ImageFlagBits::TrimmedLevels | ImageFlagBits::AsynchronousDecode;
    if (False(image.flags & ImageFlagBits::Tracked) || True(image.flags & excluded) ||
        image.info.type != ImageType::e2D || image.guest_size_bytes < min_size ||
        image.cpu_addr >= ~(1ULL << 40) ||
        (True(image.flags & ImageFlagBits::CpuModified) && image.partial_dirty_pages.empty() &&
         image.partial_remapped.empty())) {
        return false;
    }
    const DAddr image_begin = image.cpu_addr;
    const DAddr image_end = image.cpu_addr + image.guest_size_bytes;
    const DAddr begin = std::max<DAddr>(cpu_addr, image_begin);
    const DAddr end = std::min<DAddr>(cpu_addr + size, image_end);
    if (begin >= end) {
        return true;
    }
    const DAddr base_page = image_begin >> Core::DEVICE_PAGEBITS;
    const u32 first = static_cast<u32>((begin >> Core::DEVICE_PAGEBITS) - base_page);
    const u32 last = static_cast<u32>(((end - 1) >> Core::DEVICE_PAGEBITS) - base_page);
    const u32 total_pages =
        static_cast<u32>(((image_end - 1) >> Core::DEVICE_PAGEBITS) - base_page + 1);
    auto& pages = image.partial_dirty_pages;
    const auto begin_it = std::lower_bound(pages.begin(), pages.end(), first);
    const auto end_it = std::upper_bound(begin_it, pages.end(), last);
    const auto untrack = [&](u32 run_begin, u32 run_end) {
        if (run_begin < run_end) {
            device_memory.UpdatePagesCachedCount((base_page + run_begin) << Core::DEVICE_PAGEBITS,
                                                 size_t{run_end - run_begin} << Core::DEVICE_PAGEBITS,
                                                 -1);
        }
    };
    u32 run_begin = first;
    for (auto it = begin_it; it != end_it; ++it) {
        untrack(run_begin, *it);
        run_begin = *it + 1;
    }
    untrack(run_begin, last + 1);
    const auto insert_index = pages.erase(begin_it, end_it) - pages.begin();
    const auto inserted = pages.insert(pages.begin() + insert_index, last - first + 1, 0);
    std::iota(inserted, inserted + (last - first + 1), first);
    CacheTrackingDiagnostics::Record(CacheTrackingDiagnostics::Event::TexturePartialWrite,
                                      cpu_addr, size, image.cpu_addr, image.guest_size_bytes);
    image.flags |= ImageFlagBits::CpuModified;
    if (pages.size() > total_pages / 4) {
        // Most of the image changed: untrack it whole and upload it whole.
        UntrackImage(image, ImageId{});
    }
    return true;
}

template <class P>
bool TextureCache<P>::UploadWrittenSparse(Image& image) {
#ifdef NX2_COH_DIAG
    L5::Texture l5_texture{L5::Sparse};
#endif
    // Layouts UnswizzleImageRows handles, with the guest's bytes kept as they are (UploadInChunks;
    // ClearImageToZero checks the rest), when at most half of the image was written.
    constexpr u64 batch_size = 32_MiB;
    constexpr ImageFlagBits excluded = ImageFlagBits::Sparse | ImageFlagBits::Converted |
                                       ImageFlagBits::AcceleratedUpload | ImageFlagBits::Unbacked |
                                       ImageFlagBits::TrimmedLevels;
    if (True(image.flags & excluded) || image.info.type != ImageType::e2D) {
        return false;
    }
    const auto written = Tegra::Nx2SparseWrittenRanges(image.gpu_addr, image.guest_size_bytes);
    if (!written || written->empty()) {
        return false;
    }
    // The written ranges in pieces of at most batch_size, each batch at most batch_size of them.
    std::vector<std::pair<u64, u64>> pieces;
    u64 written_bytes = 0;
    for (const auto& [begin, end] : *written) {
        for (u64 low = begin; low < end; low += batch_size) {
            pieces.emplace_back(low, (std::min)(low + batch_size, end));
        }
        written_bytes += end - begin;
    }
    if (written_bytes > image.guest_size_bytes / 2) {
        return false;
    }
    RowsLease rows{*this};
    Common::ScratchBuffer<u8>& data = *rows;
    size_t next = 0;
    const auto unswizzle_batch = [&] {
        const size_t first = next;
        u64 bytes = 0;
        while (next < pieces.size() &&
               (next == first || bytes + pieces[next].second - pieces[next].first <= batch_size)) {
            bytes += pieces[next].second - pieces[next].first;
            ++next;
        }
        rows.Reset();
#ifdef NX2_COH_DIAG
        L5::ReadScope l5_read{L5::ReadRows, image.gpu_addr, image.guest_size_bytes};
#endif
        return UnswizzleImageRows(*gpu_memory, image.gpu_addr, image.info,
                                  std::span{pieces}.subspan(first, next - first), data);
    };
    // The first batch before anything is recorded: no copies, the layout is not handled.
    auto copies = unswizzle_batch();
    if (copies.empty() || !runtime.ClearImageToZero(image)) {
        return false;
    }
    while (true) {
        if (!copies.empty()) {
            auto staging = UploadStaging(data.size());
#ifdef NX2_COH_DIAG
            const u64 l5_start = L5::path ? L5::Now() : 0;
#endif
            std::memcpy(staging.mapped_span.data(), data.data(), data.size());
#ifdef NX2_COH_DIAG
            if (l5_start) L5::Copied(data.size(), l5_start);
#endif
            image.UploadMemory(staging, copies);
        }
        if (next == pieces.size()) {
            break;
        }
        copies = unswizzle_batch();
    }
    runtime.InsertUploadMemoryBarrier();
    ++images_uploaded;
    uploaded_bytes += written_bytes;
    largest_upload = (std::max<u64>)(largest_upload, written_bytes);
    ++zero_cleared_images;
    zero_cleared_bytes += image.guest_size_bytes - written_bytes;
    return true;
}

template <class P>
auto TextureCache<P>::StageImageRows(Image& image, const ImageRowPlan& plan,
                                      const Common::ScratchBuffer<u8>& scratch)
    -> decltype(std::declval<Runtime&>().UploadStagingBuffer(size_t{})) {
    auto staging = UploadStaging(plan.size());
    ExecuteImageRows(*gpu_memory, image.gpu_addr, plan, scratch, staging.mapped_span);
    return staging;
}

template <class P>
bool TextureCache<P>::UploadInChunks(Image& image) {
#ifdef NX2_COH_DIAG
    L5::Texture l5_texture{L5::Chunk};
#endif
    NoteBigUpload(image, image.guest_size_bytes, 7); // memory census: whole image, 32 MiB chunks
    // A whole upload of a very large image needs a staging buffer of its full size (rounded up to
    // a power of two: 1 GiB for 600 MiB of data), which can fail when memory is tight.
    constexpr u64 min_size = 64_MiB;
    constexpr u64 chunk_size = 32_MiB;
    constexpr ImageFlagBits excluded = ImageFlagBits::Sparse | ImageFlagBits::Converted |
                                       ImageFlagBits::AcceleratedUpload | ImageFlagBits::Unbacked |
                                       ImageFlagBits::TrimmedLevels;
    if (True(image.flags & excluded) || image.info.type != ImageType::e2D ||
        MapSizeBytes(image) < min_size || (image.hinted && Coh::Ingress::active)) {
        return false;
    }
    RowsLease rows{*this};
    Common::ScratchBuffer<u8>& data = *rows;
    for (u64 offset = 0; offset < image.guest_size_bytes; offset += chunk_size) {
        const std::array range{
            std::pair<u64, u64>{offset, std::min<u64>(offset + chunk_size, image.guest_size_bytes)}};
        rows.Reset();
#ifdef NX2_COH_DIAG
        L5::ReadScope l5_read{L5::ReadRows, image.gpu_addr, image.guest_size_bytes};
#endif
        const auto plan = PlanImageRows(*gpu_memory, image.gpu_addr, image.info, range,
                                        draw_setup_in_progress, data);
        const auto& copies = plan.copies;
        if (copies.empty()) {
            if (offset == 0) {
                return false; // layout not handled: one staging buffer after all
            }
            continue; // padding between levels or layers
        }
        auto staging = StageImageRows(image, plan, data);
        image.UploadMemory(staging, copies);
    }
    runtime.InsertUploadMemoryBarrier();
    return true;
}

template <class P>
bool TextureCache<P>::MarkPartialRemap(ImageBase& image, Tegra::MemoryManager& memory,
                                       GPUVAddr gpu_addr, size_t size) {
    // Virtual textures remap a few 64 KiB pages of a huge sparse texture every frame.
    constexpr size_t min_size = 16_MiB;
    constexpr ImageFlagBits excluded = ImageFlagBits::Sparse | ImageFlagBits::Converted |
                                       ImageFlagBits::AcceleratedUpload | ImageFlagBits::Unbacked |
                                       ImageFlagBits::TrimmedLevels | ImageFlagBits::AsynchronousDecode |
                                       ImageFlagBits::Remapped;
    if (True(image.flags & excluded) || image.info.type != ImageType::e2D ||
        image.guest_size_bytes < min_size) {
        return false;
    }
    const GPUVAddr begin = std::max<GPUVAddr>(gpu_addr, image.gpu_addr);
    const GPUVAddr end = std::min<GPUVAddr>(gpu_addr + size, image.gpu_addr + image.guest_size_bytes);
    if (begin >= end) {
        return true;
    }
    for (GPUVAddr page = Common::AlignDown(begin, Core::DEVICE_PAGESIZE); page < end;
         page += Core::DEVICE_PAGESIZE) {
        if (memory.GpuToCpuAddress(page) != image.cpu_addr + (page - image.gpu_addr)) {
            return false;
        }
    }
    if (True(image.flags & ImageFlagBits::CpuModified) && image.partial_dirty_pages.empty() &&
        image.partial_remapped.empty()) {
        return true; // already due for a whole upload, which reads through the new mapping
    }
    image.partial_remapped.emplace_back(begin - image.gpu_addr, end - image.gpu_addr);
    image.flags |= ImageFlagBits::CpuModified;
    u64 remapped = 0;
    for (const auto& [low, high] : image.partial_remapped) {
        remapped += high - low;
    }
    if (remapped > image.guest_size_bytes / 4) {
        // Most of the image moved: upload it whole.
        if (True(image.flags & ImageFlagBits::Tracked)) {
            UntrackImage(image, ImageId{});
        } else {
            RestorePartialPages(image);
        }
    }
    return true;
}

template <class P>
void TextureCache<P>::RestorePartialPages(ImageBase& image) {
    const DAddr base_page = image.cpu_addr >> Core::DEVICE_PAGEBITS;
    const auto& pages = image.partial_dirty_pages;
    for (size_t index = 0; index < pages.size();) {
        size_t end = index + 1;
        while (end < pages.size() && pages[end] == pages[end - 1] + 1) {
            ++end;
        }
        device_memory.UpdatePagesCachedCount((base_page + pages[index]) << Core::DEVICE_PAGEBITS,
                                             (end - index) << Core::DEVICE_PAGEBITS, 1);
        index = end;
    }
    image.partial_dirty_pages.clear();
    image.partial_remapped.clear();
}

template <class P>
bool TextureCache<P>::RefreshPartialContents(Image& image, std::span<const u32> dirty_pages,
                                             std::span<const std::pair<u64, u64>> remapped) {
#ifdef NX2_COH_DIAG
    L5::Texture l5_texture{L5::Partial};
#endif
    auto ranges = PartialUploadRanges(image, dirty_pages, remapped);
    RowsLease rows{*this};
    Common::ScratchBuffer<u8>& data = *rows;
#ifdef NX2_COH_DIAG
    L5::ReadScope l5_read{L5::ReadRows, image.gpu_addr, image.guest_size_bytes};
#endif
    auto copies = UnswizzleImageRows(*gpu_memory, image.gpu_addr, image.info, ranges, data);
    if (copies.empty()) {
        return false;
    }
    if (image.hinted && Coh::Ingress::active) [[unlikely]] {
        // The stored order holds only over unmarked pages (mxw-prov MxwPartial); the rows are
        // read, so this walk follows them. Evidence: whole upload and a new decision.
        for (const auto& [begin, end] : ranges) {
            if (Coh::Ingress::Evidence(*gpu_memory, image.gpu_addr + begin, end - begin)) {
#ifdef NX2_COH_DIAG
                Coh::Ingress::NotePartial();
#endif
                return false;
            }
        }
    }
    auto staging = UploadStaging(data.size());
#ifdef NX2_COH_DIAG
    const u64 l5_start = L5::path ? L5::Now() : 0;
#endif
    std::memcpy(staging.mapped_span.data(), data.data(), data.size());
#ifdef NX2_COH_DIAG
    if (l5_start) L5::Copied(data.size(), l5_start);
#endif
    // EDEN_NX2_COH_DIR: these ranges of the image are refreshed from guest memory
#ifdef NX2_COH_DIAG
    L5::Publication l5_publish{&image, image.gpu_addr,
                               False(image.flags & ImageFlagBits::AcceleratedUpload)};
#endif
    CohDir::FeedImageUploads(reinterpret_cast<u64>(image.Handle()), image.cpu_addr, ranges);
    CohCaptureDiscard(image);
    image.UploadMemory(staging, copies);
    runtime.InsertUploadMemoryBarrier();
    static const bool census_uploads = GpuCensus::On();
    if (census_uploads && image.guest_size_bytes >= 4_MiB) [[unlikely]] {
        GpuCensus::Add(GpuCensus::Key::Up4mBytes, data.size()); // step 7c: the pages uploaded
    }
    return true;
}

template <class P>
void TextureCache<P>::UntrackImage(ImageBase& image, ImageId image_id) {
    ASSERT(True(image.flags & ImageFlagBits::Tracked));
    RestorePartialPages(image);
    image.flags &= ~ImageFlagBits::Tracked;
    if (False(image.flags & ImageFlagBits::Sparse)) {
        if (image.cpu_addr < ~(1ULL << 40)) {
            device_memory.UpdatePagesCachedCount(image.cpu_addr, image.guest_size_bytes, -1);
        }
        return;
    }
    ASSERT(True(image.flags & ImageFlagBits::Registered));
    auto it = sparse_views.find(image_id);
    ASSERT(it != sparse_views.end());
    auto& sparse_maps = it->second;
    for (auto& map_view_id : sparse_maps) {
        const auto& map = slot_map_views[map_view_id];
        const DAddr cpu_addr = map.cpu_addr;
        const std::size_t size = map.size;
        device_memory.UpdatePagesCachedCount(cpu_addr, size, -1);
    }
}

template <class P>
bool TextureCache<P>::UnlinkImage(ImageId image_id) {
    storage_writes_pending.erase(std::remove(storage_writes_pending.begin(),
                                             storage_writes_pending.end(), image_id),
                                 storage_writes_pending.end()); // ids are reused
    ImageBase& image = slot_images[image_id];
    const GPUVAddr gpu_addr = image.gpu_addr;
    const auto alloc_it = image_allocs_table.find(gpu_addr);
    if (alloc_it == image_allocs_table.end()) {
        ASSERT_MSG(false, "Trying to delete an image alloc that does not exist in address {:#x}",
                   gpu_addr);
        return false;
    }
    const ImageAllocId alloc_id = alloc_it->second;
    std::vector<ImageId>& alloc_images = slot_image_allocs[alloc_id].images;
    const auto alloc_image_it = std::ranges::find(alloc_images, image_id);
    if (alloc_image_it == alloc_images.end()) {
        ASSERT_MSG(false, "Trying to delete an image that does not exist");
        return false;
    }
    ASSERT_MSG(False(image.flags & ImageFlagBits::Tracked), "Image was not untracked");
    ASSERT_MSG(False(image.flags & ImageFlagBits::Registered), "Image was not unregistered");

    // Mark render targets as dirty
    auto& dirty = maxwell3d->dirty.flags;
    dirty[Dirty::RenderTargets] = true;
    dirty[Dirty::ZetaBuffer] = true;
    for (size_t rt = 0; rt < NUM_RT; ++rt) {
        dirty[Dirty::ColorBuffer0 + rt] = true;
    }
    const std::span<const ImageViewId> image_view_ids = image.image_view_ids;
    for (const ImageViewId image_view_id : image_view_ids) {
        std::ranges::replace(render_targets.color_buffer_ids, image_view_id, ImageViewId{});
        if (render_targets.depth_buffer_id == image_view_id) {
            render_targets.depth_buffer_id = ImageViewId{};
        }
    }
    RemoveImageViewReferences(image_view_ids);

    for (const AliasedImage& alias : image.aliased_images) {
        ImageBase& other_image = slot_images[alias.id];
        [[maybe_unused]] const size_t num_removed_aliases =
            std::erase_if(other_image.aliased_images, [image_id](const AliasedImage& other_alias) {
                return other_alias.id == image_id;
            });
        if (other_image.aliased_images.empty()) {
            other_image.flags &= ~ImageFlagBits::HasAliases;
        }
        other_image.CheckAliasState();
        ASSERT_MSG(num_removed_aliases == 1, "Invalid number of removed aliases: {}",
                   num_removed_aliases);
    }
    // What this image and the other newer ones did to the images under them outlasts it.
    KeepSupersession(image);
    for (const ImageId overlap_id : image.overlapping_images) {
        ImageBase& other_image = slot_images[overlap_id];
        [[maybe_unused]] const size_t num_removed_overlaps = std::erase_if(
            other_image.overlapping_images,
            [image_id](const ImageId other_overlap_id) { return other_overlap_id == image_id; });
        other_image.CheckBadOverlapState();
        ASSERT_MSG(num_removed_overlaps == 1, "Invalid number of removed overlapps: {}",
                   num_removed_overlaps);
    }
    image.aliased_images.clear();
    image.overlapping_images.clear();

    alloc_images.erase(alloc_image_it);
    if (alloc_images.empty()) {
        image_allocs_table.erase(alloc_it);
        slot_image_allocs.erase(alloc_id);
    }
    for (size_t c : active_channel_ids) {
        auto& channel_info = channel_storage[c];
        if constexpr (ENABLE_VALIDATION) {
            for (auto& e : channel_info.image_view_ids) {
                e.second = CORRUPT_ID;
            }
            // The ID arrays: no whole-array CORRUPT_ID fill here (2 MiB per table on every
            // image deletion, and ENABLE_VALIDATION is on for Vulkan builds); the Invalidate()
            // below clears the read bits, which is what keeps array entries from being used.
        }
        channel_info.graphics_image_table.Invalidate();
        channel_info.compute_image_table.Invalidate();
    }
    has_deleted_images = true;
    return true;
}

template <class P>
void TextureCache<P>::DeleteImage(ImageId image_id, bool immediate_delete) {
    ImageBase& image = slot_images[image_id];
    if (TcChurnCensus()) [[unlikely]] {
        ++churn_deletes[churn_reason];
        churn_deleted_at[image.gpu_addr] = churn_reason;
    }
    churn_reason = ChurnOther;
    // Drop every decode still queued for it, whatever IsDecoding says: an image re-decoded while
    // a decode was in flight has two, and the first to finish clears the flag. A decode left
    // behind was uploaded into the next image to take this slot (another texture's data: garbage
    // textures, and a staging overrun when that image was smaller).
    for (auto& async_decode : async_decodes) {
        if (async_decode->image_id == image_id) {
            async_decode->cancelled = true;
        }
    }
    if (image.HasScaled()) {
        total_used_memory -= (std::min)(total_used_memory, GetScaledImageSizeBytes(image));
    }
    // TickFrame sets the total from the driver, which can be under the sum of these estimates.
    total_used_memory -= (std::min)(total_used_memory, ImageMemoryBytes(slot_images[image_id]));
    if (!UnlinkImage(image_id)) {
        return;
    }
    DestroyImage(image_id, immediate_delete);
}

template <class P>
void TextureCache<P>::DestroyImage(ImageId image_id, bool immediate_delete) {
    ImageBase& image = slot_images[image_id];
    ++images_deleted;
    const std::span<const ImageViewId> image_view_ids = image.image_view_ids;
    RemoveFramebuffers(image_view_ids);
    for (const ImageViewId image_view_id : image_view_ids) {
        if (!immediate_delete) {
            sentenced_image_view.Push(std::move(slot_image_views[image_view_id]));
        }
        slot_image_views.erase(image_view_id);
    }
    const bool retained = RetainPendingImageDownloads(image_id, slot_images[image_id],
                                                       uncommitted_downloads, committed_downloads);
    if (retained) {
        LOG_INFO(Render_Vulkan, "Retained image for queued download: id={}", image_id.Value());
    } else if (!immediate_delete) {
        sentenced_images.Push(std::move(slot_images[image_id]));
    }
    slot_images.erase(image_id);
}

template <class P>
bool TextureCache<P>::CanPark(ImageId image_id) const {
    const ImageBase& image = slot_images[image_id];
    constexpr auto fixed_flags = ImageFlagBits::Rescaled | ImageFlagBits::IsDecoding |
                                 ImageFlagBits::AsynchronousDecode | ImageFlagBits::TrimmedLevels |
                                 ImageFlagBits::ZeroFilled | ImageFlagBits::RtClipWidth |
                                 ImageFlagBits::Sparse | ImageFlagBits::SparseLayers |
                                 ImageFlagBits::Unbacked | ImageFlagBits::UnwrittenSparse;
    if (True(image.flags & fixed_flags) || image.HasScaled() || !image.aliased_images.empty() ||
        image.info.num_samples != 1 || image.info.is_sparse ||
        IsPixelFormatASTC(image.info.format)) {
        return false;
    }
    // A queued download still reads it as the image it was.
    const auto queued = [image_id](const auto& downloads) {
        return std::ranges::any_of(downloads, [image_id](const auto& download) {
            return download.is_swizzle && download.object_id == image_id;
        });
    };
    return !queued(uncommitted_downloads) && !std::ranges::any_of(committed_downloads, queued);
}

template <class P>
void TextureCache<P>::ParkImage(ImageId image_id) {
    const u64 bytes = ImageMemoryBytes(slot_images[image_id]);
    total_used_memory -= (std::min)(total_used_memory, bytes);
    if (TcChurnCensus()) [[unlikely]] {
        ++churn_deletes[ChurnOverlapEvict];
        churn_deleted_at[slot_images[image_id].gpu_addr] = ChurnOverlapEvict;
    }
    if (!UnlinkImage(image_id)) {
        return;
    }
    parked_images.push_back({image_id, frame_tick, bytes});
    parked_bytes += bytes;
    while (parked_bytes > ParkBytes) {
        parked_bytes -= parked_images.front().bytes;
        DestroyImage(parked_images.front().id);
        parked_images.erase(parked_images.begin());
    }
}

template <class P>
ImageId TextureCache<P>::TakeParked(const ImageInfo& info, GPUVAddr gpu_addr, DAddr cpu_addr) {
    const auto same_shape = [&](const ParkedImage& parked) {
        const ImageInfo& old = slot_images[parked.id].info;
        return old.format == info.format && old.type == info.type &&
               old.resources == info.resources && old.size == info.size &&
               old.block == info.block && old.layer_stride == info.layer_stride &&
               old.maybe_unaligned_layer_stride == info.maybe_unaligned_layer_stride &&
               old.num_samples == info.num_samples &&
               old.tile_width_spacing == info.tile_width_spacing &&
               old.native_tiling == info.native_tiling && old.rescaleable == info.rescaleable &&
               old.downscaleable == info.downscaleable &&
               old.forced_flushed == info.forced_flushed &&
               old.dma_downloaded == info.dma_downloaded && old.is_sparse == info.is_sparse &&
               old.astc_opaque == info.astc_opaque;
    };
    // The newest: its framebuffers are the likeliest to be whole.
    const auto it = std::find_if(parked_images.rbegin(), parked_images.rend(), same_shape);
    if (it == parked_images.rend()) {
        return ImageId{};
    }
    const ImageId image_id = it->id;
    parked_bytes -= it->bytes;
    parked_images.erase(std::next(it).base());
    Image& image = slot_images[image_id];
    for (const ImageViewId image_view_id : image.image_view_ids) {
        ImageViewBase& view = slot_image_views[image_view_id];
        view.gpu_addr = gpu_addr + (view.gpu_addr - image.gpu_addr);
    }
    // What the host image is (how it loads) stays; what it held and where does not.
    constexpr auto kept_flags = ImageFlagBits::AcceleratedUpload | ImageFlagBits::Converted |
                                ImageFlagBits::CostlyLoad;
    image.flags = (image.flags & kept_flags) | ImageFlagBits::CpuModified;
    image.gpu_addr = gpu_addr;
    image.cpu_addr = cpu_addr;
    image.cpu_addr_end = cpu_addr + image.guest_size_bytes;
    image.modification_tick = 0;
    image.written_tick = 0;
    image.coh_slot = nullptr;
    image.coh_stamp = 0; // EDEN_NX2_COH: another range's image now, never written there
    image.dirty_layers.clear();
    image.hinted = false; // Coh::Ingress: its new view decides again (JoinImages)
    if (image.info.maxwell_order) {
        image.info.maxwell_order = false;
        OrderChanged(image);
    }
    image.order_decisions = 0;
    ++images_relocated;
    return image_id;
}

template <class P>
void TextureCache<P>::RemoveImageViewReferences(std::span<const ImageViewId> removed_views) {
    for (size_t c : active_channel_ids) {
        auto& channel_info = channel_storage[c];
        auto it = channel_info.image_views.begin();
        while (it != channel_info.image_views.end()) {
            const auto found = std::ranges::find(removed_views, it->second);
            if (found != removed_views.end()) {
                it = channel_info.image_views.erase(it);
            } else {
                ++it;
            }
        }
    }
}

template <class P>
void TextureCache<P>::RemoveFramebuffers(std::span<const ImageViewId> removed_views) {
    runtime.FlushDeferredClear();
    auto it = framebuffers.begin();
    while (it != framebuffers.end()) {
        if (it->first.Contains(removed_views)) {
            auto framebuffer_id = it->second;
            ASSERT(framebuffer_id);
            if (framebuffer_id == last_framebuffer_id) {
                last_framebuffer_id = {};
                last_framebuffer_serial = 0;
            }
            sentenced_framebuffers.Push(std::move(slot_framebuffers[framebuffer_id]));
            // The slot can be reused: no parked clear points at it (flushed above, and again
            // before GetFramebufferId makes a new framebuffer).
            slot_framebuffers.erase(framebuffer_id);
            it = framebuffers.erase(it);
        } else {
            ++it;
        }
    }
}

template <class P>
void TextureCache<P>::MarkModification(ImageBase& image) noexcept {
    // (GuestLoaded stays: bound for writing is not written, see NoteRecordedWrites.)
    image.flags = (image.flags | ImageFlagBits::GpuModified) & ~ImageFlagBits::Overwritten;
    image.modification_tick = ++modification_tick;
    for (const AliasedImage& alias : image.aliased_images) {
        ReplaceUnwrittenSparse(alias.id);
    }
    for (const ImageId overlap_id : image.overlapping_images) {
        ReplaceUnwrittenSparse(overlap_id);
    }
}

template <class P>
void TextureCache<P>::SynchronizeUsedAliases(ImageId image_id) {
    if constexpr (requires(const Image& image) { image.SparseAliased(); }) {
        // An array whose tiles share memory, and whose refresh just now left work for later
        // (tiles that wait for the slot of other memory, HoldTileRemaps; uploads over the
        // staging budget; no memory): it takes no alias copies yet. A copy now would go
        // through the mappings the tiles still have, into memory that other layers show, and
        // the upload that follows the move would write over what it brought. Nothing is
        // marked as synchronized (modification_tick stays), so the copies come with the use
        // after the refresh that completes.
        if (AliasCopiesHeld(slot_images[image_id])) {
            Common::MemCensus::Add(Common::MemCensus::Gauge::AliasSyncsHeld, 1);
            return;
        }
    }
    SynchronizeAliases(image_id);
}

template <class P>
bool TextureCache<P>::AliasCopiesHeld(const Image& image) const noexcept {
    if constexpr (requires { image.SparseAliased(); }) {
        return True(image.flags & ImageFlagBits::SparseLayers) &&
               True(image.flags & ImageFlagBits::CpuModified) && image.SparseAliased();
    } else {
        return false;
    }
}

template <class P>
void TextureCache<P>::SynchronizeAliases(ImageId image_id) {
    boost::container::small_vector<const AliasedImage*, 8> aliased_images;
    Image& image = slot_images[image_id];
    bool any_rescaled = True(image.flags & ImageFlagBits::Rescaled);
    bool any_modified = True(image.flags & ImageFlagBits::GpuModified);
    bool any_stale = false; // a source with GPU data guest memory does not hold (GuestIsStale)
    u64 most_recent_tick = image.modification_tick;
    for (const AliasedImage& aliased : image.aliased_images) {
        Image& aliased_image = slot_images[aliased.id];
        if (image.modification_tick < aliased_image.modification_tick) {
            // A CPU-written source is uploaded first: its host contents are older than the
            // guest bytes (an alias bound only as a null light-table entry is not prepared).
            if (True(aliased_image.flags & ImageFlagBits::CpuModified)) [[unlikely]] {
                RefreshContents(aliased_image, aliased.id);
            }
            most_recent_tick = (std::max)(most_recent_tick, aliased_image.modification_tick);
            aliased_images.push_back(&aliased);
            any_rescaled |= True(aliased_image.flags & ImageFlagBits::Rescaled);
            any_modified |= True(aliased_image.flags & ImageFlagBits::GpuModified);
            any_stale |= GuestIsStale(aliased_image);
        }
    }
    if (aliased_images.empty()) {
        return;
    }
    ++alias_syncs;
    if (False(image.flags & ImageFlagBits::RtClipWidth)) [[likely]] {
        // RT clip width: copies from a clip-width target into another (padded) image.
        for (const AliasedImage* const aliased : aliased_images) {
            if (True(slot_images[aliased->id].flags & ImageFlagBits::RtClipWidth)) [[unlikely]] {
                Nx2Perf::Add(Nx2Perf::Counter::RtClipWidthSyncTToP);
            }
        }
    }
    const bool can_rescale = ImageCanRescale(image);
    if (any_rescaled) {
        if (can_rescale) {
            ScaleUp(image);
        } else {
            ScaleDown(image);
        }
    }
    image.modification_tick = most_recent_tick;
    if (any_modified) {
        image.flags |= ImageFlagBits::GpuModified;
    }
    if (any_stale) {
        image.flags &= ~ImageFlagBits::GuestLoaded; // it now holds what guest memory does not
    }
    std::ranges::sort(aliased_images, [this](const AliasedImage* lhs, const AliasedImage* rhs) {
        const ImageBase& lhs_image = slot_images[lhs->id];
        const ImageBase& rhs_image = slot_images[rhs->id];
        return lhs_image.modification_tick < rhs_image.modification_tick;
    });
    // EDEN_NX2_SKIP_ALIAS_COPIES=1|ab (default off; diagnostic, the image may be wrong): the
    // copies are not recorded, the bookkeeping above stays as if they ran (no resync loop).
    static const Nx2Perf::AbMode skip_mode =
        Nx2Perf::ParseAbMode(std::getenv("EDEN_NX2_SKIP_ALIAS_COPIES"));
    const bool skip = Nx2Perf::AbOn(skip_mode);
    const auto copy_image = [&](const AliasedImage& aliased) {
        if (!skip) {
            CopyImage(image_id, aliased.id, aliased.copies);
            CohInheritStamp(image, slot_images[aliased.id], aliased.copies, true); // EDEN_NX2_COH: the newer alias's
            return;
        }
        using namespace VideoCore::Surface;
        const PixelFormat format = slot_images[aliased.id].info.format; // the copies' source
        u64 bytes = 0;
        for (const ImageCopy& copy : aliased.copies) {
            bytes += u64{Common::DivCeil(copy.extent.width, DefaultBlockWidth(format))} *
                     Common::DivCeil(copy.extent.height, DefaultBlockHeight(format)) *
                     copy.extent.depth * static_cast<u32>(copy.src_subresource.num_layers) *
                     BytesPerBlock(format);
        }
        Nx2Perf::Add(Nx2Perf::Counter::SkipAliasCopies, aliased.copies.size());
        Nx2Perf::Add(Nx2Perf::Counter::SkipAliasCopyBytes, bytes);
    };
    const auto& resolution = Settings::values.resolution_info;
    for (const AliasedImage* const aliased : aliased_images) {
        if (!resolution.active || !any_rescaled) {
            copy_image(*aliased);
            continue;
        }
        Image& aliased_image = slot_images[aliased->id];
        if (!can_rescale) {
            ScaleDown(aliased_image);
            copy_image(*aliased);
            continue;
        }
        ScaleUp(aliased_image);
        copy_image(*aliased);
    }
}

template <class P>
bool TextureCache<P>::ReplaceUnwrittenSparse(ImageId image_id, bool written) {
    Image& image = slot_images[image_id];
    // (Not for a binding that only reads it, ImageViewInOut::written. One bitwise condition:
    // this is inlined into profiled callers, whose control flow stays as it was.)
    if (!written | False(image.flags & ImageFlagBits::UnwrittenSparse) ||
        True(image.flags & ImageFlagBits::Remapped)) {
        return false;
    }
    Tegra::Nx2SparseMarkWritten(image.gpu_addr, image.guest_size_bytes);
    image.flags |= ImageFlagBits::CpuModified | ImageFlagBits::Remapped;
    return true;
}

template <class P>
void TextureCache<P>::ReplaceTrimmedOverlaps(DAddr cpu_addr, size_t size, const ImageInfo* cause,
                                             s32 request) noexcept {
    if (Common::MemProfile::Get().sparse_array_trim == 0 &&
        Common::MemProfile::Get().sampled_trim == 0) {
        return; // nothing is trimmed
    }
    if constexpr (requires(Image& image) { runtime.KeepUntrimmed(image.info, image.gpu_addr); }) {
        // A trimmed sparse array stays when what is made over it is no texture request: the
        // game writes the lower mip levels of its terrain layers on the GPU through small
        // block-sized images inside the array (title 1: level 3, which the array keeps). The
        // array then takes part in the alias handling like a whole one; AddImageAlias names
        // its host levels and leaves out the ones it does not hold. A texture request with
        // another descriptor over it still replaces it.
        const bool arrays_stay = request != static_cast<s32>(ImageRequest::Texture);
        boost::container::small_vector<ImageId, 4> found;
        ForEachImageInRegion(cpu_addr, size, [&](ImageId image_id, Image& image) {
            // (Also for a texture request once the GPU has written the array: its lower levels
            // then hold what guest memory may lack. It stays for the join, which copies them
            // into the image that replaces it, JoinShrinkCopies.)
            if (True(image.flags & ImageFlagBits::SparseLayers) &&
                (arrays_stay || True(image.flags & ImageFlagBits::GpuModified))) {
                return;
            }
            // Only an image trimmed for the memory profile (its guest format on the host);
            // other trimmed images (GPU-decoded ASTC) stay. Its address stays whole from now on,
            // whatever is made over it: two live textures over each other (bound by one draw)
            // would otherwise replace each other on every lookup retry.
            if (True(image.flags & ImageFlagBits::TrimmedLevels) &&
                False(image.flags & (ImageFlagBits::AcceleratedUpload | ImageFlagBits::Remapped)) &&
                runtime.KeepUntrimmed(image.info, image.gpu_addr)) {
                found.push_back(image_id);
            }
        });
        for (const ImageId image_id : found) {
            Image& image = slot_images[image_id];
            ++untrimmed_replacements;
            untrimmed_texture_replacements += False(image.flags & ImageFlagBits::SparseLayers);
            // (What is made over it: the request, -1 for a lookup that is not for sampling, and
            // the new image's shape.)
            LOG_WARNING(HW_GPU, "Trimmed image {:#x} ({}x{}x{} format {} levels {}): another image "
                                "is made over it; it goes, and its address stays whole from now "
                                "on. Cause: request {} at {:#x}+{:#x}, {}x{}x{} type {} format {} "
                                "levels {} layers {}",
                        image.gpu_addr, image.info.size.width, image.info.size.height,
                        image.info.resources.layers, static_cast<u32>(image.info.format),
                        image.info.resources.levels, request, cpu_addr, size,
                        cause != nullptr ? cause->size.width : 0,
                        cause != nullptr ? cause->size.height : 0,
                        cause != nullptr ? cause->size.depth : 0,
                        cause != nullptr ? static_cast<u32>(cause->type) : 0,
                        cause != nullptr ? static_cast<u32>(cause->format) : 0,
                        cause != nullptr ? cause->resources.levels : 0,
                        cause != nullptr ? cause->resources.layers : 0);
            // It was only ever loaded from guest memory, which the image made there next reads
            // again. Lookups and joins no longer see it (unregistered), but it is not deleted
            // here: the draw being set up may hold its views. DeleteReplacedTrimmed takes it
            // at the end of the frame.
            if (True(image.flags & ImageFlagBits::Tracked)) {
                UntrackImage(image, image_id);
            }
            UnregisterImage(image_id);
            image.flags |= ImageFlagBits::Remapped;
            replaced_trimmed.push_back(image_id);
            // No lookup by texture descriptor may hand out its views any more (a later draw of
            // this frame with the same descriptor gets the whole image): what UnlinkImage does
            // for a deleted image, with the view objects left alive.
            RemoveImageViewReferences(image.image_view_ids);
            for (size_t c : active_channel_ids) {
                auto& channel_info = channel_storage[c];
                if constexpr (ENABLE_VALIDATION) {
                    for (auto& e : channel_info.image_view_ids) {
                        e.second = CORRUPT_ID;
                    }
                }
                channel_info.graphics_image_table.Invalidate();
                channel_info.compute_image_table.Invalidate();
            }
            has_deleted_images = true;
        }
    }
}

template <class P>
void TextureCache<P>::DeleteReplacedTrimmed() noexcept {
    for (const ImageId image_id : std::exchange(replaced_trimmed, {})) {
        churn_reason = ChurnOther;
        DeleteImage(image_id);
    }
}

template <class P>
boost::container::small_vector<ImageCopy, 16> TextureCache<P>::JoinShrinkCopies(
    const ImageBase& new_image, const ImageInfo& new_info, const ImageBase& overlap,
    SubresourceBase base, u32 up_scale, u32 down_shift) {
    // MakeShrinkImageCopies, and for an image trimmed for the memory profile its host levels:
    // guest level minus its offset, the levels it does not hold left out (as AddImageAlias
    // does for alias copies). The GPU-written lower levels of a trimmed sparse array go over
    // into the image that replaces it this way.
    auto copies = MakeShrinkImageCopies(new_info, overlap.info, base, up_scale, down_shift);
    const auto profile_trim = [](const ImageBase& image) -> s32 {
        return True(image.flags & ImageFlagBits::TrimmedLevels) &&
                       False(image.flags & ImageFlagBits::AcceleratedUpload)
                   ? static_cast<s32>(image.host_level_offset)
                   : 0;
    };
    const s32 src_trim = profile_trim(overlap);
    const s32 dst_trim = profile_trim(new_image);
    if ((src_trim | dst_trim) != 0) {
        copies.erase(std::remove_if(copies.begin(), copies.end(),
                                    [=](const ImageCopy& copy) {
                                        return copy.src_subresource.base_level < src_trim ||
                                               copy.dst_subresource.base_level < dst_trim;
                                    }),
                     copies.end());
        for (ImageCopy& copy : copies) {
            copy.src_subresource.base_level -= src_trim;
            copy.dst_subresource.base_level -= dst_trim;
        }
    }
    return copies;
}

template <class P>
void TextureCache<P>::NoteTrimmedImage(const ImageBase& image) noexcept {
    if (False(image.flags & ImageFlagBits::TrimmedLevels) ||
        True(image.flags & ImageFlagBits::AcceleratedUpload)) {
        return;
    }
    try {
        const std::pair<DAddr, u64> range{image.cpu_addr, image.guest_size_bytes};
        // Ranges over TrimmedBigRange (the sparse arrays, a handful) are kept apart and looked
        // through one by one, so that the search window of the sorted list (its largest size)
        // stays small.
        auto& list = range.second > TrimmedBigRange ? trimmed_big_ranges : trimmed_ranges;
        const auto it = std::ranges::lower_bound(list, range);
        if (it != list.end() && *it == range) {
            return;
        }
        list.insert(it, range);
        if (trimmed_ranges.size() + trimmed_big_ranges.size() < trimmed_prune_at) {
            trimmed_max_size = range.second > TrimmedBigRange
                                   ? trimmed_max_size
                                   : (std::max)(trimmed_max_size, range.second);
            return;
        }
        // Ranges whose image is gone are forgotten (here, and where a probe finds them): the
        // lists stay within twice the trimmed images there are.
        const auto dead = [this, range](const std::pair<DAddr, u64>& old) {
            bool live = false;
            ForEachImageInRegion(old.first, old.second, [&](ImageId, ImageBase& other) {
                live |= True(other.flags & ImageFlagBits::TrimmedLevels) &&
                        False(other.flags & ImageFlagBits::Remapped);
            });
            return !live && old != range; // (the new image may not be registered yet)
        };
        std::erase_if(trimmed_ranges, dead);
        std::erase_if(trimmed_big_ranges, dead);
        trimmed_max_size = 0;
        for (const auto& [address, size] : trimmed_ranges) {
            trimmed_max_size = (std::max)(trimmed_max_size, size);
        }
        trimmed_prune_at = 2 * (trimmed_ranges.size() + trimmed_big_ranges.size()) + 32;
    } catch (...) {
    }
}

template <class P>
void TextureCache<P>::ReplaceTrimmedAt(const ImageInfo& info, GPUVAddr gpu_addr) noexcept {
    if (trimmed_ranges.empty() && trimmed_big_ranges.empty()) {
        return; // no image was ever trimmed (Standard)
    }
    const size_t size = CalculateGuestSizeInBytes(info);
    const std::optional<DAddr> cpu_addr = ImageCpuAddress(gpu_addr, size);
    if (!cpu_addr) {
        return;
    }
    const auto overlaps = [&](const std::pair<DAddr, u64>& range) {
        return range.first < *cpu_addr + size && *cpu_addr < range.first + range.second;
    };
    // Sorted by address: only ranges that begin within the largest one's size below the probe
    // can reach it.
    const DAddr lowest = *cpu_addr > trimmed_max_size ? *cpu_addr - trimmed_max_size : 0;
    auto first = std::ranges::lower_bound(trimmed_ranges, lowest, {},
                                          &std::pair<DAddr, u64>::first);
    bool found = std::ranges::any_of(trimmed_big_ranges, overlaps);
    for (; first != trimmed_ranges.end() && first->first < *cpu_addr + size; ++first) {
        found |= overlaps(*first);
    }
    if (!found) {
        return;
    }
    // The trimmed images there go the way ReplaceTrimmedOverlaps sends them; ranges whose image
    // is gone are forgotten.
    ReplaceTrimmedOverlaps(*cpu_addr, size, &info, -1);
    const auto gone = [&](const std::pair<DAddr, u64>& range) {
        if (!overlaps(range)) {
            return false;
        }
        bool live = false;
        ForEachImageInRegion(range.first, range.second, [&](ImageId, ImageBase& image) {
            live |= True(image.flags & ImageFlagBits::TrimmedLevels) &&
                    False(image.flags & ImageFlagBits::Remapped);
        });
        return !live;
    };
    std::erase_if(trimmed_ranges, gone);
    std::erase_if(trimmed_big_ranges, gone);
}

template <class P>
void TextureCache<P>::ReplaceTrimmedStorage(ImageId image_id) noexcept {
    if constexpr (requires(Image& image) { runtime.KeepUntrimmed(image.info, image.gpu_addr); }) {
        Image& image = slot_images[image_id];
        // (Read-only bindings too: imageLoad takes texel coordinates, at the kept levels it
        // would return other texels than the shader asks for. A trimmed sparse array too.
        // GPU-decoded ASTC is trimmed for another reason and is no storage format.)
        if (False(image.flags & ImageFlagBits::TrimmedLevels) ||
            False(image.flags & ImageFlagBits::Registered) || // ReplaceTrimmedOverlaps took it
            True(image.flags & (ImageFlagBits::AcceleratedUpload |
                                ImageFlagBits::UnwrittenSparse))) {
            return;
        }
        if (False(image.flags & ImageFlagBits::Remapped)) {
            runtime.KeepUntrimmed(image.info, image.gpu_addr);
            ++untrimmed_replacements;
            untrimmed_texture_replacements += False(image.flags & ImageFlagBits::SparseLayers);
            LOG_WARNING(HW_GPU, "Trimmed image {:#x} ({}x{}x{} format {}) is used through a storage "
                                "image binding or read by texel: a whole one replaces it",
                        image.gpu_addr, image.info.size.width, image.info.size.height,
                        image.info.resources.layers, static_cast<u32>(image.info.format));
        }
        image.flags |= ImageFlagBits::UnwrittenSparse | ImageFlagBits::Remapped;
    }
}

template <class P>
bool TextureCache<P>::UploadTrimmedOrInChunks(Image& image) {
    if (image.host_level_offset == 0 ||
        True(image.flags & (ImageFlagBits::AcceleratedUpload | ImageFlagBits::Converted |
                            ImageFlagBits::Unbacked | ImageFlagBits::SparseLayers))) {
        return UploadInChunks(image);
    }
    // Each layer's levels from the first one the host keeps: read from that level of the first
    // layer to the image's end, unswizzled into a staging buffer of those levels' size.
    const s32 first_level = static_cast<s32>(image.host_level_offset);
    const size_t level_offset = FullUploadSwizzles(image.info)[first_level].buffer_offset;
    const size_t guest_bytes = image.guest_size_bytes - level_offset;
    auto staging = UploadStaging(CalculateUnswizzledSizeBytes(image.info, first_level));
    swizzle_data_buffer.resize_destructive(guest_bytes);
#ifdef NX2_COH_DIAG
    L5::ReadScope l5_read{L5::ReadTrimmed, image.gpu_addr + level_offset, guest_bytes};
#endif
    gpu_memory->ReadBlockUnsafe(image.gpu_addr + level_offset, swizzle_data_buffer.data(),
                                guest_bytes);
    const auto copies =
        UnswizzleImage(*gpu_memory, image.gpu_addr, image.info,
                       std::span<const u8>{swizzle_data_buffer.data(), guest_bytes},
                       staging.mapped_span, first_level);
    image.UploadMemory(staging, copies);
    runtime.InsertUploadMemoryBarrier();
    return true;
}

template <class P>
void TextureCache<P>::KeepJoinedUntrimmed(const ImageInfo& new_info, GPUVAddr gpu_addr,
                                          ImageRequest request) noexcept {
    if constexpr (requires { runtime.KeepUntrimmed(new_info, gpu_addr); }) {
        // (Anything not made for sampling, too: a render target, a blit's surface.)
        if (request != ImageRequest::Texture || !join_left_aliased_ids.empty() ||
            !join_right_aliased_ids.empty() ||
            !join_bad_overlap_ids.empty() ||
            std::ranges::any_of(join_copies_to_do, [this](const JoinCopy& copy) {
                return True(slot_images[copy.id].flags & ImageFlagBits::GpuModified);
            })) {
            runtime.KeepUntrimmed(new_info, gpu_addr);
        }
    }
    if constexpr (requires { runtime.KeepWholePool(new_info, gpu_addr); }) {
        if (request != ImageRequest::Texture) {
            runtime.KeepWholePool(new_info, gpu_addr);
        }
    }
}

template <class P>
bool TextureCache<P>::NoteTileRemap(Image& image, GPUVAddr gpu_addr, size_t size) {
    // A single-layer texture with memory by tile (a pool the game maps tiles into) reads guest
    // memory through the page table, tile by tile: other memory mapped into part of it makes
    // that part due, not all of it, and the image stays what it is. (Title 1 maps 256 KiB tiles
    // into a 341 MiB texture in a GPU-only region this way; as a whole image it was uploaded
    // whole each time.) Not one that waits to be replaced, and not a change over all of it.
    if constexpr (requires { image.UsesSparseTiles(); }) {
        if (!image.UsesSparseTiles() || image.info.resources.layers != 1 ||
            True(image.flags & (ImageFlagBits::Remapped | ImageFlagBits::UnwrittenSparse))) {
            return false;
        }
        const GPUVAddr begin = (std::max<GPUVAddr>)(gpu_addr, image.gpu_addr);
        const GPUVAddr end =
            (std::min<GPUVAddr>)(gpu_addr + size, image.gpu_addr + image.guest_size_bytes);
        if (begin <= image.gpu_addr && end >= image.gpu_addr + image.guest_size_bytes) {
            // All of it: its region goes, or the texture's memory is given up. As for any
            // image: marked remapped, and replaced where something is made there again.
            return false;
        }
        if (begin < end) {
            // (MarkLayersWritten takes device addresses; it only uses them as offsets from the
            // image's.)
            MarkLayersWritten(image, image.cpu_addr + (begin - image.gpu_addr), end - begin);
        }
        return true;
    } else {
        return false;
    }
}

template <class P>
void TextureCache<P>::PrepareImage(ImageId image_id, bool is_modification, bool invalidate,
                                   s32 written_base_layer, s32 written_layers, bool lru_touch) {
    Image& image = slot_images[image_id];
    if (image.census_first_use) [[unlikely]] {
        // EDEN_NX2_GPU_CENSUS (step 7c): the first use after a creation upload. A full clear
        // invalidates (IsFullClear: geometry, and every aspect and channel).
        image.census_first_use = false;
        GpuCensus::Add(invalidate ? GpuCensus::Key::Up4mFirstFullClear
                                  : GpuCensus::Key::Up4mFirstOther,
                       1);
    }
    // A new image without its creation upload (EDEN_NX2_TC_STALE_SKIP, FirstUse) gets its
    // contents even when a full clear follows: the clear only reaches the framebuffer's area and
    // may be predicated, and nothing was uploaded under it. Zeroing is the pass's load op, which
    // a deferred full clear of the same target replaces at no cost.
    const bool first_use = True(image.flags & ImageFlagBits::FirstUse);
    const bool pending_zero = first_use && True(image.flags & ImageFlagBits::StaleGuest) &&
                              True(image.flags & ImageFlagBits::CpuModified);
    if (invalidate && !first_use) {
        RestorePartialPages(image);
        image.flags &= ~(ImageFlagBits::CpuModified | ImageFlagBits::GpuModified |
                         ImageFlagBits::Overwritten);
        // Its contents are dropped for a full clear that is not recorded yet: until that or
        // another write is (NoteRecordedWrites), it holds nothing guest memory lacks.
        image.flags |= ImageFlagBits::GuestLoaded;
        if (False(image.flags & ImageFlagBits::Tracked)) {
            TrackImage(image, image_id);
        }
    } else {
        if (rt_prepare && pending_zero && image.aliased_images.empty()) {
            // A render target that waits to be zeroed: left as it is for its pass's load op
            // (ZeroPendingTargets, from GetFramebuffer); any other use zeroes it first.
            rt_zero_pending = true;
        } else {
            RefreshContents(image, image_id);
        }
        if (!image.aliased_images.empty()) {
            SynchronizeUsedAliases(image_id);
        }
    }
    if (is_modification) {
        PrepareSparseLayersWrite(image, written_base_layer, written_layers);
        // Every writer replaces an unwritten sparse image before it gets here.
        ASSERT_MSG(False(image.flags & ImageFlagBits::UnwrittenSparse) ||
                       True(image.flags & ImageFlagBits::Remapped),
                   "GPU write into unwritten sparse image {:#x}", image.gpu_addr);
        MarkModification(image);
        if (!rt_prepare) {
            // A copy, blit or DMA upload into it follows (no supersession evidence: it may
            // write part of the image or be declined). A render target's and a storage image's
            // write is known when the draw, clear or dispatch is recorded (NoteRecordedWrites).
            image.flags &= ~ImageFlagBits::GuestLoaded;
        }
    }
    if (!lru_touch) {
        return;
    }
    lru_cache.Touch(image.lru_index, frame_tick);
    image.lru_stamp = static_cast<u32>(frame_tick); // LruStamp
}

template <class P>
void TextureCache<P>::PrepareImageView(ImageViewId image_view_id, bool is_modification,
                                       bool invalidate) {
    if (!image_view_id) {
        return;
    }
    const ImageViewBase& image_view = slot_image_views[image_view_id];
    if (image_view.IsBuffer()) {
        return;
    }
    PrepareImage(image_view.image_id, is_modification, invalidate,
                 image_view.range.base.layer, image_view.range.extent.layers);
}

template <class P>
void TextureCache<P>::CopyImage(ImageId dst_id, ImageId src_id, std::vector<ImageCopy> copies) {
    Nx2Perf::BreakSite nx2_site{Nx2Perf::Counter::SiteTexAliasCopy};
    Image& dst = slot_images[dst_id];
    Image& src = slot_images[src_id];
    if (dst.info.astc_opaque != src.info.astc_opaque) {
        // BC1 and BC3 blocks differ in size, so the host can't copy between them; both hold the
        // same guest data, which is uploaded from guest memory instead.
        return;
    }
    const bool is_rescaled = True(src.flags & ImageFlagBits::Rescaled);
    if (is_rescaled) {
        ASSERT(True(dst.flags & ImageFlagBits::Rescaled));
        const bool both_2d{src.info.type == ImageType::e2D && dst.info.type == ImageType::e2D};
        const auto& resolution = Settings::values.resolution_info;
        for (auto& copy : copies) {
            copy.src_offset.x = resolution.ScaleUp(copy.src_offset.x);
            copy.dst_offset.x = resolution.ScaleUp(copy.dst_offset.x);
            copy.extent.width = resolution.ScaleUp(copy.extent.width);
            if (both_2d) {
                copy.src_offset.y = resolution.ScaleUp(copy.src_offset.y);
                copy.dst_offset.y = resolution.ScaleUp(copy.dst_offset.y);
                copy.extent.height = resolution.ScaleUp(copy.extent.height);
            }
        }
    }
    if (True(dst.flags & ImageFlagBits::SparseLayers)) {
        // Alias copies (e.g. compute-encoded blocks into a compressed array) land in host layers.
        std::vector<u32> layers;
        for (const ImageCopy& copy : copies) {
            for (s32 layer = 0; layer < copy.dst_subresource.num_layers; ++layer) {
                layers.push_back(static_cast<u32>(copy.dst_subresource.base_layer + layer));
            }
        }
        PrepareSparseLayersWrite(dst, layers);
    }
    const auto dst_format_type = GetFormatType(dst.info.format);
    const auto src_format_type = GetFormatType(src.info.format);
    if (src_format_type == dst_format_type) {
        if constexpr (HAS_EMULATED_COPIES) {
            if (!runtime.CanImageBeCopied(dst, src)) {
                return runtime.EmulateCopyImage(dst, src, copies);
            }
        }
        return runtime.CopyImage(dst, src, copies);
    }
    UNIMPLEMENTED_IF(dst.info.type != ImageType::e2D);
    UNIMPLEMENTED_IF(src.info.type != ImageType::e2D);
    if (runtime.ShouldReinterpret(dst, src)) {
        return runtime.ReinterpretImage(dst, src, copies);
    }
    // Layered cross-format copies go a layer at a time (upstream 3140648a66).
    for (const ImageCopy& copy : MakeImageCopyLayers(copies)) {
        UNIMPLEMENTED_IF(copy.dst_subresource.num_layers != 1);
        UNIMPLEMENTED_IF(copy.src_subresource.num_layers != 1);
        UNIMPLEMENTED_IF(copy.src_offset != Offset3D{});
        UNIMPLEMENTED_IF(copy.dst_offset != Offset3D{});

        const SubresourceBase dst_base{
            .level = copy.dst_subresource.base_level,
            .layer = copy.dst_subresource.base_layer,
        };
        const SubresourceBase src_base{
            .level = copy.src_subresource.base_level,
            .layer = copy.src_subresource.base_layer,
        };
        const SubresourceExtent dst_extent{.levels = 1, .layers = 1};
        const SubresourceExtent src_extent{.levels = 1, .layers = 1};
        const SubresourceRange dst_range{.base = dst_base, .extent = dst_extent};
        const SubresourceRange src_range{.base = src_base, .extent = src_extent};
        // A 4-byte colour image aliasing X8D24 depth is read and written as RGBA8 (its 24 bits).
        PixelFormat dst_format = GetAliasConversionFormat(dst.info.format, src.info.format);
        const PixelFormat src_format = GetAliasConversionFormat(src.info.format, dst.info.format);
        if (GetFormatType(src.info.format) == SurfaceType::DepthStencil &&
            GetFormatType(dst_format) == SurfaceType::ColorTexture &&
            BytesPerBlock(dst_format) == 4) {
            dst_format = PixelFormat::A8B8G8R8_UNORM;
        }
        const ImageViewInfo dst_view_info(ImageViewType::e2D, dst_format, dst_range);
        const ImageViewInfo src_view_info(ImageViewType::e2D, src_format, src_range);
        const auto [dst_framebuffer_id, dst_view_id] = RenderTargetFromImage(dst_id, dst_view_info);
        Framebuffer* const dst_framebuffer = &slot_framebuffers[dst_framebuffer_id];
        const ImageViewId src_view_id = FindOrEmplaceImageView(src_id, src_view_info);
        ImageView& dst_view = slot_image_views[dst_view_id];
        ImageView& src_view = slot_image_views[src_view_id];
        [[maybe_unused]] const Extent3D expected_size{
            .width = (std::min)(dst_view.size.width, src_view.size.width),
            .height = (std::min)(dst_view.size.height, src_view.size.height),
            .depth = (std::min)(dst_view.size.depth, src_view.size.depth),
        };
        const Extent3D scaled_extent = [is_rescaled, expected_size]() {
            if (!is_rescaled) {
                return expected_size;
            }
            const auto& resolution = Settings::values.resolution_info;
            return Extent3D{
                .width = resolution.ScaleUp(expected_size.width),
                .height = resolution.ScaleUp(expected_size.height),
                .depth = expected_size.depth,
            };
        }();
        UNIMPLEMENTED_IF(copy.extent != scaled_extent);

        runtime.ConvertImage(dst_framebuffer, dst_view, src_view);
    }
}

template <class P>
void TextureCache<P>::BindRenderTarget(ImageViewId* old_id, ImageViewId new_id) {
    if (*old_id == new_id) {
        return;
    }
    if (new_id) {
        const ImageViewBase& old_view = slot_image_views[new_id];
        if (True(old_view.flags & ImageViewFlagBits::PreemtiveDownload) &&
            False(slot_images[old_view.image_id].flags & (ImageFlagBits::Unbacked | ImageFlagBits::TrimmedLevels))) {
            auto& download = uncommitted_downloads.emplace_back();
            download.is_swizzle = true;
            download.object_id = old_view.image_id;
            download.queued_present = CohDir::QueuePresent();
            ImageBase& image = slot_images[old_view.image_id];
            image.coh_open_download = CohDir::settle;
            NoteFenceWrite(image.gpu_addr, image.guest_size_bytes);
        }
    }
    *old_id = new_id;
}

template <class P>
std::pair<FramebufferId, ImageViewId> TextureCache<P>::RenderTargetFromImage(
    ImageId image_id, const ImageViewInfo& view_info) {
    const ImageViewId view_id = FindOrEmplaceImageView(image_id, view_info);
    const ImageBase& image = slot_images[image_id];
    const bool is_rescaled = True(image.flags & ImageFlagBits::Rescaled);
    const bool is_color = GetFormatType(image.info.format) == SurfaceType::ColorTexture;
    const ImageViewId color_view_id = is_color ? view_id : ImageViewId{};
    const ImageViewId depth_view_id = is_color ? ImageViewId{} : view_id;
    Extent3D extent = MipSize(image.info.size, view_info.range.base.level);
    if (is_rescaled) {
        const auto& resolution = Settings::values.resolution_info;
        extent.width = resolution.ScaleUp(extent.width);
        if (image.info.type == ImageType::e2D) {
            extent.height = resolution.ScaleUp(extent.height);
        }
    }
    const u32 num_samples = image.info.num_samples;
    const auto [samples_x, samples_y] = SamplesLog2(num_samples);
    const FramebufferId framebuffer_id = GetFramebufferId(RenderTargets{
        .color_buffer_ids = {color_view_id},
        .depth_buffer_id = depth_view_id,
        .size = {extent.width >> samples_x, extent.height >> samples_y},
        .is_rescaled = is_rescaled,
    });
    return {framebuffer_id, view_id};
}

template <class P>
bool TextureCache<P>::IsFullClear(ImageViewId id, size_t index) {
    if (!id) {
        return true;
    }
    const ImageViewBase& image_view = slot_image_views[id];
    const ImageBase& image = slot_images[image_view.image_id];
    // The surface clip and scissor are in pixels; an MSAA view's size is in samples.
    const auto [samples_x, samples_y] = SamplesLog2(image.info.num_samples);
    const Extent3D size{image_view.size.width >> samples_x, image_view.size.height >> samples_y,
                        image_view.size.depth};
    const auto& regs = maxwell3d->regs;
    const auto& scissor = regs.scissor_test[0];
    if (image.info.resources.levels > 1 || image.info.resources.layers > 1) {
        // Images with multiple resources can't be cleared in a single call
        return false;
    }
    // A clear only reaches the render area, the surface clip's size.
    if (regs.surface_clip.width < size.width || regs.surface_clip.height < size.height) {
        return false;
    }
    if (regs.clear_control.use_scissor != 0) {
        // With a lower-left window origin the clear's scissor is flipped around the surface
        // clip's height (GetScissorState).
        const bool lower_left = regs.window_origin.mode !=
                                Tegra::Engines::Maxwell3D::Regs::WindowOrigin::Mode::UpperLeft;
        const s32 clip_height = static_cast<s32>(regs.surface_clip.height.Value());
        const s32 min_y = static_cast<s32>(scissor.min_y.Value());
        const s32 max_y = static_cast<s32>(scissor.max_y.Value());
        const s32 top = lower_left ? clip_height - max_y : min_y;
        const s32 bottom = lower_left ? clip_height - min_y : max_y;
        if (!(scissor.min_x == 0 && top <= 0 && scissor.max_x >= size.width &&
              bottom >= static_cast<s32>(size.height))) {
            return false;
        }
    }
    // Every aspect and channel of this attachment is cleared.
    const auto& clear = regs.clear_surface;
    bool full;
    if (index < NUM_RT) {
        full = index == clear.RT.Value() && clear.R && clear.G && clear.B && clear.A;
    } else {
        const SurfaceType type = GetFormatType(image_view.format);
        const bool has_depth = type == SurfaceType::Depth || type == SurfaceType::DepthStencil;
        const bool has_stencil =
            type == SurfaceType::Stencil || type == SurfaceType::DepthStencil;
        full = (!has_depth || clear.Z) &&
               (!has_stencil || (clear.S && regs.stencil_front_mask == 0xFF));
    }
    if (!full) {
        Nx2Perf::Add(Nx2Perf::Counter::FullClearDeniedAspect);
    }
    return full;
}

template <class P>
void TextureCache<P>::CreateChannel(struct Tegra::Control::ChannelState& channel) {
    VideoCommon::ChannelSetupCaches<TextureCacheChannelInfo>::CreateChannel(channel);
    const auto it = channel_map.find(channel.bind_id);
    auto* this_state = &channel_storage[it->second];
    const auto& this_as_ref = address_spaces[channel.memory_manager->GetID()];
    this_state->gpu_page_table = &gpu_page_table_storage[this_as_ref.storage_id * 2];
    this_state->sparse_page_table = &gpu_page_table_storage[this_as_ref.storage_id * 2 + 1];
}

/// Bind a channel for execution.
template <class P>
void TextureCache<P>::OnGPUASRegister([[maybe_unused]] size_t map_id) {
    gpu_page_table_storage.emplace_back();
    gpu_page_table_storage.emplace_back();
}

} // namespace VideoCommon
