// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: 2023 yuzu Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <array>
#include <optional>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <deque>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <span>
#include <type_traits>
// TODO: find out which don't require stable iters
#include <unordered_map>
#include <unordered_set>
#include "common/container/unordered_map.h"
#include "common/container/unordered_set.h"
#include <vector>
#include <boost/container/small_vector.hpp>
#include <boost/container/static_vector.hpp>
#include <queue>

#include "common/nx2_mem_profile.h"
#include "common/common_types.h"
#include "common/spin_recursive_mutex.h"
#include "common/hash.h"
#include "common/literals.h"
#include "common/lru_cache.h"
#include <ranges>
#include "common/scratch_buffer.h"
#include "common/slot_vector.h"
#include "video_core/texture_cache/pending_download.h"
#include "common/thread_worker.h"
#include "video_core/compatible_formats.h"
#include "video_core/control/channel_state_cache.h"
#include "video_core/delayed_destruction_ring.h"
#include "video_core/nx2_coh.h"
#include "video_core/nx2_coh_ingress.h"
#include "video_core/nx2_coh_census.h"
#include "video_core/nx2_coh_book.h"
#include "video_core/nx2_coh_book_landing.h"
#include "video_core/nx2_coh_book_feed.h"
#include "video_core/nx2_entry_check.h"
#include "video_core/nx2_inval_skip.h"
#include "video_core/engines/fermi_2d.h"
#include "video_core/surface.h"
#include "video_core/texture_cache/collector_limits.h"
#include "video_core/texture_cache/descriptor_table.h"
#include "video_core/texture_cache/framebuffer_index.h"
#include "video_core/texture_cache/image_base.h"
#include "video_core/texture_cache/image_info.h"
#include "video_core/texture_cache/image_view_base.h"
#include "video_core/texture_cache/nx2_move.h"
#include "video_core/texture_cache/render_targets.h"
#include "video_core/texture_cache/types.h"
#include "video_core/textures/texture.h"

namespace Tegra {
namespace Control {
struct ChannelState;
}
} // namespace Tegra

namespace Shader {
enum class TextureType : u32;
}

namespace VideoCommon {

struct ImageRowPlan;

using Tegra::Texture::TICEntry;
using Tegra::Texture::TSCEntry;
using VideoCore::Surface::PixelFormat;
using namespace Common::Literals;

/// EDEN_NX2_TC_CHURN=1: every 600 frames, what the created images are (shape, request) and why
/// no cached image was reused at their addresses (the image deleted there before, by reason;
/// images still there that the lookup skipped), deletions by reason and the idle resident images.
/// Diagnostics only.
inline bool TcChurnCensus() {
    static const bool on = [] {
        const char* const value = std::getenv("EDEN_NX2_TC_CHURN");
        return value != nullptr && value[0] == '1';
    }();
    return on;
}

/// EDEN_NX2_TC_OVERLAP_EVICT=<frames> (default 2, 0 = off): a render target made over older
/// images it can neither join nor alias deletes those it overwrites: last used at least that
/// many frames ago (never one used in the current frame) and sharing more guest bytes with it
/// than both images' padding (rows and tiles that hold no texel), single-level 2D images only.
/// One that was drawn into goes only when the book says that no more of its bytes are the newest than it has
/// padding (MostlyStale), and what it alone has is saved first; otherwise it stays for the collector. Games that
/// allocate each frame's targets from a transient heap whose offsets shift with the view (OoT:
/// ~12 targets, ~50 MiB a frame while the camera moves) otherwise leave every older generation
/// resident (2026-12-03: 46 GB in 9 minutes, the system's GPU memory limit, device lost).
/// An image made again where one of the same shape was deleted as overwritten (this way or by
/// the collector, among the last RecentEvictions such deletions) is marked Recurring: no new
/// target deletes it again, and the collector keeps it IdleFrames like an image that can be
/// loaded again (small images only: EDEN_NX2_TC_RECUR_MIB). Small placements that come back
/// are kept, as the cache did before. OoT's small
/// dynamic shadow maps take one of a handful of sizes each frame, also in a view that stands
/// still; deleting and remaking them cost ~6 images a frame there (heavy scene +0.3 ms,
/// 2026-12-04).
/// 2 frames, not 1: an image a descriptor still names every frame is used at most one frame ago
/// when the next frame's targets are made. OoT's light tables keep naming shadow maps of earlier
/// placements; deleted at 1 frame, each was made again (and cleared) every frame it was named.
inline u64 TcOverlapEvictFrames() {
    static const u64 frames = [] {
        const char* const value = std::getenv("EDEN_NX2_TC_OVERLAP_EVICT");
        return value != nullptr ? std::strtoull(value, nullptr, 10) : u64{2};
    }();
    return frames;
}

/// EDEN_NX2_TC_RECUR_MIB=<n> (default 1, 0 = any size): only images of at most n MiB guest size
/// are marked Recurring (EDEN_NX2_TC_OVERLAP_EVICT). The churn it is for is in shadow maps of
/// 40 KiB. Without a limit large targets at placements the game returns to stay for IdleFrames
/// too: OoT's heavy scene gains 0.06 ms (11.48 against 11.54, same session), but while the
/// camera moves device memory peaks at 8-10 GB instead of 5 and the 60 Hz share of frames over
/// 20 ms rises (turn 1.6 % against 0.4-0.6 %, walk 1.9 % against 0.5-0.7 %; 2026-12-04).
inline u64 TcRecurMib() {
    static const u64 mib = [] {
        const char* const value = std::getenv("EDEN_NX2_TC_RECUR_MIB");
        return value != nullptr ? (std::min)(std::strtoull(value, nullptr, 10), u64{1} << 20)
                                : u64{1};
    }();
    return mib;
}

/// EDEN_NX2_TC_RELOCATE (default 1, 0 = off): an image a new render target overwrites
/// (EDEN_NX2_TC_OVERLAP_EVICT) is not destroyed at once but parked for ParkFrames frames (at most
/// ParkBytes in all), and a new single-level 2D image of exactly its shape takes it over
/// instead of being made: the host image, its views and the framebuffers built on them stay.
/// OoT's per-frame targets keep their shapes while their addresses shift, so each takes over one
/// from two frames before. The image starts like a new one at its new address (nothing of the
/// old contents is used: zeroed, fully cleared or uploaded whole before its first use).
inline bool TcRelocate() {
    static const bool on = [] {
        const char* const value = std::getenv("EDEN_NX2_TC_RELOCATE");
        return value == nullptr || value[0] != '0';
    }();
    return on;
}

/// EDEN_NX2_FEEDBACK_EXACT (default on, =0 off): the depth feedback-loop check
/// (CheckFeedbackLoop) caches its answer per render targets and per "a view of this draw is of
/// the depth target's image" (found by FillImageViews in its walk) instead of per descriptor
/// table address and limit, which two draws with different textures share. Off: the cached
/// answer of the pass's first draw can stand for draws it is wrong for (MKW: 320 draws a frame
/// sampled the depth target without the barrier). The exact answers end 0.4-3.5 more render
/// passes a frame, at no measurable cost (late frames, margins and uncapped frame time equal).
inline bool FeedbackExact() {
    static const bool on = [] {
        const char* const value = std::getenv("EDEN_NX2_FEEDBACK_EXACT");
        return value == nullptr || value[0] != '0';
    }();
    return on;
}

/// EDEN_NX2_LT_REJECT_EARLY (default on, =0 off): a handle table element whose view the
/// descriptor writer binds as the null image (ImageView::TableBindable false: an unused entry
/// left over in the table, such as the colour target being rendered under a depth-compare table)
/// is rejected by FillImageViews right after its lookup: no full prepare (no alias copy; only
/// the LRU stamp and a CPU-written image's upload are kept) and no RT clip width check against
/// the render targets. The feedback-loop barrier check still sees it (its result is cached
/// across draws by serials only). Exact: nothing samples it.
inline bool LtRejectEarly() {
    static const bool on = [] {
        const char* const value = std::getenv("EDEN_NX2_LT_REJECT_EARLY");
        return value == nullptr || value[0] != '0';
    }();
    return on;
}

struct TileSpans; // util.h

struct ImageViewInOut {
    u32 index{};
    /// A storage image binding the shader writes, or, where the memory profile trims images
    /// (TextureCache::storage_read), any storage image binding: a trimmed image is replaced
    /// whole for it. (A bool as it always was: FillImageViews is profiled.)
    bool blacklist{};
    /// The shader writes it (what `blacklist` alone used to say): no rescaling, and an
    /// unwritten sparse image gets memory.
    bool written{};
    /// A texture binding the shader reads by texel or asks the size of, where the memory
    /// profile trims (TextureCache::fetch_whole): a trimmed sampled texture is replaced whole
    /// for it (not a trimmed sparse array: its GPU-written levels would be lost).
    bool fetched{};
    /// A handle table element (light tables): FillImageViews reuses the view of a table
    /// element before it with the same index.
    bool table{};
    /// A table element's descriptor: the type it samples and whether it depth-compares.
    bool table_depth{};
    Shader::TextureType table_type{};
    /// A table element whose view the descriptor writer replaces by the null image (the view
    /// lacks the type, or a depth compare would read a view that cannot compare), set by
    /// FillImageViews (EDEN_NX2_LT_REJECT_EARLY): no full prepare, no RT clip width check.
    bool rejected{};
    ImageViewId id{};
    // Raw TIC min_lod_clamp and mip_lod_bias, set by FillImageViews; the sampler applies them.
    u16 tic_min_lod_clamp{};
    u16 tic_mip_lod_bias{};
    /// Of a texture binding of one element that is only sampled or gathered, neither read by texel nor asked for its size: its sampler, whose limits say which levels
    /// can be read (GatherForBook). Else none.
    SamplerId only_sampled{};
};

struct AsyncDecodeContext {
    ImageId image_id;
    Common::ScratchBuffer<u8> decoded_data;
    boost::container::small_vector<BufferImageCopy, 16> copies;
    std::mutex mutex;
    std::atomic_bool complete;
    bool cancelled{}; ///< The image was deleted meanwhile: drop the result (GPU thread only).
};

using TextureCacheGPUMap = ::Common::unordered_map<u64, std::vector<ImageId>, Common::IdentityHash<u64>>;

class TextureCacheChannelInfo : public ChannelInfo {
public:
    TextureCacheChannelInfo() = delete;
    TextureCacheChannelInfo(Tegra::Control::ChannelState& state) noexcept;
    TextureCacheChannelInfo(const TextureCacheChannelInfo& state) = delete;
    TextureCacheChannelInfo& operator=(const TextureCacheChannelInfo&) = delete;

    DescriptorTable<TICEntry> graphics_image_table;
    DescriptorTable<TSCEntry> graphics_sampler_table;
    DescriptorTable<TICEntry> compute_image_table;
    DescriptorTable<TSCEntry> compute_sampler_table;

    // TODO: still relies on bad iterators :(
    std::unordered_map<TICEntry, ImageViewId> image_views;
    std::unordered_map<TSCEntry, SamplerId> samplers;

    ::Common::unordered_map<u32, SamplerId> sampler_ids;
    ::Common::unordered_map<u32, ImageViewId> image_view_ids;

    TextureCacheGPUMap* gpu_page_table = nullptr;
    TextureCacheGPUMap* sparse_page_table = nullptr;
};

template <class P>
class TextureCache : public VideoCommon::ChannelSetupCaches<TextureCacheChannelInfo> {
    /// Address shift for caching images into a hash table
    static constexpr u64 YUZU_PAGEBITS = 20;

    /// Enables debugging features to the texture cache
    static constexpr bool ENABLE_VALIDATION = P::ENABLE_VALIDATION;
    /// Implement blits as copies between framebuffers
    static constexpr bool FRAMEBUFFER_BLITS = P::FRAMEBUFFER_BLITS;
    /// True when some copies have to be emulated
    static constexpr bool HAS_EMULATED_COPIES = P::HAS_EMULATED_COPIES;
    /// True when the API can provide info about the memory of the device.
    static constexpr bool HAS_DEVICE_MEMORY_INFO = P::HAS_DEVICE_MEMORY_INFO;
    /// True when the API can do asynchronous texture downloads.
    static constexpr bool IMPLEMENTS_ASYNC_DOWNLOADS = P::IMPLEMENTS_ASYNC_DOWNLOADS;

    static constexpr size_t UNSET_CHANNEL{(std::numeric_limits<size_t>::max)()};

#ifdef YUZU_LEGACY
    static constexpr s64 TARGET_THRESHOLD = 3_GiB;
#else
    static constexpr s64 TARGET_THRESHOLD = 4_GiB;
#endif

    // Periodic statistics (TickFrame).
    u64 gc_deletes{};
    u64 gc_costly_deletes{};
    u64 gc_short_idle{}; ///< Idle for ShortIdleFrames, not yet for IdleFrames
    u64 gc_download_deletes{}; ///< Evictions that downloaded the image first (a full GPU wait)
    u64 async_decodes_queued{};
    u64 images_created{};
    u64 images_uploaded{};   ///< Image contents uploaded from guest memory (last 600 frames)
    u64 uploaded_bytes{};    ///< Guest bytes those uploads read
    u64 largest_upload{};    ///< Largest of them
    u64 layer_uploads{};     ///< Of them, uploads of only the written layers
    u64 zero_cleared_images{}; ///< Sparse images cleared on the GPU where unwritten, not uploaded
    u64 zero_cleared_bytes{};  ///< Unwritten guest bytes those would have read
    // Per run: images created without memory and what was lost to that.
    u64 created_sparse_layers{};    ///< SparseLayers images
    u64 created_unwritten_sparse{}; ///< UnwrittenSparse images
    u64 created_unbacked{};         ///< Other unbacked images (too big to back)
    u64 omitted_written_layers{};   ///< Written layers of SparseLayers images left without memory
    u64 unbacked_views{};           ///< Views of unbacked images (not SparseLayers)
    u64 unbacked_written_views{};   ///< Of them, of images over written sparse blocks
    u64 unnotified_sparse_layers{}; ///< Layers found written without a write notification
    u64 unnotified_unwritten{};     ///< UnwrittenSparse images found written that way
    u64 gpu_write_sparse_layers{};  ///< Layers given memory for a GPU write (copy, render)
    u64 untrimmed_replacements{};   ///< Trimmed arrays replaced whole (another image over them)
    u64 untrimmed_texture_replacements{}; ///< Of them, sampled textures (not sparse arrays)
    bool native_thresholds_applied{};
    u64 native_critical_memory{};
    u64 native_expected_memory{};
    u64 budget_check_frames{};
    u64 astc_opaque_images{};
    u64 astc_alpha_images{};
    std::vector<u8> astc_scan_buffer;
    u64 images_deleted{};
    std::map<u64, std::pair<u32, GPUVAddr>> created_shapes;
    /// Memory census (common/nx2_mem_census.h), built on the census worker from a per-image copy
    /// the frame thread makes: `memcensus {json}` lines at the first tick, every
    /// 600 frames (before the 600-frame log resets its counters), every 250 ms in the first 15 s,
    /// after a large image or sparse bind, and when the footprint or the device memory grew
    /// 512 MiB past the last line. Called once per TickFrame; a noinline noexcept call keeps
    /// TickFrame's control flow (PGO profile) unchanged.
    [[gnu::noinline]] void MemCensusTick() noexcept;
    /// Level 2, every 60 frames: tile census of the SparseLayers arrays on the census worker
    /// (`memcensus_tiles` line): mapped tile bytes per mip now and peak this run, 4 MiB-block
    /// written bytes, bound bytes, approximate orphan tiles, map/unmap requests per frame.
    void MemCensusTiles(u64 frame) noexcept;
    /// `memcensus_upload` line for an upload staging request of 64 MiB or more (size check inside:
    /// a noinline noexcept call keeps the callers' control flow).
    [[gnu::noinline]] void NoteBigUpload(const typename P::Image& image, u64 size, int site) noexcept;
    u64 census_tile_maps_last{};
    u64 census_tile_unmaps_last{};
    u64 census_tile_frame_last{};
    std::shared_ptr<std::map<u64, std::array<u64, 16>>> census_tile_peaks =
        std::make_shared<std::map<u64, std::array<u64, 16>>>();
    u64 census_frames{};
    u64 census_phys_logged{};
    u64 census_metal_logged{};
    struct CensusState {
        u64 metal_alloc_peak{}; ///< Worker only
    };
    std::shared_ptr<CensusState> census_state = std::make_shared<CensusState>();
    u64 census_staging_logged{};
    std::chrono::steady_clock::time_point census_start{};
    std::chrono::steady_clock::time_point census_last{};
    // Last 600 frames (TickFrame's log).
    u64 overlap_evictions{};   ///< EDEN_NX2_TC_OVERLAP_EVICT: images a new render target overwrote
    u64 gc_superseded{};       ///< Collector: GPU-written images dropped, newer writes over them
    u64 images_relocated{};    ///< EDEN_NX2_TC_RELOCATE: new images that took over a parked one
    u64 images_recurring{};    ///< EDEN_NX2_TC_OVERLAP_EVICT: new images marked Recurring
    /// EDEN_NX2_TC_OVERLAP_EVICT: where it deleted images lately and what they were (a ring).
    struct RecentEviction {
        DAddr cpu_addr;
        u64 shape; ///< EvictionShape
    };
    static constexpr size_t RecentEvictions = 1024;
    std::array<RecentEviction, RecentEvictions> recent_evictions{};
    size_t recent_evictions_next = 0;
    size_t recent_evictions_used = 0;
    [[nodiscard]] static u64 EvictionShape(const ImageInfo& info) noexcept {
        return (u64{static_cast<u32>(info.format)} << 40) | (u64{info.size.width} << 20) |
               u64{info.size.height};
    }
    /// An overwritten image goes (overlap eviction, or the collector's superseded ones).
    void NoteEvicted(const ImageBase& image) noexcept {
        recent_evictions[recent_evictions_next] = {image.cpu_addr, EvictionShape(image.info)};
        recent_evictions_next = (recent_evictions_next + 1) % RecentEvictions;
        recent_evictions_used = (std::min)(recent_evictions_used + 1, RecentEvictions);
    }
    /// EDEN_NX2_TC_RELOCATE: overwritten images taken out of the cache (UnlinkImage), with the
    /// frame they were parked in; TickFrame destroys those older than ParkFrames.
    struct ParkedImage {
        ImageId id;
        u64 frame;
        u64 bytes;
    };
    std::vector<ParkedImage> parked_images;
    u64 parked_bytes{};
    static constexpr u64 ParkFrames = 2;
    static constexpr u64 ParkBytes = 256_MiB;
    /// TcChurnCensus: reasons for DeleteImage (churn_reason, set by the deleting site).
    enum ChurnReason : u8 {
        ChurnOther,
        ChurnGc,
        ChurnUnmap,
        ChurnJoined,
        ChurnJoinIgnored,
        ChurnUnwrittenSparse,
        ChurnOverlapEvict,
        ChurnReasonCount
    };
    static constexpr size_t ChurnRequestCount = 4; ///< ImageRequest values
    struct ChurnShape {
        u32 count{};
        std::array<u32, ChurnRequestCount> requests{};
        std::array<u32, ChurnReasonCount> redo{}; ///< Created where an image was deleted before
        u32 coexist{};          ///< Created with other images left at the same address
        u32 coexist_remapped{}; ///< ... one of them Remapped (the lookup skips those)
        u32 coexist_same{};     ///< ... one of them with the same format and size
        u32 joined{};           ///< Created over overlaps it absorbed
        u32 aliased{};          ///< ... with alias overlaps
        u32 bad_overlap{};      ///< ... with bad overlaps (kept beside it)
        u32 overlaps{};         ///< Overlapping images found (sum)
        u32 fake_cpu{};         ///< Without a device address (InsertImage's invalid space)
        u32 evicted{};          ///< Images it overwrote and deleted (sum)
        u32 relocated{};        ///< Took over an overwritten image (EDEN_NX2_TC_RELOCATE)
        std::unordered_set<GPUVAddr> addrs;
        GPUVAddr min_addr = ~GPUVAddr{};
        GPUVAddr max_addr{};
        std::vector<std::pair<GPUVAddr, DAddr>> samples;
    };
    std::map<u64, ChurnShape> churn_shapes;
    ::Common::unordered_map<GPUVAddr, u8> churn_deleted_at; ///< Last deletion's reason (run)
    std::array<u32, ChurnReasonCount> churn_deletes{};      ///< Deletions by reason (600 frames)
    u8 churn_reason = ChurnOther;
    u32 churn_detail_left = 48; ///< "TC evict"/"TC texture" lines left in this 600-frame period

    static constexpr s64 DEFAULT_EXPECTED_MEMORY = 1_GiB + 125_MiB;
    static constexpr s64 DEFAULT_CRITICAL_MEMORY = 1_GiB + 625_MiB;
    static constexpr size_t GC_EMERGENCY_COUNTS = 2;

    using Runtime = typename P::Runtime;
    using Image = typename P::Image;
    using ImageAlloc = typename P::ImageAlloc;
    using ImageView = typename P::ImageView;
    using Sampler = typename P::Sampler;
    using Framebuffer = typename P::Framebuffer;
    using AsyncBuffer = typename P::AsyncBuffer;
    using BufferType = typename P::BufferType;

    static constexpr u32 LayerUploadMinSize = 64U << 20;
    /// Upload scratch above ScratchKeepBytes is released after ScratchIdleFrames without a use
    /// that large; above LargeScratchCapacity at the end of each frame.
    static constexpr size_t ScratchKeepBytes = Common::ScratchDetail::MapBytes;
    static constexpr u64 ScratchIdleFrames = 60;
    static constexpr size_t LargeScratchCapacity = 64U << 20;

    /// Large layered images whose refresh can decode only the layers written since the last one.
    [[nodiscard]] bool UploadsByLayer(const ImageBase& image) const noexcept;

    /// Records the layers a write of the image's bytes [begin, end) touches.
    void MarkLayersWritten(Image& image, u64 begin, u64 end);

    /// Uploads the image's dirty layers. False when it needs a full upload instead.
    bool UploadWrittenLayers(Image& image);

    /// Gives the written layers of a SparseLayers image memory and uploads them.
    void RefreshSparseLayers(Image& image);

    /// SparseLayers images with memory by tile (Image::UsesSparseTiles): notes the pages
    /// of a write or remap for RefreshSparseTiles. Out of line and noexcept: MarkLayersWritten's
    /// callers are profiled.
    [[gnu::noinline]] void NoteTileWrite(Image& image, u64 begin, u64 end) noexcept;
    /// RefreshSparseLayers for such an image: of the ranges written since the last upload, the
    /// parts the game maps memory at (the device page map) get tiles and are uploaded; the tiles
    /// under the parts it maps nothing at are marked, and unbound once they pass the slack
    /// (Common::MemProfile sparse_tile_slack).
    /// With `only`: of these layers, at once whatever the staging budget has room for; the others stay due.
    void RefreshSparseTiles(Image& image, std::span<const u32> only = {});
    /// Splits [begin, end) (offsets from the image start) by the device page map.
    void SplitByMapping(const ImageBase& image, u64 begin, u64 end,
                        std::vector<std::pair<u64, u64>>& mapped,
                        std::vector<std::pair<u64, u64>>& unmapped) const;
    /// EDEN_NX2_SPARSE_TILES_VERIFY=1, every 600 frames: every page the game maps in such an
    /// image must lie under tiles with memory; logs the tiles that have none.
    [[gnu::noinline]] void VerifySparseTiles() noexcept;
    /// With the 30-frame budget refresh (out of line and noexcept: TickFrame is profiled): at a
    /// new memory pressure warning the images by tile give up the tiles the game has unmapped.
    /// (The collector's thresholds are not touched by pressure.)
    [[gnu::noinline]] void ApplyMemoryPressure() noexcept;
    u64 pressure_events_seen{};
    bool tile_unbind_due{}; ///< A refresh was over the tile slack and could not unbind yet
    bool tile_pressure_due{}; ///< A pressure warning has unmapped tiles left to unbind
    /// A tile bind found no device memory at this frame_tick (0: none): see NoteTileOutOfMemory.
    u64 tile_oom_frame{};
    u64 tile_oom_limit{}; ///< Its clamp of the collector's thresholds
    void NoteTileOutOfMemory(const Image& image) noexcept;
    /// JoinImages' MakeShrinkImageCopies with the host levels of a trimmed source. Out of line:
    /// JoinImages is profiled, one call stands for the other.
    [[gnu::noinline]] boost::container::small_vector<ImageCopy, 16> JoinShrinkCopies(
        const ImageBase& new_image, const ImageInfo& new_info, const ImageBase& overlap,
        SubresourceBase base, u32 up_scale, u32 down_shift);
    u64 verify_shared{}; ///< VerifyTileContents: spans of tiles on a shared slot (per pass)
    /// The guest byte spans of an image's host tiles (util.h), and refreshes that held remaps.
    TileSpans MakeTileSpans(const Image& image);
    u64 tile_remaps_held{};
    u64 tile_shared_upload_bytes{}; ///< Guest bytes left to another tile's upload (this run)
    /// The backing key function of an image with shared tile memory (Image::BindTilesAliased).
    std::function<u64(u32, u32, u32, u32)> MakeTileKey(const Image& image);
    /// The verifier's readback of sampled spans; returns how many differ from guest memory.
    u64 VerifyTileContents(Image& image, std::span<const std::pair<u64, u64>> mapped,
                           u64& checked);
    u64 tile_uploads{};      ///< Per 600 frames: RefreshSparseTiles batches uploaded
    u64 tile_upload_bytes{}; ///< Guest bytes in them
    u64 tile_unbound_bytes{}; ///< Per run: tile memory unbound after the game unmapped it

    /// SparseLayers and UnwrittenSparse images: marks what was written to their sparse blocks
    /// since the last check without the texture cache being told (see Nx2SparseWriteGeneration).
    void CheckSparseWrites(Image& image);

    /// SparseLayers images about to be written on the GPU (copies, render targets, storage
    /// writes): gives the `layers` without memory some and uploads them first, as a backed image
    /// would hold them, and those the last refresh left over. Layers past the image's are ignored.
    /// @param clears A full clear follows that may still be skipped: nothing due is loaded, and no mark goes.
    void PrepareSparseLayersWrite(Image& image, std::span<const u32> layers, bool clears = false);
    /// The layers were uploaded whole: they are not due any more.
    void ForgetLayers(Image& image, std::span<const u32> layers);

    /// A staging buffer for an image upload, within the staging budget (Common::MemProfile
    /// staging_budget, kept by the runtime's staging pool): while `bytes` more would go over it,
    /// first waits for staging whose work is submitted; with only the current tick's staging
    /// outstanding that tick is submitted first, unless a draw or dispatch is being set up.
    /// Out of line: its callers' control flow is profiled.
    [[gnu::noinline]] auto UploadStaging(size_t bytes)
        -> decltype(std::declval<Runtime&>().UploadStagingBuffer(size_t{}));
    /// For an upload that takes its staging buffer first and reads guest memory into it after
    /// that: that read may submit (a pending direct write to the bytes), and the buffer, noted in
    /// the tick submitted, would count as free before the copy out of it has run. A record window
    /// (Scheduler::RecordedTick), open from before the buffer is taken until its copy is recorded,
    /// lifts the note; it nests in a draw's or dispatch's own. Makes room in the staging budget as
    /// UploadStaging does, before it opens (the budget can't submit inside one): the buffer comes
    /// from the runtime.
    class StagingWindow {
    public:
        [[gnu::noinline]] StagingWindow(TextureCache& cache, size_t bytes);
        ~StagingWindow();
        StagingWindow(const StagingWindow&) = delete;
        StagingWindow& operator=(const StagingWindow&) = delete;

    private:
        Runtime& runtime;
    };
    /// Before the StagingWindow of an image the GPU decodes: lands the bytes its upload reads
    /// (ReadBlock flushes) at once. Inside the window every page of it that the GPU wrote in this
    /// tick would submit and wait again.
    void LandDecodeSource(const Image& image);
    /// The staging budget in bytes: layer uploads are batched to fit it.
    [[nodiscard]] u64 StagingBudget() const noexcept;
    /// Makes room in the staging budget for `bytes` as UploadStaging does. False when there is
    /// none to be had now: an upload that can wait for the image's next use does.
    [[nodiscard]] bool ReserveStaging(size_t bytes);
    u64 staging_deferrals{}; ///< Per run: uploads put off for want of room in the budget

public:
    /// Set by the pipelines from the first command a submit would lose (geometry buffer binds,
    /// the descriptor queue) until the draw or dispatch is recorded: nothing may submit then.
    bool draw_setup_in_progress{};
    /// The memory profile trims images: the pipelines flag every storage image binding, also
    /// those only read (ImageViewInOut::blacklist).
    const bool storage_read = Common::MemProfile::Get().sparse_array_trim != 0 ||
                              Common::MemProfile::Get().sampled_trim != 0;
    /// The texture bindings the shader reads by texel or asks the size of
    /// (TextureDescriptor::is_fetched) are flagged (ImageViewInOut::fetched).
    const bool fetch_whole = storage_read;

private:

    /// PrepareSparseLayersWrite for `count` layers from `base` (-1: to the last).
    void PrepareSparseLayersWrite(Image& image, s32 base, s32 count, bool clears = false);

    /// Image::BindLayers, with the memory it binds counted in total_used_memory.
    std::vector<u32> BindSparseLayers(Image& image, std::span<const u32> layers);

    /// Uploads `layers` of the image from guest memory, in batches within the staging budget.
    /// With `may_defer` it stops before a batch the budget has no room for (a dispatch is being
    /// set up, so the staging in flight can be neither submitted nor waited for). Returns how
    /// many of `layers`, from the first on, it uploaded.
    size_t UploadLayers(Image& image, std::span<const u32> layers, bool may_defer = false);

    struct PendingUnswizzle {
        ImageId image_id;
        VideoCommon::ImageInfo info;
        size_t current_offset = 0;
        size_t total_size = 0;
        AsyncBuffer staging_buffer;
        size_t last_submitted_offset = 0;
        size_t bytes_per_slice;
        bool initialized = false;
    };

    struct BlitImages {
        ImageId dst_id;
        ImageId src_id;
        PixelFormat dst_format;
        PixelFormat src_format;
    };

public:
    explicit TextureCache(Runtime&, Tegra::MaxwellDeviceMemoryManager&);

    /// Notify the cache that a new frame has been queued
    void TickFrame();

    /// Return a constant reference to the given image view id
    [[nodiscard]] const ImageView& GetImageView(ImageViewId id) const noexcept;

    /// An image or a buffer can land while an operation is set up: by the load of another image, or as its buffers are
    /// bound. Then its written images are looked at once more before it takes its number, or what landed would be read over
    /// what it writes. `views`: those written are looked at; `targets`: the bound render targets too.
    void LookAgain(std::span<const ImageViewInOut> views, bool targets);

    /// Return a reference to the given image view id
    [[nodiscard]] ImageView& GetImageView(ImageViewId id) noexcept;

    /// Get the imageview from the graphics descriptor table in the specified index
    [[nodiscard]] ImageView& GetImageView(u32 index) noexcept;

    /// Mark an image as modified from the GPU
    void MarkModification(ImageId id) noexcept;

    /// A shader writes `view` (storage image): its layers of a SparseLayers image get memory first.
    void MarkModification(const ImageViewBase& view);

    /// Fill image_view_ids with the graphics/compute images in indices
    void FillImageViews(std::span<ImageViewInOut> views, bool compute, bool blacklist = true);

    /// Handle feedback loops during draws.
    void CheckFeedbackLoop(std::span<const ImageViewInOut> views);

    /// RT clip width, before a draw's UpdateRenderTargets(false): the image and
    /// subresource each render target takes at its clip width (the one the lookup would pick,
    /// or the one bound) against the draw's sampled views. A target whose level and layer
    /// ranges both intersect a sampled view of the same image is blocked for good
    /// (rt_clip_feedback_blocked) and marked dirty: the lookup then takes its register shape at
    /// the point it would with the rule off. Read-only otherwise. Counts
    /// rt_clip_width_feedback_{overlap,disjoint}, rt_clip_width_blocked.
    void RtClipWidthPreCheck(std::span<const ImageViewInOut> views);

    /// The guest range under a view: its image, or its buffer range (draw-prep verify).
    [[nodiscard]] std::pair<GPUVAddr, u64> ViewGuestRange(ImageViewId id) const noexcept;

    /// Get the sampler from the graphics/compute descriptor table in the specified index
    Sampler* GetSampler(u32 index, bool compute);

    /// Get the sampler id from the graphics/compute descriptor table in the specified index
    SamplerId GetSamplerId(u32 index, bool compute);

    /// Return a constant reference to the given sampler id
    [[nodiscard]] const Sampler& GetSampler(SamplerId id) const noexcept;

    /// Return a reference to the given sampler id
    [[nodiscard]] Sampler& GetSampler(SamplerId id) noexcept;

    /// Refresh the state for graphics/compute image view and sampler descriptors
    void SynchronizeDescriptors(bool compute);

    /// Updates the Render Targets if they can be rescaled
    /// @retval True if the Render Targets have been rescaled.
    bool RescaleRenderTargets();

    /// Update bound render targets and upload memory if necessary
    /// @param is_clear True when the render targets are being used for clears
    /// @param writes_depth_stencil False when the draw cannot write its depth/stencil target
    ///        (WritesDepthStencil): the target is not marked modified (EDEN_NX2_DS_READONLY_NOMOD)
    /// @param predicated True when the GPU may still skip the clear (host conditional rendering):
    ///        no target's old contents may be dropped for it
    void UpdateRenderTargets(bool is_clear, bool writes_depth_stencil = true,
                             bool predicated = false);
    /// The clear UpdateRenderTargets(true) prepared is recorded: the targets it covers whole have new contents.
    /// Only now their old marks go and they take their count back (gate rule 4).
    void CommitFullClears();

    /// Unbuilt-pipeline draw skip: the targets of `slot_mask` (colour slots 0-7, bit 8 the
    /// depth/stencil target; bound by the last UpdateRenderTargets(false)) were written by a
    /// recorded draw. Stamps the levels of views over all layers of their image
    /// (ImageBase::drawn_levels_*).
    void NoteDrawn(u32 slot_mask);

    /// The draw, clear or dispatch is over, recorded or not: what its descriptors marked for writing is not the next one's.
    void StorageWritesDone() noexcept {
        storage_writes_pending.clear();
    }

    /// Unbuilt-pipeline draw skip: the draw whose targets TargetDrawnRejects looked up last was
    /// dropped; `slot_mask` (as NoteDrawn's) are the targets it would have written. Stamps their
    /// images (ImageBase::skipped_tick) for the guest readback count (DownloadMemory).
    void NoteSkipped(u32 slot_mask);

    /// The drawn-target history of `image`: `levels` written in this frame.
    void StampDrawn(ImageBase& image, u32 levels);

    /// Unbuilt-pipeline draw skip, called by a guest clear under the cache's lock after
    /// For the book's operation (renderer_vulkan/vk_book_op.h): the images it uses; the one with this handle.
    void GatherForBook(std::span<const ImageViewInOut> views, bool draw, CohBook::Feed::OpGather& out, bool masked); ///< `masked`: a draw of a pipeline, whose colour mask counts
    [[nodiscard]] Image* BookImage(u64 handle, DAddr device, u64 size);
    [[nodiscard]] bool WindowImageOutput(std::span<const ImageViewInOut> views, bool draw, DAddr device, u64 size);
    void BookCount(DAddr device, u64 size, s32 delta);
    [[nodiscard]] bool BookAllClosed(std::span<const u64> pages);
    /// The page is to be opened by force (RasterizerVulkan::TryForceOpen).
    void BookGiveUp(DAddr page);
    /// `readable`: a copy out of it may still be recorded.
    void BookLeaves(Image& image, bool readable = true);
    /// Whether the image has bytes that a load from memory would not give back.
    [[nodiscard]] static bool NoLoadBrings(const Image& image) noexcept {
        const bool drawn = True(image.flags & ImageFlagBits::GpuModified), brings_none = CohBook::Feed::NoLoadBrings(reinterpret_cast<u64>(image.Handle()), drawn);
#ifdef NX2_COH_DIAG
        CohBook::Feed::CompareDrawn(drawn, brings_none);
#endif
        return brings_none;
    }
    /// Whether a copy is better made on the chip: the image has what memory has not, or it was drawn and the chip's copy is still the newest in every byte. That is the book's to say, not
    /// GpuModified's: a save that landed clears the flag and takes nothing from the chip. A choice of the way only; what the copy reads is brought up to date in any case.
    [[nodiscard]] static bool ChipHasIt(const Image& image) noexcept {
        if constexpr (requires { image.book_view; }) {
            if (image.modification_tick != 0 && image.book_view.Clean()) return true;
        }
        return NoLoadBrings(image);
    }
    void RefreshForBook(Image& image);
    [[nodiscard]] bool LoadIsDue(Image& image, u64 lo, u64 hi);
    void TellPutOff(Image& image);
    [[nodiscard]] bool BookMoves(Image& image);
    /// EDEN_NX2_BOOK=decide: saves of views that have left go on; a forced opening waits for one.
    void BookSavesGoOn() {
        if constexpr (requires { runtime.book_saves; }) if (runtime.book_saves) runtime.book_saves->Frame();
    }
    /// A core that waits for a page can wait for a save nobody has sent: one of a view that has left (no fence knows it), or a download whose fence is
    /// still to come. Whoever answers it hands the open command list over then (FenceManager::SignalLanded). Recorder.
    [[nodiscard]] bool SavesLieOpen() const {
        if constexpr (requires { runtime.book_saves; }) if (runtime.book_saves && runtime.book_saves->LieOpen()) return true;
        return HasUncommittedFlushes();
    }
    /// The clear that is accepted next: its rectangle in host texels of the first level it reaches. None: its bytes cannot be named.
    std::optional<std::array<s32, 4>> book_clear;
    void BookClears(Image& image, const CohBook::Feed::Reaches& view);
    void GatherClearForBook(u32 targets, CohBook::Feed::OpGather& out);
    /// A colour target whose mask is 0 is bound, but no draw writes it, whatever its build or its count says later. The door and the acceptance both ask
    /// this, so they name the same targets. (Only for a recorded draw: a clear and the host's own blit, DrawTexture, do not go by the mask.)
    [[nodiscard]] bool BookDrawsTarget(u32 slot) const noexcept {
        return slot >= NUM_RT || maxwell3d->regs.color_mask[maxwell3d->regs.color_mask_common ? 0 : slot].raw != 0;
    }
    /// Whether BookClears can name every byte a clear of the bound targets writes: the colour one of slot `color` (-1: none), and depth and stencil.
    [[nodiscard]] bool BookNamesClears(s32 color, bool depth) const;
    /// Whether a clear of the framebuffer's area reaches all of each cleared target (bit NUM_RT: depth). The area is the smallest of the surface clip
    /// and of all bound targets: a larger one keeps its rest, and the book must not hear that the clear wrote it.
    [[nodiscard]] bool ClearReachesAll(u32 cleared, u32 width, u32 height) const;
    [[nodiscard]] static bool BookNamesClear(const Image& image) {
        const ImageInfo& info = image.info;
        return info.type == ImageType::e2D && info.num_samples == 1 && info.block.depth == 0 && False(image.flags & ImageFlagBits::Rescaled);
    }
    [[nodiscard]] Runtime& BookRuntime() noexcept {
        return runtime;
    }
    /// UpdateRenderTargets(true): the bound target `slot` (colour slot, or NUM_RT for
    /// depth/stencil) was cleared over a `width` x `height` area of `layers` layers from layer 0.
    /// Stamps its image (ImageBase::cleared_tick) when that covers all of level 0.
    void NoteCleared(u32 slot, u32 width, u32 height, u32 layers);

#ifdef NX2_COH_DIAG
    /// Every clear of the bound target `slot`, also of a part (as NoteCleared, for DiagKeptTarget).
    void DiagNoteClear(u32 slot, const ImageBase::DiagClear& clear);
    /// The history and this frame's clears of the image TargetDrawnRejects(index) just looked up,
    /// for the "unbuiltkeep" line (vk_pipeline_cache.cpp).
    [[nodiscard]] std::string DiagKeptTarget(u32 index);
#endif

    /// Unbuilt-pipeline draw skip, before the draw's UpdateRenderTargets(false): whether the
    /// target `index` (colour slot, or NUM_RT for depth/stencil) it will bind was written by a
    /// draw in the previous frame (NoteDrawn: the target is redrawn every frame), was fully
    /// cleared earlier in this frame (NoteCleared: it is rewritten every frame, not a cache
    /// updated in parts) and was never read back by the guest. The bound view
    /// when the render targets are not dirty, else a lookup-only FindImage accepted only for an
    /// exact image; never 0 when the target is not certain, for a view over part of the
    /// layers or more than one level, and for a 3D image. Looks up only (no image is made).
    /// 0: it was. Else every reason that applies (DrawnReject).
    [[nodiscard]] u32 TargetDrawnRejects(u32 index);

    enum DrawnReject : u32 {
        DrawnRtCount = 1U << 0,         ///< slot past rt_control.count
        DrawnClipHit = 1U << 2,         ///< bound target is a clip-width hit
        DrawnNoView = 1U << 3,          ///< no bound view / no target in the registers
        DrawnPartialView = 1U << 4,     ///< view over part of the layers or several levels
        DrawnDirtyClipShape = 1U << 5,  ///< dirty: the lookup would try a clip-width shape
        DrawnDirtyNotFound = 1U << 6,   ///< dirty: no existing image (the bind would make one)
        DrawnDirtyNotExact = 1U << 7,   ///< dirty: the image found is not exactly the target
        Drawn3DLevel = 1U << 8,         ///< 3D image or level out of range
        DrawnGuestRead = 1U << 9,       ///< read back (forced_flushed, dma_downloaded)
        DrawnNoHistoryClean = 1U << 10, ///< bound target not written last frame
        DrawnNoHistoryDirty = 1U << 11, ///< looked-up target not written last frame
        DrawnNotCleared = 1U << 12,     ///< target not fully cleared earlier this frame
    };
    static constexpr u32 NUM_DRAWN_REJECTS = 13;

    /// Find a framebuffer with the currently bound render targets
    /// UpdateRenderTargets should be called before this
    Framebuffer* GetFramebuffer();
    /// The framebuffer of the draw just recorded, null if the targets changed since. Only looks: GetFramebuffer can clear.
    const Framebuffer* PaperFramebuffer() const {
        return last_framebuffer_id && last_framebuffer_serial == render_targets_serial ? &slot_framebuffers[last_framebuffer_id] : nullptr;
    }
    /// What the operation under way writes, as CohCommitWrites tells it: a draw's colour targets, or the storage images.
    template <class F>
    void PaperOutputs(bool draw, F&& f) {
        for (u32 slot = 0; draw && slot < NUM_RT; ++slot) {
            const ImageViewId id = render_targets.color_buffer_ids[slot];
            if (!id || id == NULL_IMAGE_VIEW_ID || slot_image_views[id].IsBuffer()) continue;
            f(slot_images[slot_image_views[id].image_id], slot, static_cast<u32>(slot_image_views[id].format));
        }
        if (draw) return;
        for (const auto& write : StorageTargets()) {
            if (write.id && write.id != NULL_IMAGE_ID) f(slot_images[write.id], write.view.slot, write.view.format);
        }
    }
    /// The acceptance tells these too, but the door's list has only what the descriptors name.
    [[nodiscard]] bool StorageWritesPending() const noexcept {
        return !storage_writes_pending.empty();
    }
    /// What a dispatch writes, before its descriptors are pushed: `views` are those of `images`, one for each element. Its slots are the ones the
    /// push will give (MarkModification), so nothing may stand in the pending list yet. A rejected view keeps its slot and proves nothing.
    template <class Descriptors>
    void OpenDoorTargets(const Descriptors& images, std::span<const ImageViewInOut> views) {
        door_writes.clear();
        door_open = storage_writes_pending.empty();
        size_t at = 0;
        for (const auto& desc : images) {
            for (u32 element = 0; element < desc.count; ++element, ++at) {
                if (at >= views.size()) return void(door_open = false);
                if (!desc.is_written) continue;
                door_writes.push_back(StorageTarget(slot_image_views[views[at].id], door_writes.size()));
                if (views[at].rejected) door_writes.back().id = NULL_IMAGE_ID;
            }
        }
    }
    void CloseDoorTargets() noexcept {
        door_open = false;
    }
    /// Whether the list has every storage image a program with these descriptors writes. Else an answer made from it is not to be kept.
    template <class Descriptors>
    [[nodiscard]] bool StorageTargetsWhole(const Descriptors& images) const {
        size_t written = 0;
        for (const auto& desc : images) written += desc.is_written ? desc.count : 0;
        return StorageTargets().size() == written;
    }
    // PushImageDescriptors marks exactly the written storage descriptors in order.
    template <class Descriptors, class Ask>
    u64 PaperFills(const Descriptors& images, Ask&& ask) {
        const auto writes = StorageTargets();
        size_t slot = 0;
        u64 mask = 0;
        for (u32 i = 0; i < images.size(); ++i) {
            const auto& desc = images[i];
            if (!desc.is_written) continue;
            if (desc.count != 1 || slot >= writes.size() || slot >= 64) return 0;
            const auto& write = writes[slot++];
            if (write.view.slot != slot-1) return 0; // unlinked meanwhile
            if (desc.is_read || !write.id || write.id == NULL_IMAGE_ID) continue;
            const auto& image = slot_images[write.id];
            const auto& info = image.info;
            const bool volume = desc.type == decltype(desc.type)::Color3D;
            if (write.type != (volume ? ImageViewType::e3D : ImageViewType::e2D) ||
                info.type != (volume ? ImageType::e3D : ImageType::e2D) || info.num_samples != 1 ||
                write.format != info.format || write.view.levels != 1 || write.view.layers != (volume ? -1 : 1) ||
                info.resources.levels != 1 || info.resources.layers != 1 || image.IsRescaled() ||
                True(image.flags & (ImageFlagBits::Sparse | ImageFlagBits::TrimmedLevels))) continue;
            if (ask(i, info.size, write.view)) mask |= u64{1} << write.view.slot;
        }
        return slot == writes.size() ? mask : 0;
    }

    /// Legacy notification sites: the book already heard the store at its emitter.
    enum class Telling : u8 { Given, NotedAtStore };
    void WriteMemory(DAddr cpu_addr, size_t size, Telling telling = Telling::Given);
#ifdef NX2_COH_DIAG
    /// Images that count the page by their own marks; none: one with a list of pages is there, not asked.
    [[nodiscard]] std::optional<u32> CountsPage(DAddr page);
    void LookAtPlaces();
    std::array<DAddr, 32> place_look{}; ///< First pages of images that came or moved (LookAtPlaces)
    size_t place_next = 0;
    std::array<DAddr, 8> count_look{}; ///< Pages whose count an image changed last
    size_t count_next = 0;
#endif

    /// Memory retirement is handled by the global page gate.
    void GiveUp(DAddr cpu_addr, size_t size);

    /// Whether a registered image lies over [cpu_addr, cpu_addr + size).
    [[nodiscard]] bool HasImageOver(DAddr cpu_addr, size_t size);

    /// Some GPU-modified image overlaps [cpu_addr, cpu_addr + size).
    [[nodiscard]] bool AnyGpuModifiedIn(DAddr cpu_addr, size_t size);

    /// Download contents of host images to guest memory in a region
    void DownloadMemory(DAddr cpu_addr, size_t size);

    /// The guest backing and shape of the image whose GPU address is
    /// gpu_addr (the most recently modified one when several start there). Caller holds `mutex`.
    struct GuestImageFacts {
        bool found{};
        DAddr cpu_addr{};
        u64 guest_size{};
        u32 width{}, height{}, levels{}, layers{};
        ImageType type{};
        PixelFormat format{};
        ImageFlagBits flags{};
        const ImageInfo* info{}; ///< the image's info (valid while `mutex` is held)
    };
    [[nodiscard]] GuestImageFacts GuestImageAt(GPUVAddr gpu_addr);

    /// EDEN_NX2_COH_CENSUS (nx2_coh_census.h): the GPU-modified images over
    /// [cpu_addr, cpu_addr + size) as a JSON array (the direct_tex_conflict logger). Caller
    /// holds `mutex`.
    [[nodiscard]] std::string CohGpuModifiedIn(DAddr cpu_addr, u64 size);

    /// EDEN_NX2_COH: the commit of an accepted guest operation (plan, amendment 3): the bound
    /// render targets in `slot_mask` (bit NUM_RT: depth and stencil) and, with
    /// `storage_images`, the images bound as written storage images since the last recorded
    /// write are emitted. `certain`: the operation runs and writes them (else it may).
    /// Caller holds `mutex`.
    /// EDEN_NX2_COH: the end of the registered image that holds `cpu_addr` in one piece (the
    /// nearest when several do), 0 when none does: a reserved write of guessed size mints up
    /// to there.
    /// Caller holds `mutex`.
    [[nodiscard]] u64 CohImageEndAt(DAddr cpu_addr) noexcept;
    /// `kind`: Coh::Kind (a clear's command may follow its emit).
    [[gnu::noinline]] void CohCommitWrites(u32 slot_mask, bool certain, bool storage_images,
                                           u8 kind = Coh::KindRecorded) noexcept;
    /// The class bit CohImageWrite gives an image's stamp: 1 ("may"). The rasterizer sets it to
    /// 0 ("is") around the CohCommitWrites of a write proven to cover its target whole (a full
    /// clear with every aspect that runs for certain) and back to 1. A target is one level and
    /// one layer: whoever reads the stamp of an image with more takes an "is" as a "may".
    u64 coh_stamp_may = 1;
    bool coh_reads_after_commit = false;

    /// EDEN_NX2_COH (nx2_coh.h, the reach policy): of the GPU-modified images over
    /// [cpu_addr, cpu_addr + size), whether one holds cpu_addr itself (first) and how many bytes
    /// of the others the range covers (second). Caller holds `mutex`.
    [[nodiscard]] std::pair<bool, u64> CohConflictReach(DAddr cpu_addr, u64 size);

    /// EDEN_NX2_COH_CENSUS content probe: compares level 0 of the host image at gpu_addr
    /// (`host`: Nx2HostDumpImage's bytes) with the buffer cache copy and guest memory of its
    /// guest range (`buffer`, `guest`: guest layout, Nx2HostDumpBuffer), both brought into the
    /// host layout. Returns the differing byte counts as JSON fields.
    /// `image_id`: the image the host bytes came from. Formats whose host bytes are not the
    /// guest's, and a host level 0 of another size than the unswizzled one, are "unsupported".
    [[nodiscard]] std::string Nx2CohCompare(GPUVAddr gpu_addr, u32 image_id,
                                            std::span<const u8> host, std::span<const u8> buffer,
                                            std::span<const u8> guest);

    /// EDEN_NX2_HOSTDUMP / EDEN_NX2_DUMP (diagnostic): the images overlapping
    /// [gpu_addr, gpu_addr + size) as a JSON array [[gpu_addr,w,h,depth,format,guest_bytes,
    /// modification_tick,flags],...].
    [[nodiscard]] std::string Nx2HostImages(GPUVAddr gpu_addr, u64 size);

    /// EDEN_NX2_HOSTDUMP / EDEN_NX2_DUMP (diagnostic): level 0 (all layers) of the host image
    /// whose GPU address is gpu_addr (the most recently modified one when several start there),
    /// downloaded unswizzled into `out`; waits for the GPU. Returns its description as JSON
    /// fields, or "" when no image starts there.
    /// `want_id`: that image when it starts there; `chosen_id`: the one taken.
    [[nodiscard]] std::string Nx2HostDumpImage(GPUVAddr gpu_addr, std::vector<u8>& out,
                                               u32 want_id = ~u32{0}, u32* chosen_id = nullptr);

    std::optional<VideoCore::RasterizerDownloadArea> GetFlushArea(DAddr cpu_addr, u64 size);

    /// Remove images in a region
    void UnmapMemory(DAddr cpu_addr, size_t size);

    /// Remove images in a region
    void UnmapGPUMemory(size_t as_id, GPUVAddr gpu_addr, size_t size);

    /// A 2D-engine copy of one whole depth slice between two cached 3D images (by its address
    /// inside the volume); false when it is not one (the generic blit then runs).
    bool CopyVolumeSlice(const Tegra::Engines::Fermi2D::Surface& dst,
                         const Tegra::Engines::Fermi2D::Surface& src,
                         const Tegra::Engines::Fermi2D::Config& copy);

    /// Blit an image with the given parameters
    bool BlitImage(const Tegra::Engines::Fermi2D::Surface& dst,
                   const Tegra::Engines::Fermi2D::Surface& src,
                   const Tegra::Engines::Fermi2D::Config& copy);

    /// Try to find a cached image view in the given CPU address
    [[nodiscard]] std::pair<ImageView*, bool> TryFindFramebufferImageView(
        const Tegra::FramebufferConfig& config, DAddr cpu_addr);

    /// Return true when there are uncommitted images to be downloaded
    [[nodiscard]] bool HasUncommittedFlushes() const noexcept;

    /// Whether CommitAsyncFlushes would commit anything (downloads or their buffers).
    [[nodiscard]] bool HasAsyncFlushWork() const noexcept;

    /// Return true when the caller should wait for async downloads
    [[nodiscard]] bool ShouldWaitAsyncFlushes() const noexcept;

    /// Commit asynchronous downloads
    void CommitAsyncFlushes();

    /// Pop asynchronous downloads
    void PopAsyncFlushes();

    /// Coh::Ingress, software block-linear writers: every live image over the range is in
    /// Maxwell order and one covers it whole (mxw-prov MxwPartial).
    [[nodiscard]] bool MaxwellOrderAt(GPUVAddr gpu_addr, size_t size);

    [[nodiscard]] ImageId DmaImageId(const Tegra::DMA::ImageOperand& operand, const Tegra::DMA::ImageCopy& copy, const Tegra::DMA::BufferOperand& buffer, bool is_upload);

    [[nodiscard]] std::pair<Image*, BufferImageCopy> DmaBufferImageCopy(
        const Tegra::DMA::ImageCopy& copy_info, const Tegra::DMA::BufferOperand& buffer_operand,
        const Tegra::DMA::ImageOperand& image_operand, ImageId image_id, bool modifies_image);
    /// The write of such an upload is told behind CopyReads: only then the image has the bytes it lacked, and the book counts what is written.
    [[gnu::noinline]] void CohDmaImageWrite(ImageBase& image, bool modifies_image,
                                            CohBook::Feed::Reaches view = {}) noexcept;

    void DownloadImageIntoBuffer(Image* image, BufferType buffer, size_t buffer_offset,
                                 std::span<const VideoCommon::BufferImageCopy> copies,
                                 GPUVAddr address = 0, size_t size = 0);

    /// Return true when a CPU region is modified from the GPU
    [[nodiscard]] bool IsRegionGpuModified(DAddr addr, size_t size);

    /// True when an image of the cache overlaps the CPU region (EDEN_NX2_GUEST_PROF).
    /// `stores`: by the memory it really has, for what a guest store reaches (ForEachImageInRegion).
    [[nodiscard]] bool HasImageInRegion(DAddr addr, size_t size, bool stores = false);

    [[nodiscard]] bool IsRescaling() const noexcept;

    [[nodiscard]] bool IsRescaling(const ImageViewBase& image_view) const noexcept;

    /// Create channel state.
    void CreateChannel(Tegra::Control::ChannelState& channel) final override;

    /// Prepare an image to be used
    /// `written_base_layer`/`written_layers` (-1: all): the layers a modification writes, which a
    /// SparseLayers image gives memory first. `lru_touch` false: no LRU touch (the
    /// EDEN_NX2_TEXPREP_VERIFY prepare of a lazily stamped draw use). `draws`: it may be written although nothing is
    /// marked here (a storage image: MarkModification follows).
    void PrepareImage(ImageId image_id, bool is_modification, bool invalidate,
                      s32 written_base_layer = 0, s32 written_layers = -1, bool lru_touch = true,
                      bool draws = false);

    /// Before a mapping change: save the images it can hide, under the cache lock.
    void GatherPreserves(const Preserve::Change& change);
    Common::SpinRecursiveMutex mutex;

#ifdef NX2_COH_DIAG
    /// RasterizerInterface::GateSelfTest, with the cache locked: a GPU write of zeros into the image `info` at
    /// `gpu_addr`, and with `queue` its download, queued as BindRenderTarget does. False: not possible.
    bool GateTestImage(const ImageInfo& info, GPUVAddr gpu_addr, bool queue);
#endif

private:
    /// Iterate over all page indices in a range
    template <typename Func>
    static void ForEachCPUPage(DAddr addr, size_t size, Func&& func) {
        static constexpr bool RETURNS_BOOL = std::is_same_v<std::invoke_result<Func, u64>, bool>;
        const u64 page_end = (addr + size - 1) >> YUZU_PAGEBITS;
        for (u64 page = addr >> YUZU_PAGEBITS; page <= page_end; ++page) {
            if constexpr (RETURNS_BOOL) {
                if (func(page)) {
                    break;
                }
            } else {
                func(page);
            }
        }
    }

    template <typename Func>
    static void ForEachGPUPage(GPUVAddr addr, size_t size, Func&& func) {
        static constexpr bool RETURNS_BOOL = std::is_same_v<std::invoke_result<Func, u64>, bool>;
        const u64 page_end = (addr + size - 1) >> YUZU_PAGEBITS;
        for (u64 page = addr >> YUZU_PAGEBITS; page <= page_end; ++page) {
            if constexpr (RETURNS_BOOL) {
                if (func(page)) {
                    break;
                }
            } else {
                func(page);
            }
        }
    }

    void OnGPUASRegister(size_t map_id) final override;

    /// Runs the Garbage Collector.
    void RunGarbageCollector();

    /// The frame tick of `image`'s lru_stamp (its low 32 bits), at most
    /// frame_tick.
    [[nodiscard]] u64 LruStamp(const ImageBase& image) const noexcept {
        return frame_tick - static_cast<u32>(static_cast<u32>(frame_tick) - image.lru_stamp);
    }

    /// Find or create the image view of guest descriptor `index` (read again on every call);
    /// `tic_new`: the descriptor changed, so views and images may have been created.
    ImageViewId LookupImageView(u32 index, bool compute, bool& tic_new);

    /// LookupImageView, then prepare the view's image
    ImageViewId VisitImageView(u32 index, bool compute);

    /// Find or create a framebuffer with the given render target parameters
    FramebufferId GetFramebufferId(const RenderTargets& key);

    /// Layout support alone does not establish ownership of the downloaded bytes.
    [[nodiscard]] bool CanDownloadLayout(const ImageBase& image) const noexcept;
    [[nodiscard]] bool IsDownloadable(const ImageBase& image) const noexcept;

    void RefreshContents(Image& image, ImageId image_id, bool draws = false);

    /// Upload data from guest to an image
    template <typename StagingBuffer>
    void UploadImageContents(Image& image, StagingBuffer& staging_buffer);

    /// Coh::Ingress: GOB order of a hinted image's whole upload from `guest` (already read).
    void DecideOrder(Image& image, std::span<const u8> guest);

    /// Reason::None when the image's order may be decided (path, shape and format admitted).
    [[nodiscard]] Coh::Ingress::Reason OrderRefusal(const Image& image) const noexcept;

    /// Create a new image view from a guest descriptor
    [[nodiscard]] ImageViewId CreateImageView(const TICEntry& config);

    /// Find or create an image from the given parameters
    [[nodiscard]] ImageId FindOrInsertImage(const ImageInfo& info, GPUVAddr gpu_addr,
                                            RelaxedOptions options = RelaxedOptions{},
                                            ImageRequest request = ImageRequest::Other);

    /// Find an image from the given parameters
    [[nodiscard]] ImageId FindImage(const ImageInfo& info, GPUVAddr gpu_addr,
                                    RelaxedOptions options);

    /// Create an image from the given parameters
    [[nodiscard]] ImageId InsertImage(const ImageInfo& info, GPUVAddr gpu_addr,
                                      RelaxedOptions options,
                                      ImageRequest request = ImageRequest::Other);

    /// Create a new image and join perfectly matching existing images
    /// Remove joined images from the cache
    [[nodiscard]] ImageId JoinImages(const ImageInfo& info, GPUVAddr gpu_addr, DAddr cpu_addr,
                                     ImageRequest request);

    /// Guest bytes of `image` that hold no texel (row and tile padding).
    [[nodiscard]] static u64 GuestPadding(const ImageBase& image) noexcept {
        return image.guest_size_bytes -
               (std::min)(image.guest_size_bytes, image.unswizzled_size_bytes);
    }

    /// Drawn into, and by the book at most 1/16 of its bytes (`all`: no more than it has padding, which nobody writes; an amount, so a few may be texels) are still the newest anywhere: others
    /// wrote over the rest. Such an image is given up first; whoever wants it again has to load nearly all of it in any case. An image that memory agrees with is no such one.
    /// The book keeps the number at each change; a question reads one word (CohBook::View::Newest).
    [[nodiscard]] bool MostlyStale(const Image& image, bool all = false) {
        if (False(image.flags & ImageFlagBits::GpuModified)) return false;
        const u64 handle = reinterpret_cast<u64>(image.Handle());
        CohBook::View view;
        if constexpr (requires { image.book_view; }) view = image.book_view;
        const u64 most = image.guest_size_bytes / 16;
        const bool stale = CohBook::Feed::Overwritten(handle, view, all ? (std::min)(most, GuestPadding(image)) : most);
#ifdef NX2_COH_DIAG
        if (!view.Live()) view = CohBook::Feed::ViewOf(handle);
        const u64 sum = view.Newest();
        ++older[all][stale ? 0 : sum <= most ? 1 : 2];
        if (older_asked++ % 64 == 0 && sum != ~u64{0}) { // (the walk is what the question cost before: one in 64)
            if (const u64 walked = CohBook::Feed::NewestBytes(handle); walked != ~u64{0}) ++older_sum[sum == walked ? 0 : sum > walked ? 1 : 2];
        }
#endif
        return stale;
    }
#ifdef NX2_COH_DIAG
    std::array<std::array<u64, 3>, 2> older{}; ///< MostlyStale, by `all`: yes; no, but at most 1/16 is left (or nobody can say of a part); no
    std::array<u64, 3> older_sum{};            ///< The book's sum against a walk over the rows: equal, higher (a store that only left its bit), lower
    u64 older_asked{};
    /// Images that left because newer bytes lie over them (`who`: 0 a new target over them, 1 the collector), and new ones at the place and of the size of one that left at most 60
    /// pictures before: made and loaded again.
    struct LeftImage { u64 frame; size_t who; };
    std::unordered_map<u64, LeftImage> left_images; ///< By address and size
    std::array<u64, 2> left_count{}, left_bytes{}, back_count{}, back_bytes{};
    static u64 LeftKey(const ImageBase& image) noexcept { return image.cpu_addr * 0x9e3779b97f4a7c15ULL ^ image.guest_size_bytes; }
    void NoteLeft(size_t who, const ImageBase& image) {
        ++left_count[who];
        left_bytes[who] += image.guest_size_bytes;
        left_images[LeftKey(image)] = {frame_tick, who};
    }
    void NoteBack(const ImageBase& image) {
        const auto it = left_images.find(LeftKey(image));
        if (it == left_images.end()) return;
        if (frame_tick - it->second.frame <= 60) {
            ++back_count[it->second.who];
            back_bytes[it->second.who] += image.guest_size_bytes;
        }
        left_images.erase(it);
    }
#endif

    /// The memory manager a downloaded image is written back through (ChooseWriteBackMemory), or
    /// null when no live address space maps it. `hold` keeps it alive unless it is the bound one.
    Tegra::MemoryManager* WriteBackMemory(const ImageBase& image,
                                          std::shared_ptr<Tegra::MemoryManager>& hold);
    [[nodiscard]] static bool BookCurrent(const Image& image) noexcept {
        if constexpr (requires { image.book_view; }) {
            if (image.book_view.Clean()) return true;
        }
        // Missing and wholly unmapped images still defer to their cache's own marks.
        return CohBook::Feed::Current(reinterpret_cast<u64>(image.Handle()));
    }
    /// Whether the next use has to read guest memory first: marked or noted by a store (flags), or by a landing or a window
    /// write (slot). Every place that skips a use's preparation because nothing seems new asks this.
    [[nodiscard]] static bool Unread(const Image& image) noexcept {
        if (!BookCurrent(image)) return true;
        return True(image.flags & ImageFlagsUnread);
    }
    void LookAgain(ImageId image_id);
    /// The game's rows, `bytes` of them in `staging`, into the image; as floats where it HoldsDepth24. Every load of the game's own bytes goes here.
    template <typename Staging, typename Copies>
    void UploadGuestRows(Image& image, Staging& staging, size_t bytes, const Copies& copies);
    bool WriteBackImage(ImageBase& image, std::span<const BufferImageCopy> copies,
                        std::span<const u8> data, std::span<const BookLanding::Ticket> tickets,
                        const ImagePages* pages = nullptr);

    [[nodiscard]] ImageId FindDMAImage(const ImageInfo& info, GPUVAddr gpu_addr);

    /// Return a blit image pair from the given guest blit parameters
    [[nodiscard]] std::optional<BlitImages> GetBlitImages(
        const Tegra::Engines::Fermi2D::Surface& dst, const Tegra::Engines::Fermi2D::Surface& src,
        const Tegra::Engines::Fermi2D::Config& copy);

    /// Find or create a sampler from a guest descriptor sampler
    [[nodiscard]] SamplerId FindSampler(const TSCEntry& config, bool compute);

    /// Find or create an image view for the given color buffer index
    [[nodiscard]] ImageViewId FindColorBuffer(size_t index);

    /// Find or create an image view for the depth buffer
    [[nodiscard]] ImageViewId FindDepthBuffer();

    /// Find or create a view for a render target with the given image parameters
    [[nodiscard]] ImageViewId FindRenderTargetView(const ImageInfo& info, GPUVAddr gpu_addr);

    /// RT clip width: the clip-width shape a render target lookup takes instead of its
    /// register shape, when an image or level of that shape exists there.
    /// `count`: adds the rt_clip_width_skip_* / _hits counters (the lookup; not the pre-check).
    [[nodiscard]] std::optional<ImageInfo> RtClipWidthInfo(const ImageInfo& info,
                                                           GPUVAddr gpu_addr, bool count = true);

    /// RT clip width: whether the image or level a clip-width lookup found (`view`) has
    /// the guest layout of the target (`info`, its register shape): block size at its level,
    /// tile width spacing, samples. Counts rt_clip_width_skip_layout when not.
    [[nodiscard]] bool RtClipWidthLayoutMatches(ImageViewId view, const ImageInfo& info,
                                                GPUVAddr gpu_addr);
    /// ... the check alone (read-only), on the image found.
    [[nodiscard]] bool RtClipWidthLayoutFits(const ImageBase& image, const ImageInfo& info,
                                             GPUVAddr gpu_addr) const;

    /// RT clip width: whether a render target taken at the clip width (rt_clip_hits)
    /// makes the framebuffer's render area smaller than with its register shape.
    [[nodiscard]] bool RtClipWidthShrinks();

    /// RT clip width, after the lookup (CheckFeedbackLoop): clip-width targets still
    /// bound over a sampled level and layer of their image (rt_clip_width_overlap_after, the
    /// gate: must stay 0). Counts only.
    void RtClipWidthFeedback(std::span<const ImageViewInOut> views);

    /// The parts (depth, stencil) of the bound depth/stencil target the views sample. Walked for
    /// each draw that needs it: CheckFeedbackLoop's cached answer is not keyed on the views.
    [[nodiscard]] u32 FeedbackParts(std::span<const ImageViewInOut> views) const noexcept;

    /// CheckFeedbackLoop found a view of the bound depth/stencil target.
    void BarrierFeedbackLoop(std::span<const ImageViewInOut> views);

    /// The first colour target of the draw that one of its views samples (same level and layer), told to the runtime.
    void ColorFeedback(std::span<const ImageViewInOut> views);
    u64 color_feedback_targets = 0; ///< render_targets_serial of the last draw it was asked for
    /// Before CheckFeedbackLoop reads its cached answer: EDEN_NX2_FEEDBACK_EXACT moves the
    /// serial the answer is cached under when this draw's views may change it.
    /// Out of line so that CheckFeedbackLoop keeps its control flow (PGO profile).
    void FeedbackKey() noexcept;

    /// RT clip width: a render target lookup an overlap draw gave back
    /// (RtClipWidthPreCheck): its address space and address, and register shape at the clip
    /// width it took.
    struct RtClipBlocked {
        size_t as_id;
        GPUVAddr gpu_addr;
        PixelFormat format;
        u32 width;
        u32 height;
        u32 clip_width;
        /// The register shape's guest size: an unmap over any of [gpu_addr, gpu_addr + size)
        /// drops the entry (not part of the key).
        u64 size = 0;
        bool operator==(const RtClipBlocked& other) const {
            return as_id == other.as_id && gpu_addr == other.gpu_addr &&
                   format == other.format && width == other.width && height == other.height &&
                   clip_width == other.clip_width;
        }
    };
    /// Whether `key` is blocked (a hit moves it to the back: the list drops its oldest).
    [[nodiscard]] bool RtClipIsBlocked(const RtClipBlocked& key);
    /// Blocks render target `index` (NUM_RT: depth) at its registers' shape and clip width, and
    /// marks it dirty: the next lookup takes the register shape.
    void RtClipBlock(size_t index);

    /// EDEN_NX2_GPU_CENSUS: a render target lookup with a narrower image or mip level at its
    /// address (GpuCensus::NoteRtClip; no behaviour change).
    void CensusRtClip(const ImageInfo& info, GPUVAddr gpu_addr, bool depth);

    /// Iterates over all the images in a region calling func
    /// func(image id, image) for the images with memory in a region
    template <typename Func>
    void ForEachImageInRegion(DAddr cpu_addr, size_t size, Func&& func);

    /// Whether memory of the map view's image is in a region
    [[nodiscard]] bool MapTouches(const ImageMapView& map, DAddr cpu_addr, size_t size) const noexcept {
        return map.Overlaps(cpu_addr, size) &&
               (!map.scattered || slot_images[map.image_id].pages->Touches(cpu_addr, cpu_addr + size));
    }

    /// The memory an image of `size` bytes at gpu_addr would have, piece by piece: `cpu_addr` and its size, if that is one
    /// device range, or if there is none (a stand-in address then: ImageCpuAddress).
    using Memory = boost::container::small_vector<std::pair<DAddr, u64>, 1>;
    [[nodiscard]] Memory MemoryUnder(GPUVAddr gpu_addr, u64 size, DAddr cpu_addr) const;

    /// func(image id, image) for the images with memory in any of these ranges, each once, where it is met first
    template <typename Func>
    void ForEachImageIn(const Memory& memory, Func&& func);

    template <typename Func>
    void ForEachImageInRegionGPU(size_t as_id, GPUVAddr gpu_addr, size_t size, Func&& func);

    template <typename Func>
    void ForEachSparseImageInRegion(size_t as_id, GPUVAddr gpu_addr, size_t size, Func&& func);

    /// The memory `memory` maps under the offsets [begin, end) of the image, by offset
    [[nodiscard]] static std::vector<ImagePages::Run> MappedRuns(const ImageBase& image,
                                                                 const Tegra::MemoryManager& memory, u64 begin, u64 end);

    /// The image's offsets [begin, end) lie on other memory now and the image stays: gives back and counts, takes out
    /// and enters what differs (ImagePages::Remapped). The caller marks the range as due, before.
    void RemapPages(ImageBase& image, const Tegra::MemoryManager& memory, u64 begin, u64 end);

    /// The pages of page_table that hold an image's map view: each once, in order.
    [[nodiscard]] static std::vector<u64> MapPages(const ImageBase& image, const ImagePages* pages);
    /// Whether MapPages has the page.
    [[nodiscard]] static bool HoldsMapPage(const ImageBase& image, const ImagePages* pages, u64 page) noexcept;
    void EraseMapView(u64 page, ImageMapId map_id);
    /// The map view's range is around all the image's memory.
    static void SetMapRange(ImageMapView& map, const ImageBase& image) noexcept {
        map.scattered = image.pages != nullptr;
        if (map.scattered && !image.pages->Empty()) {
            const auto [begin, end] = image.pages->Around();
            map.cpu_addr = begin;
            map.size = end - begin;
        }
    }
    /// func(begin, size) for each range of the image's memory.
    template <typename Func>
    static void ForEachMemory(const ImageBase& image, const ImagePages* pages, Func&& func);

    /// Find or create an image view in the given image with the passed parameters
    [[nodiscard]] ImageViewId FindOrEmplaceImageView(ImageId image_id, const ImageViewInfo& info);

    /// Register image in the page table
    void RegisterImage(ImageId image);

    /// EDEN_NX2_MOVE=test (nx2_move_diag.inc): the memory two images share, a pair that comes to be, a picture.
    [[nodiscard]] std::vector<Move::Run> MoveDiagRuns(const Image& from, const Image& to) const;
    void MoveDiagBorn(ImageId image_id);
    void MoveDiagFrame();
    u32 move_diag_next = 0; ///< The image the next look begins with

    /// EDEN_NX2_COH_CENSUS (nx2_coh_census.h): tells the oracle of a registered image. Out of
    /// line; a no-op when the variable is unset.
    [[gnu::noinline]] void CohImageBorn(ImageId image) noexcept;
    /// At the end of a picture / after a copy: pieces of images go to a buffer of their own and are compared (vk_book_looks.h).
    void LookForBook();
    void LookAtCopy(const Image& to, const Image& from);
    template <class L>
    void TakeLooks(std::span<const L> looks);
    /// Enter the image in the book and register its texels before the first load or copy.
    [[gnu::noinline]] void CohImageArrives(const Image& image) noexcept;
    /// The book hears where the image has texels (nx2_book_looks.inc).
    void CohImageShows(const Image& image) noexcept;
    /// It enters the book, if it has not yet.
    void BookEnters(const Image& image) noexcept;
    /// EDEN_NX2_COH (nx2_coh.h): the fabric's emit of a guest write through an image
    /// (`certain`: recorded for certain; else bound for writing). Out of line.
    [[gnu::noinline]] void CohImageWrite(ImageBase& image, bool certain, u8 kind = Coh::KindRecorded,
                                         CohBook::Feed::Reaches view = {}, bool attachment = false) noexcept;
    /// `successor` got bytes of `source` by a copy (JoinImages): the book hears which (rule J). No new
    /// number: a copy between images of the same bytes is no guest write. Called by CopyImage alone: a copy is told where it
    /// is recorded.
    [[gnu::noinline]] void BookCopies(ImageBase& successor, const ImageBase& source,
                                          std::span<const ImageCopy> copies, bool block_units) noexcept;

    /// Unregister image from the page table
    void UnregisterImage(ImageId image);

    /// Track CPU reads and writes for image
    void TrackImage(ImageBase& image, ImageId image_id);

    /// Stop tracking CPU reads and writes for image
    void UntrackImage(ImageBase& image, ImageId image_id);

    /// One already selected tile or chunk batch. Keep staging allocation, the subsequent guest
    /// reads and the copy together (StagingWindow), outside the two profiled batch loops.
    [[gnu::noinline]] void UploadImageRows(Image& image, const ImageRowPlan& plan,
                                           const Common::ScratchBuffer<u8>& scratch);

    /// Uploads a large plain 2D image in chunks; false if it does not qualify.
    bool UploadInChunks(Image& image);

    /// Clears a large 2D image over partly written Switch 2 sparse blocks and uploads only the
    /// written ones; false if it does not qualify.
    bool UploadWrittenSparse(Image& image);

    /// A page table change over part of a single-layer image with memory by tile: that part is
    /// due. False for any other image, and for a change over all of it.
    bool NoteTileRemap(Image& image, const Tegra::MemoryManager& memory, GPUVAddr gpu_addr,
                       size_t size);
    /// Records a GPU remap of a small part of a large 2D image instead of
    /// marking the whole image remapped (which replaces it). False if the image does not qualify.
    bool MarkPartialRemap(ImageBase& image, Tegra::MemoryManager& memory, GPUVAddr gpu_addr,
                          size_t size);

    bool ReplaceUnwrittenSparse(ImageId image_id, bool written = true);

    /// Memory profile, sparse array trim (JoinImages; out of line and noexcept: its control flow
    /// is profiled). A trimmed array has no aliases or overlaps and takes no copies: one that a
    /// new image over [cpu_addr, cpu_addr + size) overlaps is marked Remapped, so the join
    /// deletes it and the next lookup makes a whole image there (counted) ...
    [[gnu::noinline]] void ReplaceTrimmedOverlaps(DAddr cpu_addr, size_t size,
                                                  const ImageInfo* cause, s32 request) noexcept;
    /// ... and a new image the join's scan found aliases, overlaps or GPU-written sources for
    /// is made with all its mip levels.
    [[gnu::noinline]] void KeepJoinedUntrimmed(const ImageInfo& new_info, GPUVAddr gpu_addr,
                                               ImageRequest request) noexcept;
    /// ... and a lookup that is not for sampling must not find a trimmed image. Before such a
    /// lookup (a render target, a blit's surfaces): the trimmed images over the range are marked
    /// like ReplaceTrimmedOverlaps marks them, so the lookup passes them over and a whole image
    /// is made. Does nothing while no image was ever trimmed. Out of line and noexcept, as above.
    [[gnu::noinline]] void ReplaceTrimmedAt(const ImageInfo& info, GPUVAddr gpu_addr) noexcept;
    /// The trimmed images ReplaceTrimmedOverlaps took out of use, deleted at the end of the
    /// frame (TickFrame; out of line and noexcept, as above).
    [[gnu::noinline]] void DeleteReplacedTrimmed() noexcept;
    std::vector<ImageId> replaced_trimmed;
    /// A new image, for ReplaceTrimmedAt: notes its range when it is trimmed.
    [[gnu::noinline]] void NoteTrimmedImage(const ImageBase& image) noexcept;
    /// Guest ranges (device address, size) images were trimmed over; one whose image is gone
    /// is dropped when ReplaceTrimmedAt meets it.
    /// (Sorted; trimmed_max_size is the largest size in it, trimmed_prune_at the length at
    /// which ranges without an image are dropped. Ranges over TrimmedBigRange: the second list.)
    static constexpr u64 TrimmedBigRange = u64{512} << 20;
    std::vector<std::pair<DAddr, u64>> trimmed_ranges;
    std::vector<std::pair<DAddr, u64>> trimmed_big_ranges;
    u64 trimmed_max_size{};
    size_t trimmed_prune_at{32};
    /// A trimmed image a shader writes as a storage image: marked like an unwritten sparse image
    /// that was written, so FillImageViews deletes it and its views get a whole image.
    [[gnu::noinline]] void ReplaceTrimmedStorage(ImageId image_id) noexcept;
    /// RefreshContents' whole upload of an image trimmed for the memory profile (the levels the
    /// host keeps), or UploadInChunks for any other. Out of line: RefreshContents is profiled.
    [[gnu::noinline]] bool UploadTrimmedOrInChunks(Image& image);

    /// Delete image from the cache
    void DeleteImage(ImageId image, bool immediate_delete = false);

    /// The one way out: every image that is deleted, now or later, or parked goes through here first. What only it has is saved while its
    /// count still keeps its pages closed and its place is still known; then the count goes back, then the place.
    void WithdrawImage(ImageId image_id, bool immediate_delete = false);

    /// Takes an untracked, unregistered image out of everything that names it by address or
    /// relation: its allocation entry, the bound render targets, the descriptor maps, other
    /// images' alias and overlap lists. Its views and framebuffers stay. False (asserted) when
    /// its allocation entry is missing.
    bool UnlinkImage(ImageId image_id);

    /// The rest of DeleteImage for an unlinked image: its framebuffers, views and host image.
    void DestroyImage(ImageId image_id, bool immediate_delete = false);

    /// EDEN_NX2_TC_RELOCATE: nothing ties `image_id`'s host image to its contents or place
    /// (rescaled, decoding, sparse, aliases, a queued download), so another image may take it.
    [[nodiscard]] bool CanPark(ImageId image_id) const;

    /// EDEN_NX2_TC_RELOCATE: parks an untracked, unregistered image (CanPark) instead of
    /// deleting it.
    void ParkImage(ImageId image_id);

    /// EDEN_NX2_TC_RELOCATE: a parked image of exactly the shape `info`, moved to the given
    /// address and reset to a new image's state (unregistered, CPU-modified) for JoinImages to
    /// finish; null if there is none.
    [[nodiscard]] ImageId TakeParked(const ImageInfo& info, GPUVAddr gpu_addr, DAddr cpu_addr);

    /// Remove image views references from the cache
    void RemoveImageViewReferences(std::span<const ImageViewId> removed_views);

    /// Per image view, the (channel, descriptor) entries of the channels' image_views maps that
    /// point to it, so that an unlinked image's entries go without a scan of every map.
    std::unordered_map<ImageViewId, boost::container::small_vector<std::pair<size_t, TICEntry>, 2>>
        image_view_descriptors;

    /// Remove framebuffers using the given image views from the cache
    void RemoveFramebuffers(std::span<const ImageViewId> removed_views);

    /// Index of `framebuffers` by image view, for RemoveFramebuffers.
    FramebufferIndex framebuffer_index;

    /// Mark an image as modified from the GPU
    void MarkModification(ImageBase& image) noexcept;

    /// Prepare an image view to be used
    void PrepareImageView(ImageViewId image_view_id, bool is_modification, bool invalidate);

    /// Execute copies from one image to the other, even if they are incompatible, and tell the target's record
    /// (BookCopies). `joins`: JoinImages' copy, whose descriptors are scaled already and count texels.
    void CopyImage(ImageId dst_id, ImageId src_id, std::vector<ImageCopy> copies, bool joins = false);

    /// Bind an image view as render target, downloading resources preemtively if needed
    void BindRenderTarget(ImageViewId* old_id, ImageViewId new_id);

    /// Create a render target from a given image and image view parameters
    [[nodiscard]] std::pair<FramebufferId, ImageViewId> RenderTargetFromImage(
        ImageId, const ImageViewInfo& view_info);

    /// Returns true if the current clear parameters clear the whole image of a given image view,
    /// bound as color target `index` (NUM_RT: depth-stencil): geometry and every aspect
    [[nodiscard]] bool IsFullClear(ImageViewId id, size_t index);

    [[nodiscard]] std::pair<u32, u32> PrepareDmaImage(ImageId dst_id, GPUVAddr base_addr,
                                                      bool mark_as_modified);

    bool ImageCanRescale(ImageBase& image);
    void InvalidateScale(Image& image);
    bool ScaleUp(Image& image);
    bool ScaleDown(Image& image);
    u64 GetScaledImageSizeBytes(const ImageBase& image);

    /// The device memory an image counts for in total_used_memory between two driver readings:
    /// none for an unbacked image (too large to back, or over unwritten sparse blocks), what is
    /// bound to its layers for a SparseLayers one.
    u64 ImageMemoryBytes(const Image& image) const;

    void QueueAsyncDecode(Image& image, ImageId image_id);
    void TickAsyncDecode();

    void QueueAsyncUnswizzle(Image& image, ImageId image_id);
    void TickAsyncUnswizzle();

    Runtime& runtime;

    Tegra::MaxwellDeviceMemoryManager& device_memory;
    std::deque<TextureCacheGPUMap> gpu_page_table_storage;

    RenderTargets render_targets;
    u64 render_targets_serial = 0;
    u32 rt_active_mask = 0;
    std::array<ImageId, 8> rt_image_id{};
    ImageId rt_depth_image_id{};
    u64 texture_bindings_serial = 0;
    u64 last_feedback_loop_serial = 0;
    u64 last_feedback_texture_serial = 0;
    bool last_feedback_loop_result = false;
    // FillImageViews' last walk: a view of the depth target's image (other than the target's
    // own view), and the render targets it compared with; the same of the draw before
    // (FeedbackKey).
    bool feedback_fill_depth = false;
    bool feedback_key_depth = false;
    u64 feedback_fill_serial = 0;
    u64 feedback_key_serial = 0;
    FramebufferId last_framebuffer_id{};
    u64 last_framebuffer_serial = 0;

    ::Common::unordered_map<RenderTargets, FramebufferId> framebuffers;
    ::Common::unordered_map<u64, std::vector<ImageMapId>, Common::IdentityHash<u64>> page_table;
    /// The 4 KiB pages page_table's map views cover.
    InvalSkip::PageFlags inval_image_pages{InvalSkip::ImageBit};
    /// After a map view over [addr, addr + size) left page_table: unflags its pages no other
    /// map view covers.
    void InvalSkipUnmarkImagePages(DAddr addr, size_t size);
    /// Whether a map view covers a byte of the 4 KiB page.
    [[nodiscard]] bool InvalSkipHasImage(DAddr page_addr) const;
    /// ... and those of downloads under way, which keep the flag when the image goes.
    DownloadPages download_pages{inval_image_pages, [this](DAddr page_addr) { return InvalSkipHasImage(page_addr); }};

    DAddr virtual_invalid_space{};

    /// Applies EDEN_NX2_TC_EXPECTED_MIB / EDEN_NX2_TC_CRITICAL_MIB and logs the thresholds.
    void ApplyThresholdOverrides(bool log = true);

    /// The CPU address an image at gpu_addr is keyed by: its backing, or a fixed stand-in.
    [[nodiscard]] std::optional<DAddr> ImageCpuAddress(GPUVAddr gpu_addr, size_t size) const;

    bool has_deleted_images = false;
    bool is_rescaling = false;
    u64 total_used_memory = 0;
    u64 minimum_memory;
    u64 soft_memory = ~u64{0}; ///< CollectorLimits::soft, once known
    u64 expected_memory;
    u64 critical_memory;
    size_t gpu_unswizzle_maxsize = 0;
    size_t swizzle_chunk_size = 0;
    u32 swizzle_slices_per_batch = 0;

    struct BufferDownload {
        GPUVAddr address;
        size_t size;
        struct Piece {
            size_t offset;
            size_t bytes;
            BookLanding::Ticket ticket;
        };
        std::vector<Piece> pieces{};
        DownloadPages::Hold open{}; ///< The pages of the pieces
        /// The copy writes row_bytes every pitch bytes; the bytes between are not its own.
        u64 pitch{};
        u64 row_bytes{};
    };

    using PendingDownload = PendingImageDownload<Image>;

    /// Lands one download whose copy the GPU has made; `download_buffer`: its batch's.
    void LandQueued(PendingDownload& download_info, AsyncBuffer& download_buffer);

public:
    /// EDEN_NX2_EARLY_DONE: the memory pages that the saves committed last bring bytes to, added to `pages`. False if one of them is no image in
    /// rows, or has a page nobody keeps closed, or a held word lies there. @pre mutex
    [[nodiscard]] bool CommittedRowSaves(std::vector<u64>& pages);
    /// The fence just made has a save of an image. @pre mutex
    [[nodiscard]] bool HasCommittedSaves() const noexcept {
        return !committed_downloads.empty() && !committed_downloads.back().empty();
    }

private:
    /// capture(begin, end) gives the ticket of a device range: one for the image, or one for each span of its list.
    template <typename Capture>
    void TakeTickets(PendingDownload& download, const Image& image, Capture&& capture);
    /// A synchronous copy takes tickets for the actual memory spans before it lands.
    void CaptureDirect(PendingDownload& direct, BookLanding::Path path, const Image& image);
    bool LandDirect(PendingDownload& direct, Image& image, std::span<const BufferImageCopy> copies,
                    std::span<const u8> data);

    Common::SlotVector<Image> slot_images;
    Common::SlotVector<ImageMapView> slot_map_views;
    Common::SlotVector<ImageView> slot_image_views;
    Common::SlotVector<ImageAlloc> slot_image_allocs;
    Common::SlotVector<Sampler> slot_samplers;
    Common::SlotVector<Framebuffer> slot_framebuffers;
    Common::SlotVector<BufferDownload> slot_buffer_downloads;

    // TODO: This data structure is not optimal and it should be reworked

    std::vector<PendingDownload> uncommitted_downloads;
    std::deque<std::vector<PendingDownload>> committed_downloads;
    std::vector<AsyncBuffer> uncommitted_async_buffers;
    std::deque<std::vector<AsyncBuffer>> async_buffers;
    std::deque<AsyncBuffer> async_buffers_death_ring;

    struct LRUItemParams {
        using ObjectType = ImageId;
        using TickType = u64;
    };
    Common::LeastRecentlyUsedCache<LRUItemParams> lru_cache;

 #ifdef YUZU_LEGACY
    static constexpr size_t TICKS_TO_DESTROY = 6;
 #else
    static constexpr size_t TICKS_TO_DESTROY = 8;
#endif
    DelayedDestructionRing<Image, TICKS_TO_DESTROY> sentenced_images;
    DelayedDestructionRing<ImageView, TICKS_TO_DESTROY> sentenced_image_view;
    DelayedDestructionRing<Framebuffer, TICKS_TO_DESTROY> sentenced_framebuffers;

    ::Common::unordered_map<GPUVAddr, ImageAllocId> image_allocs_table;

    Common::ScratchBuffer<u8> swizzle_data_buffer;
    Common::ScratchBuffer<u8> unswizzle_data_buffer;
    /// UnswizzleImageRows' output of the uploads, reused from one to the next (RowsLease).
    Common::ScratchBuffer<u8> rows_buffer;
    bool rows_buffer_busy = false;
    size_t rows_buffer_peak = 0; ///< Largest rows_buffer use since the last TickFrame
    /// frame_tick of the last use above ScratchKeepBytes: swizzle, unswizzle, rows buffer.
    std::array<u64, 3> scratch_large_tick{};

    /// The rows buffer for one upload, emptied: the cache's rows_buffer, or a buffer of its own
    /// for an upload made while another one holds it.
    class RowsLease {
    public:
        explicit RowsLease(TextureCache& cache) noexcept
            : owner{cache.rows_buffer_busy ? nullptr : &cache} {
            if (owner != nullptr) {
                owner->rows_buffer_busy = true;
                owner->rows_buffer.resize_destructive(0);
            }
        }
        ~RowsLease() {
            if (owner != nullptr) {
                NotePeak();
                owner->rows_buffer_busy = false;
            }
        }
        /// Empties the buffer for the next batch.
        void Reset() {
            NotePeak();
            (**this).resize_destructive(0);
        }
        RowsLease(const RowsLease&) = delete;
        RowsLease& operator=(const RowsLease&) = delete;
        [[nodiscard]] Common::ScratchBuffer<u8>& operator*() noexcept {
            return owner != nullptr ? owner->rows_buffer : own;
        }

    private:
        void NotePeak() noexcept {
            if (owner != nullptr) {
                owner->rows_buffer_peak = (std::max)(owner->rows_buffer_peak,
                                                     owner->rows_buffer.size());
            }
        }

        TextureCache* owner;
        Common::ScratchBuffer<u8> own;
    };

    u64 modification_tick = 0;
    u64 frame_tick = 0;

    Common::ThreadWorker texture_decode_worker{1, "TextureDecoder", {},
                                               Common::ThreadPlacement::Efficiency};
    std::vector<std::unique_ptr<AsyncDecodeContext>> async_decodes;

    std::deque<PendingUnswizzle> unswizzle_queue;
    u8 current_unswizzle_frame;

    // Join caching
    boost::container::small_vector<ImageId, 4> join_overlap_ids;
    ::Common::unordered_set<ImageId> join_overlaps_found;
    boost::container::small_vector<ImageId, 4> join_left_aliased_ids;
    boost::container::small_vector<ImageId, 4> join_right_aliased_ids;
    ::Common::unordered_set<ImageId> join_ignore_textures;
    boost::container::small_vector<ImageId, 4> join_bad_overlap_ids;
    struct JoinCopy {
        bool is_alias;
        ImageId id;
    };
    boost::container::small_vector<JoinCopy, 4> join_copies_to_do;
    /// EDEN_NX2_GPU_CENSUS: FillImageViews' last view list (TIC index, view), graphics and
    /// compute.
    std::array<std::vector<std::pair<u32, ImageViewId>>, 2> census_last_views;
    /// EDEN_NX2_GPU_CENSUS: the request (GpuCensus::ImageUse) of the lookup under way, which an
    /// image it makes takes before its join copies.
    u8 census_request_use = 0;
    /// The TIC creating the image carries load_store_hint (Coh::Ingress order decision).
    bool creating_hinted = false;
    /// EDEN_NX2_GPU_CENSUS (step 7c): JoinImages' upload of the image it creates is under way,
    /// with that many joined overlaps, at an address where an image of 4 MiB or more was
    /// already created in the frame (census_pair); the frame's such addresses.
    bool census_creating = false;
    size_t census_join_count = 0;
    bool census_pair = false;
    u64 census_creations_tick = ~0ULL;
    std::vector<GPUVAddr> census_creations;
    /// RT clip width: the bound render targets (bits 0-7 color, 8 depth) whose lookup
    /// took the clip-width shape; and the rule held back while RescaleRenderTargets redoes them.
    u32 rt_clip_hits = 0;
    /// The image TargetDrawnRejects looked up per target slot (NUM_RT: depth/stencil), for
    /// NoteSkipped.
    std::array<ImageId, NUM_RT + 1> skip_eval_images{};
    /// Storage images marked for writing by the descriptors of the draw or dispatch being
    /// configured (MarkModification of a view), for its acceptance (CohCommitWrites); an image that goes
    /// meanwhile is taken out (UnlinkImage).
    struct StorageWrite {
        ImageId id;
        CohBook::Feed::Reaches view;
        ImageViewType type;
        PixelFormat format;
        operator ImageId() const noexcept { return id; }
        bool operator==(ImageId other) const noexcept { return id == other; }
    };
    boost::container::small_vector<StorageWrite, 8> storage_writes_pending;
    boost::container::small_vector<StorageWrite, 8> door_writes; ///< The same of a dispatch whose descriptors are not pushed yet
    bool door_open{};                                           ///< ... and it is asked now (OpenDoorTargets)
    /// The one way from a view to its entry, for the door and for the push.
    [[nodiscard]] static StorageWrite StorageTarget(const ImageViewBase& view, size_t slot);
    [[nodiscard]] std::span<const StorageWrite> StorageTargets() const noexcept {
        return door_open ? std::span<const StorageWrite>{door_writes.data(), door_writes.size()} : std::span<const StorageWrite>{storage_writes_pending.data(), storage_writes_pending.size()};
    }
    boost::container::small_vector<ImageId, 2> full_clears; ///< Prepared, not recorded (CommitFullClears)
    /// NoteDrawn: the targets and slots it stamped last in frame noted_tick.
    RenderTargets noted_targets{};
    u32 noted_mask = 0;
    u64 noted_tick = ~u64{0};
    bool rt_clip_blocked = false;
    /// RT clip width: lookups that keep their register shape (RtClipWidthPreCheck),
    /// least recently used first, at most RtClipBlockedCap; dropped by an unmap of their range.
    std::vector<RtClipBlocked> rt_clip_feedback_blocked;
    static constexpr size_t RtClipBlockedCap = 256;
};

} // namespace VideoCommon
