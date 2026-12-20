// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// Included at the end of nx2_coh_dir.cpp. Order evidence for hinted textures (design:
// lane v03x-mxw order design note 5; seals mxw-prov 06107c22,
// mxw-ord4 f6b630d0). An observer only: no mint, wait, flush or data movement.
#include "video_core/host1x/gpu_device_memory_manager.h"
#include "video_core/nx2_coh_ingress.h"
#include "video_core/texture_cache/image_info.h"

namespace VideoCommon::Coh::Ingress {
namespace {
using Memory = Tegra::MaxwellDeviceMemoryManager;
constexpr u64 Page = 4096;
// Device addresses: 36 bits, one raw bit per 4 KiB page.
constexpr u64 AddressLimit = u64{1} << 36;
constexpr u64 RawPages = AddressLimit / Page;
std::unique_ptr<Pages> pages;
std::unique_ptr<std::array<std::atomic<u64>, RawPages / 64>> raw;
Memory* device{};
std::atomic<bool> revoked{};

// RawWriter (DIAG only): a Writer mark that came from raw evidence (copy inheritance, Release).
enum Evidence : u32 { Writer = 1, RawBit = 2, Multi = 4, Unmapped = 8, Gone = 16, RawWriter = 32 };

#ifdef NX2_COH_DIAG
std::unique_ptr<Pages> raw_origin;
struct Counts {
    std::array<std::atomic<u64>, static_cast<size_t>(Reason::Count)> reasons{};
    // Oracle on every whole hinted decision: both orders scored, evidence or not.
    std::atomic<u64> maxwell_right{}, maxwell_on_native{}, native_on_maxwell{}, ambiguous{};
    std::atomic<u64> hinted3d_native_content{}, native_raw_only{}, content_raw_only{}, partial{};
    std::atomic<u64> d3_static{}, d3_refresh{}, d3_static_native{}, d3_refresh_native{};
};
Counts diag;
#endif

u64 PhysicalPage(const u8* host) noexcept {
    const u64 offset = reinterpret_cast<uintptr_t>(host) - reinterpret_cast<uintptr_t>(device->PhysicalBase());
    if (offset >= device->PhysicalSize() || offset >= Pages::Size) return Pages::Count;
    return offset / Page;
}
// Pointer first: the raw getter cannot tell an absent page from physical page 0.
u64 Physical(u64 addr) noexcept {
    const auto* host = device->GetPointer<u8>(addr);
    return host ? PhysicalPage(host) : Pages::Count;
}
bool HasRaw(u64 addr) noexcept {
    const u64 page = addr / Page;
    return page >= RawPages || ((*raw)[page / 64].load() >> (page % 64) & 1);
}
// Mark the physical backing of a device range; unmapped pages have no bytes to protect.
// `from_raw` (DIAG attribution only): the mark converts raw evidence (copy, Release).
void MarkPage(u64 page, [[maybe_unused]] bool from_raw) noexcept {
#ifdef NX2_COH_DIAG
    if (raw_origin && page < Pages::Count) {
        if (!from_raw) raw_origin->Unmark(page);
        else if (!pages->Written(page)) raw_origin->Mark(page);
    }
#endif
    pages->Mark(page);
}
// Returns true when a page has no physical backing yet (sparse: installed at the write).
bool MarkRange(u64 addr, u64 size, bool from_raw = false) noexcept {
    if (addr >= AddressLimit || size > AddressLimit - addr) {
        revoked.store(true);
        return false;
    }
    bool late = false;
    for (u64 at = addr & ~(Page - 1); at < addr + size; at += Page) {
        const u64 page = Physical(at);
        if (page == Pages::Count) late = true;
        else MarkPage(page, from_raw);
    }
    return late;
}
// Evidence a device page carries: its physical Writer bit, its raw bit, multi-mapping.
u32 PageEvidence(u64 addr) noexcept {
    const u64 physical = Physical(addr);
    if (physical == Pages::Count) return Unmapped;
    u32 found = pages->Written(physical) ? Writer : 0;
#ifdef NX2_COH_DIAG
    if (found && raw_origin && raw_origin->Written(physical)) found = RawWriter;
#endif
    if (HasRaw(addr)) found |= RawBit;
    if (device->AnyBackingMultiMapped(addr & ~(Page - 1), Page)) found |= Multi;
    return found;
}
} // namespace

bool active{};
std::atomic<u64> maxwell_images{};

void Start(bool requested) noexcept {
    pages.reset();
    raw.reset();
#ifdef NX2_COH_DIAG
    raw_origin.reset();
    if (requested && CohDir::settle) raw_origin.reset(new (std::nothrow) Pages{});
#endif
    if (requested && CohDir::settle) {
        pages.reset(new (std::nothrow) Pages{});
        raw.reset(new (std::nothrow) std::array<std::atomic<u64>, RawPages / 64>{});
    }
    active = pages && raw;
    revoked.store(false);
    maxwell_images.store(0);
#ifdef NX2_COH_DIAG
    for (auto& c : diag.reasons) c.store(0);
    for (auto* c : {&diag.maxwell_right, &diag.maxwell_on_native, &diag.native_on_maxwell,
                    &diag.ambiguous, &diag.hinted3d_native_content, &diag.native_raw_only,
                    &diag.content_raw_only, &diag.partial, &diag.d3_static, &diag.d3_refresh,
                    &diag.d3_static_native, &diag.d3_refresh_native}) {
        c->store(0);
    }
#endif
}
void Bind(Memory& memory) noexcept {
    device = &memory;
    if (memory.PhysicalSize() > Pages::Size) revoked.store(true);
}
void Stop() noexcept {
#ifdef NX2_COH_DIAG
    if (active) {
        const auto r = [](Reason why) { return diag.reasons[static_cast<size_t>(why)].load(); };
        LOG_INFO(HW_GPU,
                 "coh_order clean={} content_maxwell={} content_native={} ambiguous={} revoked_dec={} "
                 "multi={} shape={} format={} partial_to_whole={} oracle_maxwell_right={} "
                 "oracle_maxwell_on_native={} oracle_native_on_maxwell={} oracle_ambiguous={} "
                 "hinted3d_native_content={} native_raw_only={} content_raw_only={} d3_static={} "
                 "d3_refresh={} d3_static_native={} d3_refresh_native={} maxwell_images={} revoked={}",
                 r(Reason::Clean), r(Reason::ContentMaxwell), r(Reason::ContentNative),
                 r(Reason::Ambiguous), r(Reason::Revoked), r(Reason::MultiMapped), r(Reason::Shape),
                 r(Reason::Format), diag.partial.load(),
                 diag.maxwell_right.load(), diag.maxwell_on_native.load(),
                 diag.native_on_maxwell.load(), diag.ambiguous.load(),
                 diag.hinted3d_native_content.load(), diag.native_raw_only.load(),
                 diag.content_raw_only.load(), diag.d3_static.load(), diag.d3_refresh.load(),
                 diag.d3_static_native.load(), diag.d3_refresh_native.load(), maxwell_images.load(),
                 int{revoked.load()});
    }
#endif
    active = false;
    device = nullptr;
    pages.reset();
    raw.reset();
#ifdef NX2_COH_DIAG
    raw_origin.reset();
#endif
}
void Revoke() noexcept {
    revoked.store(true);
}

// Producers: mark (or find the mark), then one seq_cst fence before the caller's first byte
// store (mxw-ord C4: neither the RMW nor a relaxed load that sees the bit orders it).
void MarkHost(const u8* host, u64 size, bool from_raw) noexcept {
    if (!device || !size) return;
    const u64 first = PhysicalPage(host);
    if (first == Pages::Count) {
        revoked.store(true);
    } else {
        const u64 last = PhysicalPage(host + size - 1);
        for (u64 page = first; page <= last && page < Pages::Count; ++page) MarkPage(page, from_raw);
    }
}
void Fence() noexcept {
    std::atomic_thread_fence(std::memory_order_seq_cst);
}
void MarkDevice(u64 device_addr, u64 size) noexcept {
    if (!device || !size) return;
    (void)MarkRange(device_addr, size);
    std::atomic_thread_fence(std::memory_order_seq_cst);
}
bool MarkGpu(const Tegra::MemoryManager& memory, u64 gpu, u64 size) noexcept {
    if (!device || !size) return false;
    bool late = false;
    for (u64 at = gpu & ~(Page - 1); at < gpu + size; at += Page) {
        if (const auto addr = memory.GpuToCpuAddress(at)) late |= MarkRange(*addr, Page);
        else late = true;
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);
    return late;
}
void Raw(u64 device_addr, u64 size) noexcept {
    if (!size) return;
    if (device_addr >= AddressLimit || size > AddressLimit - device_addr) {
        revoked.store(true);
        return;
    }
    // Whole words at a time: a bound buffer is reported on every accepted write.
    const u64 last = (device_addr + size - 1) / Page;
    for (u64 page = device_addr / Page; page <= last;) {
        const u64 bits = (std::min)(u64{64} - page % 64, last - page + 1);
        const u64 mask = (bits == 64 ? ~u64{0} : ((u64{1} << bits) - 1)) << (page % 64);
        auto& word = (*raw)[page / 64];
        if ((word.load(std::memory_order_relaxed) & mask) != mask) word.fetch_or(mask);
        page += bits;
    }
}
// Cold: the DMM mapping guard is held; the old backing is still reachable here.
void Release(u64 device_addr, u64 size) noexcept {
    if (!device || !size) return;
    if (device_addr >= AddressLimit || size > AddressLimit - device_addr) {
        revoked.store(true);
        return;
    }
    const u64 last = (device_addr + size - 1) / Page;
    for (u64 page = device_addr / Page; page <= last;) {
        // Boot maps span GiBs: skip clear words whole.
        if (page % 64 == 0 && page + 63 <= last && !(*raw)[page / 64].load(std::memory_order_relaxed)) {
            page += 64;
            continue;
        }
        if (HasRaw(page * Page)) MarkPage(Physical(page * Page), true);
        ++page;
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);
}
// The destination inherits page marks and raw bits; unresolved and mixed sources count.
void CopyDevice(u64 dst, u64 src, u64 size) noexcept {
    if (!device || !size) return;
    if (src >= AddressLimit || size > AddressLimit - src) {
        (void)MarkRange(dst, size);
    } else {
        u32 found = 0;
        for (u64 at = src & ~(Page - 1); at < src + size; at += Page) found |= PageEvidence(at);
        if (found) (void)MarkRange(dst, size, !(found & ~(RawBit | RawWriter)));
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);
}
bool CopyGpu(const Tegra::MemoryManager& memory, u64 dst, u64 src, u64 size) noexcept {
    if (!device || !size) return false;
    u32 found = 0;
    for (u64 at = src & ~(Page - 1); at < src + size; at += Page) {
        const auto addr = memory.GpuToCpuAddress(at);
        found |= addr ? PageEvidence(*addr) : Unmapped;
    }
    bool late = false;
    if (found) {
        const bool from_raw = !(found & ~(RawBit | RawWriter));
        for (u64 at = dst & ~(Page - 1); at < dst + size; at += Page) {
            if (const auto addr = memory.GpuToCpuAddress(at)) late |= MarkRange(*addr, Page, from_raw);
            else late = true;
        }
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);
    return late;
}

namespace {
// After the bytes were read (mxw-ord: read, fence, walk).
u32 Walk(const Tegra::MemoryManager& memory, u64 gpu, u64 size) noexcept {
    std::atomic_thread_fence(std::memory_order_seq_cst);
    if (revoked.load()) return Gone;
    u32 found = 0;
    for (u64 at = gpu & ~(Page - 1); at < gpu + size; at += Page) {
        const auto addr = memory.GpuToCpuAddress(at);
        found |= addr ? PageEvidence(*addr) : Unmapped;
    }
    return found;
}
} // namespace

bool Evidence(const Tegra::MemoryManager& memory, u64 gpu, u64 size) noexcept {
    return Walk(memory, gpu, size) != 0;
}

Reason Refusal(const ImageInfo& info) noexcept {
    // Each admitted shape and format has an offline decoder witness (design section 6):
    // TotK BC1/3/4/5/7, R8, RG8, A8B8G8R8 2D pairs, Odyssey ASTC 4x4, XC-shape RGBA8/R8 volumes.
    using VideoCore::Surface::PixelFormat;
    if (info.num_samples != 1 || info.is_sparse) return Reason::Shape;
    const bool volume = info.type == ImageType::e3D;
    if (!volume && info.type != ImageType::e2D) return Reason::Shape;
    switch (info.format) {
    case PixelFormat::A8B8G8R8_UNORM:
    case PixelFormat::A8B8G8R8_SRGB:
    case PixelFormat::R8_UNORM:
        return Reason::None;
    case PixelFormat::BC1_RGBA_UNORM:
    case PixelFormat::BC1_RGBA_SRGB:
    case PixelFormat::BC3_UNORM:
    case PixelFormat::BC3_SRGB:
    case PixelFormat::BC4_UNORM:
    case PixelFormat::BC5_UNORM:
    case PixelFormat::BC7_UNORM:
    case PixelFormat::BC7_SRGB:
    case PixelFormat::R8G8_UNORM:
    case PixelFormat::ASTC_2D_4X4_UNORM:
    case PixelFormat::ASTC_2D_4X4_SRGB:
        return volume ? Reason::Format : Reason::None;
    default:
        return Reason::Format;
    }
}

bool ContentMaxwell(u32 bytes_per_pixel, u32 width, u32 height, u32 depth, u32 block_height,
                    u32 block_depth, std::span<const u8> guest) noexcept {
    // A DMA or blit surface has no format: its bytes are scored as 1/2/4-byte channels; any
    // other size has no verdict (native).
    using VideoCore::Surface::PixelFormat;
    ImageInfo info{};
    switch (bytes_per_pixel) {
    case 1: info.format = PixelFormat::R8_UNORM; break;
    case 2: info.format = PixelFormat::R8G8_UNORM; break;
    case 4: info.format = PixelFormat::A8B8G8R8_UNORM; break;
    default: return false;
    }
    info.type = depth > 1 ? ImageType::e3D : ImageType::e2D;
    info.size = {width, height, depth};
    info.block = {0, block_height, block_depth};
    info.resources.levels = 1;
    info.resources.layers = 1;
    info.num_samples = 1;
    const auto edges = HintedOrderEdges(info, guest);
    return edges && ClearMaxwell({(*edges)[0], (*edges)[1], true});
}

bool ClearMaxwell(const Score& score) noexcept {
    return score.valid && score.maxwell <= 0.95 * score.native && score.native - score.maxwell >= 0.05;
}

bool Decide(const Tegra::MemoryManager& memory, u64 gpu, u64 size, const ImageInfo& info,
            std::span<const u8> guest, Reason& reason, [[maybe_unused]] u32 decisions) noexcept {
    const u32 found = Walk(memory, gpu, size);
    Score score{};
#ifdef NX2_COH_DIAG
    constexpr bool oracle = true; // DIAG scores every whole hinted decision
#else
    constexpr bool oracle = false;
#endif
    if (found != 0 || oracle) {
        if (const auto edges = HintedOrderEdges(info, guest)) {
            score = {(*edges)[0], (*edges)[1], true};
        }
    }
    bool maxwell;
    if (found & Gone) {
        reason = Reason::Revoked;
        maxwell = false;
    } else if (!found) {
        reason = Reason::Clean;
        maxwell = true;
    } else if (ClearMaxwell(score)) {
        reason = Reason::ContentMaxwell;
        maxwell = true;
    } else if (!score.valid) {
        reason = (found & Multi) ? Reason::MultiMapped : Reason::Format;
        maxwell = false;
    } else {
        const bool clear_native = score.native <= 0.95 * score.maxwell &&
                                  score.maxwell - score.native >= 0.05;
        reason = clear_native ? Reason::ContentNative : Reason::Ambiguous;
        maxwell = false;
    }
    if (maxwell) maxwell_images.fetch_add(1, std::memory_order_relaxed);
#ifdef NX2_COH_DIAG
    diag.reasons[static_cast<size_t>(reason)].fetch_add(1, std::memory_order_relaxed);
    if (score.valid) {
        const bool clear_m = ClearMaxwell(score);
        const bool clear_n = score.native <= 0.95 * score.maxwell && score.maxwell - score.native >= 0.05;
        if (maxwell && clear_n) ++diag.maxwell_on_native;
        else if (!maxwell && clear_m) ++diag.native_on_maxwell;
        else if (maxwell && clear_m) ++diag.maxwell_right;
        else if (!clear_m && !clear_n) ++diag.ambiguous;
    }
    const bool content_native = !maxwell && (reason == Reason::Ambiguous || reason == Reason::ContentNative);
    if (info.type == ImageType::e3D) {
        ++(decisions ? diag.d3_refresh : diag.d3_static);
        if (content_native) {
            ++diag.hinted3d_native_content;
            ++(decisions ? diag.d3_refresh_native : diag.d3_static_native);
        }
    }
    // Evidence from raw bits alone, including Writer marks converted from them (copy, Release).
    const bool raw_only = found != 0 && !(found & ~(RawBit | RawWriter));
    if (raw_only) ++diag.content_raw_only;
    if (!maxwell && raw_only) ++diag.native_raw_only;
    static std::atomic<u32> logged{};
    if (logged.fetch_add(1, std::memory_order_relaxed) < 4096) {
        LOG_INFO(HW_GPU, "coh_order gpu={:#x} size={} type={} format={} {}x{}x{} reason={} evidence={:#x} "
                 "native={:.3f} maxwell={:.3f} valid={} decisions={}",
                 gpu, size, static_cast<u32>(info.type), static_cast<u32>(info.format), info.size.width,
                 info.size.height, info.size.depth, static_cast<u32>(reason), found, score.native,
                 score.maxwell, int{score.valid}, decisions);
    }
#endif
    return maxwell;
}

#ifdef NX2_COH_DIAG
void NotePartial() noexcept {
    ++diag.partial;
}
void NoteRefused(Reason reason) noexcept {
    ++diag.reasons[static_cast<size_t>(reason)];
}
#endif

} // namespace VideoCommon::Coh::Ingress
