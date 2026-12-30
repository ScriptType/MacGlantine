// SPDX-FileCopyrightText: Copyright 2026 MacGlantine Project
// SPDX-License-Identifier: GPL-3.0-or-later

// Shared coverage proofs and the inputs used to establish them. Included by the book feed.
namespace {
namespace Ways = VideoCommon::Move;
struct Volume {
    u64 calls{}, bytes{};
    void Add(u64 n) { ++calls; bytes += n; }
};
} // Anonymous namespace

static u32 Channels(VideoCore::Surface::PixelFormat format) {
    using enum VideoCore::Surface::PixelFormat;
    switch (format) {
    case R8_UNORM: case R8_SNORM: case R8_SINT: case R8_UINT:
    case R16_FLOAT: case R16_UNORM: case R16_SNORM: case R16_UINT: case R16_SINT:
    case R32_FLOAT: case R32_UINT: case R32_SINT: return 1;
    case R8G8_UNORM: case R8G8_SNORM: case R8G8_SINT: case R8G8_UINT:
    case R16G16_UNORM: case R16G16_FLOAT: case R16G16_UINT: case R16G16_SINT: case R16G16_SNORM:
    case R32G32_FLOAT: case R32G32_SINT: case R32G32_UINT: return 3;
    case R5G6B5_UNORM: case B5G6R5_UNORM: case B10G11R11_FLOAT: case R32G32B32_FLOAT: return 7;
    default: return 15;
    }
}

/// `b`: why the state does not let the operation cover the image; `a`: why that is not proved (b's reason first). Null: nothing.
struct NotCovered { const char *a{}, *b{}; };
/// Whether a target drawn through a view of `format` is judged by that view's channels: the same texels, read as other numbers. Channels() names fewer than
/// four only for a format without any other bits, so a draw that writes all it names writes every bit of the image's texel.
static bool SameTexels(u32 format, const Ways::Shape& shape) {
    if (format == static_cast<u32>(shape.format)) return true;
    return format < static_cast<u32>(VideoCore::Surface::PixelFormat::MaxColorFormat) && shape.tile.width == 1 && shape.tile.height == 1 &&
           VideoCore::Surface::BytesPerBlock(static_cast<VideoCore::Surface::PixelFormat>(format)) == shape.bytes &&
           VideoCore::Surface::DefaultBlockWidth(static_cast<VideoCore::Surface::PixelFormat>(format)) == 1 &&
           VideoCore::Surface::DefaultBlockHeight(static_cast<VideoCore::Surface::PixelFormat>(format)) == 1;
}
static NotCovered WhyUncovered(const Coverage& coverage, const Ways::Shape* shape, bool attachment, u32 slot, u32 format) {
    const bool draw = coverage.kind == Coverage::Kind::Draw;
    const char *why_a = nullptr, *why_b = coverage.state_failure;
    if (!why_b) why_b = !coverage.open ? "state" : !shape ? "shape" :
        draw && (!attachment || slot >= 8) ? "not_color" :
        shape->format >= VideoCore::Surface::PixelFormat::MaxColorFormat || shape->planes ? "depth" :
        shape->size.width > coverage.width || shape->size.height > coverage.height ? "extent" :
        draw && (shape->size.width != coverage.width || shape->size.height != coverage.height) ? "target_size" :
        draw && (coverage.area_width != coverage.width || coverage.area_height != coverage.height) ? "render_area" :
        draw && !SameTexels(format, *shape) ? "view_format" : // (the masks and outputs are the view's channels)
        shape->layers != 1 || shape->size.depth != 1 || shape->levels.size() != 1 ? "subresources" : nullptr;
    if (draw && !why_b) {
        const u32 required = Channels(static_cast<VideoCore::Surface::PixelFormat>(format));
        why_b = (coverage.blend >> slot) & 1 ? "blend" :
            (~coverage.masks[slot] & required) != 0 ? "mask" :
            (~coverage.outputs[slot] & required) != 0 ? "output" : nullptr;
    }
    const bool full_image = !draw && !attachment && slot < 64 &&
        (coverage.image_fills & (u64{1} << slot)) && shape && !shape->scaled && !shape->planes &&
        shape->format < VideoCore::Surface::PixelFormat::MaxColorFormat;
    if (full_image) why_b = nullptr;
    why_a = why_b ? why_b : !coverage.proven ? (coverage.proof_failure ? coverage.proof_failure : "position") :
        shape->scaled || shape->refusal != Ways::Refusal::None ? "layout" : nullptr;
    // A whole overwrite needs no source layout and takes the ordinary W2
    // path through Accepted/CoverParts, including a MOVE-refused volume.
    if (full_image) why_a = nullptr;
    return {why_a, why_b};
}

bool ProofsOn() noexcept {
    return OpOn();
}
static OpProofs proofs_door;
void SetProofs(OpProofs door) noexcept {
    proofs_door = std::move(door);
}
const Coverage& Proofs(const void* pipeline, bool draw) noexcept {
    static const Coverage none;
    return proofs_door ? proofs_door(pipeline, draw) : none;
}
const char* Covers(const Coverage& c, const Ways::Shape& shape, bool attachment, u32 slot, u32 format) noexcept {
    return c.kind == Coverage::Kind::None ? "none" : WhyUncovered(c, &shape, attachment, slot, format).a;
}
bool CoversPart(const Coverage& c, const Ways::Shape& shape, const Reaches& part, u32 slot, u32 format) {
    if (c.kind != Coverage::Kind::Draw || !c.proven || part.levels != 1 || part.layers != 1 || part.level < 0 || part.layer < 0) return false;
    if (static_cast<size_t>(part.level) >= shape.levels.size() || static_cast<u32>(part.layer) >= shape.layers || (shape.levels.size() == 1 && shape.layers == 1)) return false;
    if (shape.size.depth != 1 || shape.tile.width != 1 || shape.tile.height != 1 || !shape.memory.empty()) return false;
    Ways::Shape one = shape;
    one.size.width = (std::max)(shape.size.width >> part.level, 1U);
    one.size.height = (std::max)(shape.size.height >> part.level, 1U);
    one.levels = {shape.levels[part.level]};
    one.layers = 1;
    return Covers(c, one, true, slot, format) == nullptr;
}
bool PaperInput(u64 address, u32 size, void* dest) noexcept {
    if (!ProofsOn() || (size != 1 && size != 2 && size != 4) || address % size || address + size < address) return false;
    std::scoped_lock lock{names_mutex};
    const u64 place = PlaceOf(address);
    if (place == Nowhere || place % size || size > backing_size - place) return false;
    // Like a byte comparison: a store may be between writing the word and
    // telling the book. Never wait for its stripe under a cache lock.
    const Stripes stripes{place, size};
    if (!stripes || !The().MayOpen(place, place + size)) return false;
    // A page that is open can have been stored to since the chip's own copy was taken, and nobody was told: no proof from there.
    if (!page_closed(memory_context, place / PageSize, address / PageSize)) {
        ++seen.proof_open;
        return false;
    }
    std::memcpy(dest, backing + place, size);
    return true;
}
void SliceInput() noexcept {
    ++seen.proof_slice;
}
bool WindowInput(u64 host, u32 size, void* dest, bool held) noexcept {
    // An open page says nothing here: the chip reads memory itself, not a copy that a store could have passed by.
    if (!OpOn() || !MayWindow(host, size)) return false;
    if (!held) {
        ++seen.proof_unheld;
        return false;
    }
    std::memcpy(dest, reinterpret_cast<const void*>(host), size);
    ++seen.proof_window;
    return true;
}
const char* PaperCovers(const Coverage&, u64 handle, bool, u32, u32) noexcept {
    return OpCovers(handle);
}
u32 PaperChannels(u32 format) noexcept { return Channels(static_cast<VideoCore::Surface::PixelFormat>(format)); }
OffRecorder::OffRecorder(u64, u64) noexcept : outer{off_recorder} {
    off_recorder = true;
}
OffRecorder::~OffRecorder() { off_recorder = outer; }
