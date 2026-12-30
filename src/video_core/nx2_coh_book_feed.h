// SPDX-FileCopyrightText: Copyright 2026 MacGlantine Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <functional>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "common/common_types.h"
#include "common/nx2_page_gate.h"
#include "video_core/nx2_store_short.h"

/// What the book (nx2_coh_book.h) hears, one call for each thing that really happened, in every form. It decides (nx2_book_door.h).
///
/// In the diagnosis form the comparison runs beside it (nx2_coh_book_check.inc): line "coh_book" every 1,800 pictures and at the end. What decides is
/// bytes: of an image or a buffer copy that the book names beside memory, at one place of the command stream.
/// EDEN_NX2_BOOK_PLANT=opstore (a store on a page of the operation's gate the book is not told of), store,unmade,untold,nodue,place,shader,report[:n] or all[:n] plants every nth (64) of these faults.
/// Every call only looks places up and tells the book: no emit, no wait, no lock of a cache. Its own lock is a leaf, the
/// book's comes after it; the book calls nobody.
namespace VideoCommon::Move { struct Shape; }
namespace VideoCommon::CohBook { class View; struct ReportCopy; struct SnapshotProof; }
namespace VideoCommon::CohBook::Feed {

/// Diagnostic catalogue only. A scene can move between nearly 3,000 different pairs
/// during loading. This limit never bounds which copy bytes the book hears about.
inline constexpr size_t MostMovedPairs = 4096;
/// Before installing renderer callbacks. Throws std::runtime_error on a missing table.
void PrepareStart();
/// After the boot self-tests: before it every call returns at once. `pointer`: device address to host pointer, null where
/// unmapped. `closed`: whether the memory page is closed to the game's stores.
/// `stripe`: the lock a store holds from its write until it is told, by host pointer; null: there is none (tests).
void Start(const u8* (*pointer)(void*, u64), bool (*closed)(void*, u64 page, u64 device), std::mutex* (*stripe)(const u8*), void* context);
void End() noexcept;

struct Coverage {
    enum class Kind : u8 { None, Draw, Compute } kind{};
    bool open{}, proven{};
    bool dispatch_runs{}; ///< Direct, nonempty, built and unconditional. Independent of image coverage.
    u64 image_fills{}; ///< bit by storage write in the accepted operation
    u64 width{}, height{};
    u64 area_width{}, area_height{}; ///< A draw's: the host pass, cut to its smallest attachment. 0: not known
    u64 vertex{}, fragment{};
    u32 count{}, topology{}, indexed{}, blend{}, flags{}, first{}, instances{};
    std::array<u8, 8> masks{}, outputs{};
    u64 vertex_address{};
    u32 bound_size{}, stride{}, attribute_format{}, attribute_index{};
    std::array<float, 4> viewport{};
    std::array<u32, 4> scissor{};
    std::array<float, 16> matrix{};
    u32 matrix_mask{}, matrix_cbuf{}, matrix_offset{};
    const char* old_failure{};
    const char* state_failure{};
    const char* proof_failure{};
    const char* source{};
};
/// Whether the operation needs proofs.
[[nodiscard]] bool ProofsOn() noexcept;
/// The proof of the operation under way, by its pipeline. The renderer owns it and makes it once (RasterizerVulkan::ProofOf).
using OpProofs = std::function<const Coverage&(const void* pipeline, bool draw)>;
void SetProofs(OpProofs door) noexcept;
[[nodiscard]] const Coverage& Proofs(const void* pipeline, bool draw) noexcept;
/// Why an output is not proved to be written whole; null: it is. The one rule for both (PaperCovers asks it too).
[[nodiscard]] const char* Covers(const Coverage& coverage, const VideoCommon::Move::Shape& shape, bool attachment, u32 slot, u32 format) noexcept;
/// Return only currently readable memory. Check the page and stripe for each read.
[[nodiscard]] bool PaperInput(u64 address, u32 size, void* dest) noexcept;
/// ... of bytes this draw's window reads, by host address. `held`: no store of the game comes before the chip has read them.
[[nodiscard]] bool WindowInput(u64 host, u32 size, void* dest, bool held) noexcept;
/// ... read from the slice the host made for this draw: counted only.
void SliceInput() noexcept;
/// Why this output of the operation is not proved to cover the whole image; null: it is. (vk_cover_check.h asks before and at the
/// commit; the book gets the same answer.) "read_too": the operation reads the image as well.
[[nodiscard]] const char* PaperCovers(const Coverage& coverage, u64 handle, bool attachment, u32 slot, u32 format) noexcept;
/// The channels an operation has to write to cover a target of this format, a bit each from red on.
[[nodiscard]] u32 PaperChannels(u32 format) noexcept;
/// EDEN_NX2_BOOK with +cover= requests the marker check of whole-write proofs.
[[nodiscard]] std::string_view CoverOption() noexcept;
/// What a gathered binding of a buffer is. `bound` (OpDemand): to the buffer copy; else to a snapshot of memory or a window, and it asks for nothing.
enum class Demand : u8 { Vertex, Index, Indirect, Uniform, Storage, Texel, Count };
/// One write, in guest levels and layers (slices for a volume). layers == -1: the whole depth.
struct Reaches {
    s32 level{}, levels{}, layer{}, layers{};
    u32 slot{8};
    u32 format{~0U}; ///< The view's (PixelFormat): what is written through it. ~0: not said
    bool operator==(const Reaches&) const = default;
};
/// The levels and layers in one word. 0: all of the image, or not said.
[[nodiscard]] constexpr u64 PartOf(const Reaches& r) noexcept {
    return r.levels == 0 ? 0 : u64{1} << 63 | u64(r.level & 0xff) << 40 | u64(r.levels & 0xff) << 32 | u64(r.layer & 0xffff) << 16 | u64(r.layers & 0xffff);
}
/// Whether two parts of one image share a level and a layer. Where nothing is said, or all slices of a volume, they do.
[[nodiscard]] constexpr bool Meet(const Reaches& a, const Reaches& b) noexcept {
    if (a.levels == 0 || b.levels == 0) return true;
    if (a.level >= b.level + b.levels || b.level >= a.level + a.levels) return false;
    return a.layers == -1 || b.layers == -1 || (a.layer < b.layer + b.layers && b.layer < a.layer + a.layers);
}
/// Step 4c, EDEN_NX2_BOOK=op[:N]: the operation the recorder is about to record (nx2_coh_book_op.inc).
struct OpView {
    u64 handle{};         ///< The host image or buffer
    u64 begin{}, end{};   ///< Device range it uses; none: all of it
    bool writes{}, covers{};
    bool in_part{}; ///< `covers` says all of `part`, not of the image
    u32 order{}; ///< Of a write: stores of the program by binding, then the attachments (W4)
    bool noted{}; ///< Of a buffer: its binding notes a use at every draw (BufferCacheRuntime::BookWayOf)
    bool guessed{}; ///< Nobody knows that it is read (an element of a table, a guessed size): it gets what memory has, and no more
    Demand kind{Demand::Count}; ///< Of a buffer that is read
    Reaches part{}; ///< Of an image: what of it is written, or what a sampled read can reach (3.8d). Nothing said: all of it
#ifdef NX2_COH_DIAG
    u16 at{0xffff}; ///< Of a buffer that is read: stage (5: compute) << 8 | binding, for the line "reads a report"
#endif
    bool operator==(const OpView&) const = default;
};
/// Whether a draw covers the one level of the one layer it writes, of an image that has more: W2 on a part (3.7q). The rest of the image is neither read nor written.
[[nodiscard]] bool CoversPart(const Coverage& coverage, const VideoCommon::Move::Shape& shape, const Reaches& part, u32 slot, u32 format);
#ifdef NX2_COH_DIAG
/// The programs of the operation that is taken next, for the line "reads a report"
void OpPrograms(u64 first, u64 fragment) noexcept;
#endif
/// The first pass asks the live flags directly. Only a miss needs a second pass that collects the bindings.
enum class LongWay : u8 { None, Unknown, Image, Buffer, Shared, StaleAlone, Copy, Other, Lacks, Overlap, Count };
struct OpGather {
    std::vector<OpView>* list{};
    bool repeated{};
    LongWay why{};
    void Add(const OpView& binding, const View* view);
    void Window(); ///< It writes memory itself, through a window
};
[[nodiscard]] View ViewOf(u64 handle) noexcept;
[[nodiscard]] bool OpQuiet(LongWay why) noexcept;
/// The door without a walk (BoundProofs): does all that the operation has bound of buffer copies still stand? `walk`: in the diagnosis form one door in 256 that stands walks
/// over its bindings all the same, for OpBoundWalked. True there: the walk found something, so the operation goes the full way.
[[nodiscard]] bool OpBoundStands(u64 stamp, bool draw, bool& walk) noexcept;
[[nodiscard]] bool OpBoundWalked(u64 stamp, bool draw, LongWay why) noexcept;
/// The same question for a clear that names its bytes. A no leaves no operation under way.
void OpQuietClear(LongWay why) noexcept;
[[nodiscard]] bool QuietUnderWay() noexcept;
/// Memory's bytes that were left out (WouldEndPass), by who reads them and by what today's program thinks of them: it knows that the copy is
/// older and will bring them; the chip has written there; it takes the copy for up to date.
enum class Today : u8 { Older, Chip, Current, Count };
void OpLeft(Demand kind, Today today, u64 size) noexcept;
void OpDemand(Demand kind, bool bound, u64 size) noexcept;
/// ... whose size is a guess, and whether the game's own word ends it; bytes of the binding that are not asked for
void OpNamed(bool guessed, bool word, u64 spared) noexcept;
/// The guest's copies: what they read is an input like any other. Under both cache locks, right before the copy is told and recorded; no
/// range: all of the view. The renderer opens the door (vk_book_op.h).
using OpCopies = std::function<void(std::span<const OpView>)>;
void SetCopies(OpCopies door) noexcept;
/// Another device page of this physical page outside the unmapping [begin,end), or zero.
using OpAlias = std::function<u64(u64 page, u64 begin, u64 end)>;
void SetAlias(OpAlias alias) noexcept;
/// `target`: the image it goes into, if it does not surely write all of it (T, then W3).
void CopyReads(u64 handle, u64 begin = 0, u64 end = 0, u64 target = 0, u64 target_begin = 0, u64 target_end = 0) noexcept;
/// ... of whoever reads a buffer copy right after it was obtained, under the buffer cache's lock only. The door takes the other lock if it is
/// free. False: it is not, and what an image has newer is not brought.
using OpObtains = std::function<bool(const OpView&)>;
void SetObtains(OpObtains door) noexcept;
/// True only if the entire requested range was already there. A capture also checks coverage for a clean entry.
bool ObtainReads(u64 handle, u64 begin, u64 end, bool capture = false) noexcept;
enum class Capture : u8 { Group, Hoisted, Slot, Lacking, Pending, Checked, Wrong };
void CountCapture(Capture event) noexcept;
/// A new render target that was not loaded at its creation (texture_cache.h, JoinImages), and those of them that a full clear met first: never loaded.
enum class Target : u8 { Put, Cleared };
void NewTarget(Target event) noexcept;
/// A clear that covers the framebuffer's area, but not this target (texture_cache.h, ClearReachesAll). The first 32 are logged.
void ShortClear(u64 gpu, u32 width, u32 height, u32 area_width, u32 area_height) noexcept;
struct OpSide {
    enum class Kind : u8 { Memory, Image, Buffer, Save } kind{};
    u64 handle{};
    u64 offset{}; ///< In its own guest bytes; of memory: the place in the backing
    u64 device{};
    u64 key{}; ///< The book's, with the edge
};
struct OpRun {
    OpSide from{}, to{};
    u64 place{}, size{};
};
struct OpCarried {
    bool ended_pass{};
    bool page_open{}; ///< A page of the bytes was open right before the recording: nothing was made
    u64 not_held{}, coarse{}; ///< Bytes
    u64 batches{};            ///< Of MOVE
    /// Runs of which only a part was not made (`refused` says nothing of them): which run, from where on in it, how much, why.
    struct Part {
        size_t run{};
        u64 from{}, size{};
        const char* why{};
    };
    std::vector<Part> parts;
    /// Memory's bytes into buffer copies, by the way they took (upload_ways): copies, bytes. Never by MOVE.
    std::array<std::pair<u64, u64>, 4> uploads{};
    u64 upload_differed{}; ///< Of those written directly: bytes that were others before
};
constexpr std::array upload_ways{"direct", "ahead", "slot", "outside"};
/// Why a run was not made: none of the upload ways was free, and today's program would not have ended the pass here. Nobody else is asked.
constexpr const char* WouldEndPass = "would_end_pass";
/// ... or the target has no memory there: whoever brings them, it cannot have them. Nobody else is asked either.
constexpr const char* NoMemory = "no_memory";
/// Bytes that several outputs of one operation write.
struct OpMerge {
    u64 place{}, size{};
    struct Output {
        OpSide side{};
        bool counts{true}; ///< It still held them at the acceptance
        bool covers{};     ///< It writes all of them: it takes part whoever held them, and is the first
    };
    std::vector<Output> outputs; ///< In the order of writing
};
/// The bytes a clear writes for certain, as offsets in the image: told right before it (ImageWritten). `known`: its rectangle, all
/// channels and aspects, no predicate. Else nobody can say later which bytes are the clear's.
void ClearSpans(u64 handle, bool known, std::span<const std::pair<u64, u64>> spans) noexcept;
/// Whether that has to be told: a sampled run.
[[nodiscard]] bool OpOn() noexcept;
/// Counts device pages as watched, or no longer (TextureCache::BookCount).
using OpCount = std::function<void(u64 device, u64 size, s32 delta)>;
/// The page gate (nx2_coh_book_gate.inc), all under the texture cache's lock. Once a picture; before a forced opening; how often the
/// operation counts the page, for who compares counts.
void GateSweep(const OpCount& count) noexcept;
void GateGiveUp(u64 device_page, const OpCount& count) noexcept;
[[nodiscard]] u32 GateCount(u64 device_page) noexcept; ///< (any thread, no lock)
#ifdef NX2_COH_DIAG
inline constexpr size_t GateSampleLimit = 8;
/// Changed device pages, under the gate lock. The callback must not wait for another lock.
bool SampleGateCounts(const std::function<void(u64 device, u32 book)>& inspect);
#endif
/// BookDoor watches a store on a page the book counts. Afterwards no view may still hold
/// the old bytes: the check asks the book itself, not the caller that reported the store.
class GateWatch {
public:
    GateWatch(u64 begin, u64 end, u64 seq) noexcept;
    ~GateWatch();
    GateWatch(const GateWatch&) = delete;
    GateWatch& operator=(const GateWatch&) = delete;

private:
    u64 begin, end, seq, entries{};
    bool on{};
};
struct GateHeard {
    u64 stores{}, lost{}, raced{}; ///< Pages; ... of which the book did not hear (0 expected); ... a view came in meanwhile: nothing is said
};
[[nodiscard]] GateHeard GateStores() noexcept;
/// Takes a debt on device pages (DeviceMemoryManager::TakeDebt).
using OpOwe = std::function<void(u64 device, u64 size, Common::PageGate::Debt& debt)>;
// ---- EDEN_NX2_BOOK=decide (nx2_coh_book_decide.inc)
enum class What : u8;
/// How device pages are counted. Set once; from then on the feed closes pages by itself, on any thread.
void SetGate(OpCount count, OpOwe owe = {}) noexcept;
/// Whether memory has the newest bytes everywhere there. / Whether an image, or a buffer copy, has bytes there that memory lacks.
[[nodiscard]] bool MemoryHas(u64 begin, u64 end) noexcept;
/// The same for a check: the book's own list, counted nowhere. `who`: the first holder found where memory is none.
[[nodiscard]] bool MemoryListed(u64 begin, u64 end, u64* who = nullptr) noexcept;
/// The exact contiguous host slice resolved by the renderer, not a second device translation.
[[nodiscard]] bool MayWindow(u64 host, u64 size, bool* copy = nullptr) noexcept;
#ifdef NX2_COH_DIAG
void CountRoute(bool same) noexcept; ///< A storage slot reached its window: with the same binding, mappings and direct state as last time?
#endif
[[nodiscard]] bool LackedBy(What what, u64 begin, u64 end) noexcept;
/// The same of buffer copies for the front, a thread AHEAD of the recorder that asks some thousand times a picture: no count that both threads would
/// write. One number of the block first, then the page words, and the lock only behind them.
/// Yes also for a copy that has left while its save is under way.
[[nodiscard]] bool BuffersOwe(u64 begin, u64 size) noexcept;
/// Only that: nobody but a save has bytes there. Who reads memory has to wait for its landing.
[[nodiscard]] bool SavesOwe(u64 begin, u64 size) noexcept;
/// ... this view, in its device range (none: all of it); which of a buffer copy's bytes, by address.
[[nodiscard]] bool HasWhatMemoryLacks(u64 handle, u64 begin = 0, u64 end = 0) noexcept;
/// ... or it was drawn into (`drawn`, its cache's word) and a part of it lies on no memory: the book has no opinion on those bytes, no save
/// takes them, and nobody else has them.
[[nodiscard]] bool NoLoadBrings(u64 handle, bool drawn) noexcept;
#ifdef NX2_COH_DIAG
/// Counts: how often that was asked, of these: the cache calls the image drawn into, though memory has all of it (the way through memory is taken now);
/// it does not, though the image has what memory lacks (0 expected: that way was taken before).
void CompareDrawn(bool drawn, bool brings_none) noexcept;
#endif
#ifdef NX2_COH_DIAG
/// Counts: a download ends the mark "drawn into" of the image. image_written_back_nowhere: a part of it lies on no memory, and from now on
/// NoLoadBrings no longer protects what was drawn there. 0 expected.
void WrittenBack(u64 handle) noexcept;
#endif
void OnlyInBuffer(u64 handle, u64 begin, u64 end, const std::function<void(u64 device, u64 size)>& each, bool fence = false) noexcept;
/// T for what memory has: the pages are closed, the buffer copy is entered, then `load` is told each range to upload. Under the buffer cache's lock.
/// K2 for a part of a buffer copy: it needs no T there, all pages say so (or all of the copy does), and nothing is to be loaded. False says
/// nothing. As the words are read, it holds until the acceptance. What it finds is kept for the door (Book::KeepMarked). Recorder, buffer cache lock.
[[nodiscard]] bool BufferMarked(u64 handle, u64 begin, u64 end) noexcept;
/// The same for a binding, which then asks neither for a snapshot nor for a load: counted.
[[nodiscard]] bool BindingMarked(const View& view, u64 handle, u64 begin, u64 end, u64 stamp) noexcept;
/// Counted like its yes, where the same bind has had the answer already.
void BindingMarkedBefore() noexcept;
void TakeMemory(u64 handle, u64 begin, u64 end, const std::function<void(u64 device, u64 size)>& load,
                const std::function<bool(u64 device, u64 size)>& unused = {}) noexcept;
/// A read-only binding may use memory instead of repairing the busy copy. This does not enter the copy.
[[nodiscard]] bool SnapshotFromMemory(u64 handle, u64 begin, u64 end) noexcept;
/// Of a snapshot of memory's bytes [begin, end) in the buffer copy's stead: what it rests on (SnapshotProof), made BEFORE the bytes are read; whether that still holds.
void ProveSnapshot(u64 handle, u64 begin, u64 end, SnapshotProof& proof) noexcept;
[[nodiscard]] bool SnapshotStands(const SnapshotProof& proof, u64 handle) noexcept;
#ifdef NX2_COH_DIAG
/// A snapshot of this command buffer was asked for again: did its proof stand, was it bound (`same`), how many bytes were there to compare.
void CountSnapshot(const SnapshotProof& proof, bool stands, bool same, u64 size) noexcept;
#endif
/// The same bytes must not be writable through a second binding, even through different device addresses.
[[nodiscard]] bool SnapshotConflict(u64 handle, u64 begin, u64 end, u64 other, u64 lo, u64 hi) noexcept;
void BufferUpload(bool binding, u64 before, u64 after) noexcept;
void BufferSnapshot() noexcept;
/// Memory's bytes from `begin` on into `to`, page by page under the stripe, and which of them ([first, second) in `to`) the buffer copy has as well in
/// the same hold: these the chip reads there. No store is under way then, and one before has struck the copy. Not under a stripe; behind the wait for the chip.
void ReadAgreed(u64 handle, u64 begin, std::span<u8> to, std::vector<std::pair<u32, u32>>& agreed) noexcept;
void CountStoreWay(StoreShort::Way way) noexcept; ///< Of a WriteBlock of the recorder
/// Of a row of its stores in one page: `asked` lay there, `done` of them are over; `misplaced`: one went elsewhere than the page tables say. Diagnosis builds.
void CountStoreRow(size_t asked, size_t done, bool misplaced) noexcept;
/// Work of the chip noted by a thread that is not the recorder; `on_row`: on the page into which the recorder is storing a row. 0 expected.
void CountForeignStamp(bool on_row) noexcept;
/// Counts how a vertex or index buffer was bound: `has`: the copy had all bytes; `window`: it had not, and the chip was still writing there. Bound: a
/// copy was really put into a vertex slot (not one that stayed there).
void GeometryWay(bool has, bool window) noexcept;
void GeometryBound() noexcept;
/// Count the same question whether the image's borrowed view or LoadsImage answered it.
void ImageAsked() noexcept;
enum class Loads : u8 { Nothing, Whole, Unnamed };
/// T for an image, before it is used. Whole: all of it has to be loaded from memory now, and nothing is lost by it. Nothing: it lacks nothing of
/// memory's, or the operation's door brings it (`movable`: MOVE can). Unnamed: nobody can say where its bytes lie: once, as it came. / ... by layers of `stride` bytes: `mark` for each to be loaded.
[[nodiscard]] Loads LoadsImage(u64 handle, bool movable) noexcept;
#ifdef NX2_COH_DIAG
/// Count a borrowed hit and compare one in 64 with an independent walk.
void UsedNoLoad(u64 handle, const View& view) noexcept;
void UsedLater(u64 handle, u64 stride, const View& view) noexcept; ///< ... for View::LoadLater
#endif
/// Counts: the asks while it is on come after a first one for the same use, and what they load all the same.
inline constinit thread_local bool asks_again = false;
[[nodiscard]] bool LoadsLayers(u64 handle, u64 stride, bool movable, const std::function<void(u64 lo, u64 hi)>& mark,
                 const std::function<bool(u64 lo, u64 hi)>& due = {}) noexcept;
/// Bytes of the image, by its own offsets, whose load was put off after all: LoadsLayers has named the image there, and it does not have them.
/// None: some are, in an image whose tiles share memory. Nothing is let go there, it is only counted (image_put_off_shared).
void LoadPutOff(u64 handle, std::span<const std::pair<u64, u64>> due) noexcept;
/// Counts (image_held_layers_written): the chip writes into layers whose load still waits. 0 expected: the image would be called the only holder of bytes
/// that never came.
void WroteHeldLayers(u64 layers) noexcept;
/// L: bytes [begin, end) in device addresses of what a ticket saves (SaveBegins). Returns their number: each has landed or is not awaited.
u64 LandTicket(const void* ticket, u64 begin, u64 end, const u8* data, bool ingress = false, bool keep_x8 = false) noexcept;
/// D: read only source pieces that memory holds, then verify the source view still holds them.
/// `mirrored` receives offsets in the original copy. A cancelled read cancels the command.
[[nodiscard]] bool CaptureMirror(u64 buffer, u64 begin, u64 end,
                                 const std::function<bool(u64 device, u64 size)>& read,
                                 std::vector<std::pair<u64, u64>>& mirrored) noexcept;
void MirrorLands(u64 buffer, u64 begin, u64 end, const u8* data) noexcept;
/// EDEN_NX2_BOOK_SAVE_READS: this part of a copy's target gets nothing at once. Between SaveReads::Listen and Owed.
void CopyOwes(u64 begin, u64 end) noexcept;
/// W1 by the place in the backing: memory that no device address shows any more can still be awaited by a save.
[[nodiscard]] bool Running() noexcept;
void StoredAt(u64 place, u64 size, u64 device = 0) noexcept;
/// Whether the book has nothing to do for these stores into the page of the backing at `page`: nobody stands on it. One look for all of them, behind their
/// bytes and a full fence. Diagnosis builds say no: there each store is told by itself all the same, and the look is held against that.
[[nodiscard]] bool RowUnheard(u64 page, u64 device, std::span<const StoreShort::Block> row) noexcept;
void OrderAtDoor() noexcept; ///< Counts: the texel order of an image was decided although none of its bytes came from memory
/// Whether a use needs nothing: the view has the newest bytes of all of its place, or nobody can name them (then its cache's own marks say it).
[[nodiscard]] bool Current(u64 handle) noexcept;
/// Whether nobody else has some of this view's bytes, not even a save.
[[nodiscard]] bool OnlyHere(u64 handle) noexcept;
/// Newer bytes lie over it but for `most` bytes. One word that the book keeps (View::Newest); its places are looked at only behind a yes. No where nobody can say.
[[nodiscard]] bool Overwritten(u64 handle, View view, u64 most) noexcept;
/// OnlyHere, asked by a collector that then keeps the view: counted (coh_op leaving, kept=), and named when it happens to one again and again.
[[nodiscard]] bool KeptUnsaved(u64 handle) noexcept;
/// It alone has bytes and no save of them can ever be made, as it was found before and nothing has changed since: it stays. Asked before a try,
/// so that it costs a collector neither work nor budget.
[[nodiscard]] bool NeverSaved(u64 handle) noexcept;
#ifdef NX2_COH_DIAG
[[nodiscard]] u64 SoleBytes(u64 handle) noexcept; ///< How many bytes nobody else has
[[nodiscard]] std::string SavesOwing(u64 page); ///< The serials of the saves of views that have left which owe this memory page
[[nodiscard]] u64 NewestBytes(u64 handle) noexcept; ///< View::Newest by a walk over all of its rows, with the stores that only left a bit
#endif
/// Whether a save of a view can still land there.
[[nodiscard]] bool SavesOn(u64 begin, u64 end) noexcept;
/// Counts, and names: a forced opening waits for them; memory is read there all the same (0 expected).
void ForcedWaits(u64 begin, u64 end) noexcept;
void ReadBeside(u64 begin, u64 end) noexcept;
/// Images, or buffer copies, that have bytes memory lacks there, but show this memory under another device address: `each` gets their own address of
/// these bytes, behind every lock of the book. A download by address finds only what lies at the address it is given.
void HeldElsewhere(What what, u64 begin, u64 size, const std::function<void(u64 device, u64 size)>& each);
/// Counts: a picture is shown from memory, for no image has it; `brought`: memory did not have all of it. screen_off_recorder: not in
/// the recorder's mode, where nobody waits for the save of a view that has left (0 expected).
void ScreenFromMemory(bool brought) noexcept;
/// Counts: a read waited `us` for the saves of views that have left; asked again, some of its bytes may still be missing (read_saves_left, 0 expected).
/// The first eight have a line with their callers.
void ReadWaited(u64 begin, u64 size, u64 us) noexcept;
/// P: asked, handed over by an idle buffer copy (`idle`: its bytes, null if the chip may still use them), struck and opened. Under both cache locks.
/// `striped`: the caller holds the page's stripe. `failed`: recorder only, after FlushRegion and the second debt check;
/// returns the number of bytes only an unsaved view held. A force request alone never discards bytes.
/// `before`: called once where a copy has to hand bytes over, before `idle` is asked; the page is looked at again behind it.
[[nodiscard]] bool OpenPage(u64 device_page, bool force, bool striped, const std::function<const u8*(u64 handle, u64 device, u64 size)>& idle,
                            u64* failed = nullptr, const std::function<bool()>& before = {}) noexcept;

/// Why a buffer copy could not hand its bytes over: whoever opens may not take them (it is no store or read of the game that waits), the chip
/// has not finished with them, a copy into them is still to come, a word is held back, or the processor cannot reach them.
enum class WhyBusy : u8 { NotAllowed, InUse, Transfer, Held, Unmapped };
void Busy(WhyBusy why) noexcept;

/// Whoever can save a view that leaves (renderer_vulkan/vk_book_saves.h). False: it cannot, and nothing was recorded.
class OpSaver {
public:
    virtual ~OpSaver() = default;
    /// Asked before a page is closed for the save. `never`: null, or why the image, as it is, cannot be saved at all. False and null: no room now.
    /// `for_good`: that lies in its kind of image, which never changes.
    [[nodiscard]] virtual bool MaySave(void* image, const char*& never, bool& for_good) = 0;
    /// What kind of image it is, for the one line that names a refusal.
    [[nodiscard]] virtual std::string KindOf(void*) {
        return {};
    }
    virtual bool SaveImage(void* image, u64 serial) = 0;
    virtual bool SaveBuffer(u64 handle, u64 begin, u64 end, u64 serial) = 0;
};
void SetSaver(OpSaver* now) noexcept;
/// The view is about to leave, its count and its place are still there (nx2_coh_book_saves.inc). `image`: the cache's own; null: a buffer copy.
/// `readable`: a copy out of it may still be recorded. If not, what only it has is lost with it, and counted.
void Leaving(u64 handle, void* image, bool readable, const OpCount& count, const OpOwe& owe) noexcept;
/// The save's bytes are here: they go into memory where they are still awaited. `native`: in the emulator's own texel order (Coh::Ingress). `mask`: where the view had texels; none: everywhere.
void LandSave(u64 serial, std::span<const u8> guest, std::span<const u8> mask, bool native = false) noexcept;
void EndSave(u64 serial) noexcept;
/// Whether any of it is still to land.
[[nodiscard]] bool SaveAwaited(u64 serial) noexcept;
/// The page of the backing is to be opened by force.
void SavesGiveUp(u64 page) noexcept;
/// Whoever can move bytes (renderer_vulkan/vk_book_op.h).
class OpCarrier {
public:
    virtual ~OpCarrier() = default;
    /// Whether each of these pages of the backing is closed to the game's stores, asked under the gate's own lock (GateClosedLocked), not by
    /// a hint. Both cache locks are held from the first question to the recorded move.
    virtual bool AllClosed(std::span<const u64> pages) = 0;
    /// Whether these bytes of a buffer copy can be written before everything that is recorded: no use, no transfer under way.
    virtual bool Unused(const OpSide& to, u64 size) = 0;
    /// All runs in one batch, sources as before it. Sets the reason for each run it could not make. Asks for their pages (AllClosed) as the
    /// last thing before it records.
    virtual OpCarried Carry(std::span<const OpRun> runs, std::span<const char*> refused) = 0;
    /// The check, first half: all of the target's bytes, before anything is carried. False: not this one.
    /// Bytes [begin, end) of it, and no more than the carrier can take: of a buffer copy these, of an image the layers they are in.
    virtual bool Before(const OpSide& target, u64 begin, u64 end) = 0;
    /// Whether a look that nobody needs may take room now: those at moves come first.
    [[nodiscard]] virtual bool Idle() = 0;
    /// Second half: its bytes now, and those of `expected`, what the book said before the operation of each byte that is new there.
    /// None of it is read by MOVE. The answer comes with OpChecked, when the chip has passed it.
    /// `expected` is never empty. False: one of them cannot be read as the guest's bytes, or there is no room: nobody looks.
    [[nodiscard]] virtual bool After(std::span<const OpRun> expected) = 0;
    virtual void Count(u64 device, u64 size, s32 delta) = 0;
    /// W4: the pictures from before of these outputs, in front of the work. False: they cannot be brought as bytes.
    virtual bool Keep(std::span<const OpMerge> pieces) = 0;
    /// ... and behind it: the last output that counts gets what the last one that was hit wrote.
    virtual bool Merge(std::span<const OpMerge> pieces) = 0;
};
/// Whether this operation is to be looked at. Once for each.
[[nodiscard]] bool OpWanted() noexcept;
/// After its last bind, before its pass; under both cache locks. The bytes its views lack are in them after this.
/// `own`: it is a copy of the game, no operation of the fabric.
void Operate(std::span<const OpView> views, OpCarrier& carrier, bool own = false) noexcept;
/// What was said of an output at the door (Covers); null: proved. / The operation about to be accepted may not run after all: nothing that was
/// proved at the door counts.
void OpCovered(u64 handle, const char* why) noexcept;
/// The same answer for whoever checks it; "not_asked": the operation under way said nothing of this output.
[[nodiscard]] const char* OpCovers(u64 handle) noexcept;
/// Diagnostic: which source/target geometry caused a layout refusal.
void OpLayout(std::string shapes, u64 size, u64 place);
void OpUncertain() noexcept;
/// The operation is recorded and accepted, whatever came first: what has to stand behind it is recorded now.
[[nodiscard]] bool OpHasMerge() noexcept;
void OpRecorded(OpCarrier& carrier) noexcept;
[[nodiscard]] const u8* OpMemory(u64 place) noexcept;
/// The last permit, right before the batch is recorded, when every pass has ended and all memory was found: each page by itself under its
/// stripe. Its pages were asked again a moment before (OpCarrier::AllClosed). The views were entered before their bytes were read, so a store
/// since then has struck them, and what moves there now harms nobody. `staged`: where memory's bytes of this run stand (null: they come from
/// a view). They are brought up to date here; where they were older and the view is still named, a store was told to nobody.
struct OpStaged {
    OpRun run;
    u8* bytes{};
};
void OpPermit(std::span<const OpStaged> runs) noexcept;
/// Memory's bytes of an expected run, for the check. False: a store is under way there, or came since.
[[nodiscard]] bool OpReadMemory(const OpRun& run, u8* dest) noexcept;
/// `wrong`: bytes of the target that are not what they should be; `differed`: bytes that had to arrive and were others before.
/// `beside`: of the wrong ones, bytes that nobody asked for. `later`: of two pictures of a view that nothing was moved into, bytes in which a
/// third one differs from the second. `target`: the view, for its history.
void OpChecked(u32 planted, u64 wrong, u64 beside, u64 later, u64 differed, u64 carried, u64 target, const std::string& what,
               u64 first_place = ~u64{0}, u64 other_form = 0) noexcept; ///< `first_place`: of the first wrong byte that was asked for, in the backing. `other_form`: bytes that
                                                                        ///< differ only in how B10G11R11 writes what is no number (Move::ByValue)
/// Which planted fault the one under way has. 0: none. OpAgreed: it compares two holders of the same bytes, and nothing was moved.
constexpr u32 OpAgreed = 0x100;
[[nodiscard]] u32 OpPlanted() noexcept;
struct OffRecorder {
    OffRecorder(u64 begin, u64 size) noexcept;
    ~OffRecorder();
    bool outer;
};

// ---- Who is there: the one entrance. What holds or shows bytes of guest memory comes, gets another list and leaves here and nowhere else.
// A direct window does not: it has no bytes of its own, to the book it is memory.
enum class What : u8 { Image, Buffer, Shader };
struct Piece;
/// Gives a view's memory as a list; nothing: nobody can name it.
using PiecesOf = std::function<void(std::vector<Piece>&)>;
/// Before its first byte is read, copied or drawn. It enters once: a call for one that is there is refused, and counted (coh_births again=).
/// `pieces`: its memory, if that is not all of [begin, end); asked again when a mapping came meanwhile.
void Entered(What what, u64 handle, u64 begin, u64 end, const PiecesOf& pieces = {}) noexcept;
/// Whether it is there.
[[nodiscard]] bool Knows(u64 handle) noexcept;
/// `size` bytes of the image from `offset` on are at `device`.
struct Piece {
    u64 offset{}, device{}, size{};
};
/// Bytes [lo, hi) of the image are texels of the level. What none of them names is padding, or another image's (a slice of a volume).
struct Texels {
    u64 lo{}, hi{};
    s32 level{}, layer{};
    bool rest{}; ///< (ImageShows) GOBs in which not every byte is a texel's
};
/// A GOB in which not every byte is a texel's: its first byte in the image, and which ones are (rule 3.7e, nx2_coh_book_texels.inc).
struct Bare {
    u64 at{};
    std::array<u64, 8> texels{};
    [[nodiscard]] bool Texel(u64 k) const noexcept { return (texels[k / 64] >> k % 64 & 1) != 0; }
    /// Where the run ends, `end` at most, that is all like `k`.
    [[nodiscard]] u64 RunEnd(u64 k, u64 end) const noexcept {
        const bool texel = Texel(k);
        while (k < end) {
            const u64 other = (texel ? ~texels[k / 64] : texels[k / 64]) >> k % 64;
            if (other != 0) return (std::min)(k + std::countr_zero(other), end);
            k = (k / 64 + 1) * 64;
        }
        return end;
    }
};
/// Whole GOBs with texels only; on linear images just their rows. A hole between them is never part of the image. `bare`: those marked `rest`. `block`: see Entry.
void ImageShows(u64 handle, std::vector<Texels> gobs, bool slice, std::vector<Bare> bare = {}, s32 block = -1) noexcept;
/// Whether it is still to be told.
[[nodiscard]] bool WantsShows(u64 handle) noexcept;
/// The image's memory is a list; none: nobody can name it.
void Listed(u64 handle, std::span<const Piece> pieces) noexcept;
void AddedHandle(u64 handle, u64 other) noexcept;
/// Something enters (`what`, for the line) / under a handle that has not left. Counted in the diagnosis form, by thread.
#ifdef NX2_COH_DIAG
void Enters(const char* what, u64 handle) noexcept;
void EntersAgain() noexcept;
#else
inline void Enters(const char*, u64) noexcept {}
inline void EntersAgain() noexcept {}
#endif
void Left(u64 handle) noexcept;
/// The device pages have other memory now, or (`gone`, told before it happens) will have none.
void Remapped(u64 begin, u64 size, bool gone) noexcept;
/// The device table has forgotten what Remapped(..., true) named last.
void Unmapped() noexcept;
/// The operation under way is accepted, with all its outputs (Coh::CommitOp).
void OperationAccepted() noexcept;
/// Memory was given back to the guest's heap: bytes [place, place + size) of the backing. What was on its way there is nobody's.
void GivenAway(u64 place, u64 size) noexcept;

// ---- What is written
/// Bytes of the game are in memory: a store, a report's value.
void Stored(u64 begin, u64 end) noexcept;
/// The device page lost its protection.
void Opened(u64 device_page) noexcept;
/// Through the buffer copy (Into says which; else the ones in use there), or (`window`) into memory itself.
/// X: the buffer cache queues a possible download at an accepted copy write.
using FenceWrite = std::function<void(u64 device, u64 size)>;
void SetFenceWrite(FenceWrite queue) noexcept;
void Written(bool window, u64 begin, u64 end, bool may) noexcept;
/// What stands behind a write of the chip: the buffer copy that was bound, and for a storage binding whose it is and how far its
/// shader is known to write.
enum Why : u32 { // (below it: StorageBufferDescriptor::written_bound_reject)
    Proven = 0x20000, ///< The bound was evaluated, or every write is at a constant offset
    PointerChanged,   ///< There is a bound, but the uniform word its offsets start from is another one now, or not known
    WordUnknown,      ///< There is a bound, but a word or count it needs is not known (also an indirect dispatch)
    Table,            ///< A draw's binding out of a table: no bound is looked for
};
enum class Dma : u8 { None, Copy, Clear };
/// What a dispatch writes through one storage binding (WriteReachTable), in device addresses, within the binding.
struct DispatchWrites {
    static constexpr size_t Most = 4;
    struct Piece {
        u64 lo{}, hi{};
    };
    bool known{};            ///< Else nothing here says anything: use the bound there was
    bool gaps{};             ///< Bytes of [lo, hi) outside the pieces may be written too
    u8 count{};              ///< Pieces. None and no gaps: the dispatch writes nothing here
    u64 lo{}, hi{};          ///< Nothing is written outside
    std::array<Piece, Most> pieces{}; ///< Each byte of them is written for certain

    /// The same cuts at the Take and at acceptance. A hole outside the pieces
    /// is either a possible write (W3), or not written at all.
    void ForEach(auto&& write) const {
        u64 at = lo;
        for (u8 i = 0; i < count; ++i) {
            if (gaps && at < pieces[i].lo) write(at, pieces[i].lo, true);
            write(pieces[i].lo, pieces[i].hi, false);
            at = pieces[i].hi;
        }
        if (gaps && at < hi) write(at, hi, true);
    }
};
/// Why a dispatch has it or not. In the order they are looked at.
enum class ReachState : u8 { Known, NoProgram, Indirect, WordUnknown, PointerChanged, Waiting, LooseOutside, Failed };
/// One dispatch asked, `ns` on the renderer's thread.
void ReachAsked(ReachState state, u64 ns) noexcept;
/// Why a storage writer was routed to a copy. Evidence on the reservation, not a permission.
enum class Beside : u8 { Other, Policy, Hot, Demoted, Mapping, Slice, Alias, Output, Book, Lease, Copy, Targets, Feedback, Count };
struct Bound {
    u64 buffer{};  ///< Its host handle; 0: nobody said
    u64 program{}; ///< The shader's hash
    u32 why{};
    DispatchWrites reached{}; ///< A compute binding's: where it is known, it is what is told, and no guess
    u8 stage{}, index{}; ///< Stage 5: compute
    Beside beside{};
    bool storage{};      ///< A shader's storage binding: the members above say whose
    bool guessed{};      ///< Its size is a guess, and nothing proves how far it writes
    Dma dma{};
    u64 word_reach{}; ///< The descriptor's size word, from the binding's start on; no proof. A guessed write ends there
};
/// What this thread marks as written while one lives goes there.
class Into {
public:
    explicit Into(const Bound& bound) noexcept;
    ~Into();
    Into(const Into&) = delete;
    Into& operator=(const Into&) = delete;

private:
    Bound outer;
};
[[nodiscard]] Bound Now() noexcept;
/// The operation's reservation array was full: this output cannot be audited.
void BindOverflow() noexcept;
/// Resolving an accepted binding tells the book its whole reach as one output. Do not count the same write twice.
class Resolves {
public:
    Resolves(const Bound& bound, bool window, u64 begin, u64 end, bool accepted) noexcept;
    ~Resolves();
    Resolves(const Resolves&) = delete;
    Resolves& operator=(const Resolves&) = delete;
};
/// An accepted write into the image. `may`: it is not proven to cover it.
void ImageWritten(u64 handle, bool may, bool clear, Reaches reaches = {}, bool null_view = false, bool copy = false, bool attachment = false) noexcept;

// ---- Programs and reports
/// The program is used for a draw or dispatch.
void ShaderUsed(u64 program) noexcept;
enum class ProgramEvent : u8 { Header, Mesh, Missing, Before, Size, Hash, After, Register, Fetched, Dropped, PrepMesh, PrepBusy, PrepLate, PrepMade,
                               Kept, KeptOther, KeptHeld, GoneByPage, GoneByStore, GoneByBook }; ///< Kept: the last result was used, its bytes are the same; KeptOther: not; KeptHeld: `begin` = bytes kept in all. Gone: why it left the cache
void CountProgram(ProgramEvent event, u64 begin, u64 size) noexcept;
/// A bound target that a draw's mask leaves out, at the quiet question of each draw, and again (`list`) where the operation goes the long way.
void CountMasked(bool list) noexcept;
/// A storage image of a dispatch, at the proof before the operation.
void CountStorageTarget(bool proven) noexcept;
/// Bound to the counted source bytes, not a guest address that can change owner.
[[nodiscard]] bool ProgramCurrent(u64 handle, bool taking = false, const View* view = nullptr) noexcept;
/// A report over these bytes is accepted, its value comes later (Q). At the emit itself, in every mode of the fabric.
void ReportBegins(u64 begin, u64 end) noexcept;
/// While one lives, a store or a window's write this thread tells of just these bytes is the report itself, told to the
/// book from its packet on: no other store. (All else it tells is what it says.)
struct ReportTelling {
    ReportTelling(u64 begin, u64 size) noexcept;
    ~ReportTelling();
    u64 outer_lo, outer_hi;
};
/// Who will bring the value of the report this thread just accepted there: a query, or a held word (HeldWords::Enter). Every
/// report gets one; two reports of one place are told apart by nothing else.
/// The immutable name, for a query object or slot may be reused, and the place in memory where it was accepted. Whoever ends it (ReportOver) keeps that place with
/// it: its device address can be mapped elsewhere by then, or nowhere. All bits set: there is no such report.
struct NamedReport {
    u64 report{}, place{~u64{0}};
};
NamedReport ReportNamed(u64 begin, u64 id) noexcept;
/// One question per SyncValues list, after its last obtain. No Take before recording.
void ReportCopies(std::span<ReportCopy> copies) noexcept;
void ReportCopyRepeat() noexcept;
void ReportCopyOverlap() noexcept;
[[nodiscard]] constexpr u64 HeldReport(u64 word) noexcept {
    return word << 1 | 1; // (a query's is its address: even)
}
/// What this thread writes as a report's value while one lives is that report's.
struct ReportOf {
    explicit ReportOf(u64 id) noexcept;
    ~ReportOf();
    u64 outer;
};
/// These bytes of a report's value are in memory. The report waits for the rest of them.
void ReportWritten(u64 begin, u64 end) noexcept;
// A permission is local to one uninterrupted backing-stripe hold. Acquired
// before HeldWords::Land, confirmed after it, never under HeldWords::mutex.
struct ReportPermission {
    u64 place{}, ticket{};
    u32 mask{};
    bool newer{};
    bool gone{}; ///< Its report is over already: the kernel gave the page back since the packet, the bytes are somebody else's (3.9m)
    void Store(u8* target, const u8* bytes, u32 size) const noexcept;
    void Applied(bool provisional = false) const noexcept;
    void Reduced(u32 told, u32 value) const noexcept;
};
[[nodiscard]] u64 ReportTicket(const u8* target, u64 id, bool* gone = nullptr) noexcept;
[[nodiscard]] ReportPermission PermitReport(const u8* target, u32 size, u64 id = 0, bool provisional = false) noexcept;
/// Whoever brings it is done with it: nothing more comes. / A store came over it, says the query cache.
void ReportOver(u64 begin, u64 id, u64 place) noexcept;
void ReportDropped(u64 begin, u64 id, u64 place) noexcept;
/// The image (`ranges`: offsets, from `image_begin` on) / the buffer copy reads memory there, from now on.
void ImageLoads(u64 handle, u64 image_begin, std::span<const std::pair<u64, u64>> ranges) noexcept;
/// ... and that load was put off: nothing came.
void ImageLoadDropped(u64 handle, u64 image_begin, std::span<const std::pair<u64, u64>> ranges) noexcept;
void BufferLoads(u64 begin, u64 end) noexcept;
/// The image was filled with zeros: nobody's bytes.
void ImageZeroed(u64 handle) noexcept;
/// Between two images. `ranges`: device ranges that keep their address, `moved`: of the target, where texels from elsewhere went.
/// None of both: nobody can name them. With `gpu`: the ranges use the GPU bases of the source and target;
/// both entries must still name the same backing bytes there.
void ImageCopied(u64 from, u64 to, std::span<const std::pair<u64, u64>> ranges, std::span<const std::pair<u64, u64>> moved = {},
                 std::optional<std::pair<u64, u64>> gpu = {}, bool converts = false) noexcept;
void BufferJoined(u64 to, u64 from) noexcept;
/// A clear's constant, still the newest there, was filled into the buffer copy.
void Filled(u64 begin, u64 end) noexcept;

// ---- What goes to memory
/// `ticket`: its address, from SaveBegins to SaveEnds. `image`: the host image, 0 for the buffer copy.
void SaveBegins(const void* ticket, u64 image, u64 begin, u64 end) noexcept;
void Landed(const void* ticket, u64 begin, u64 end) noexcept;
void SaveEnds(const void* ticket) noexcept;
/// Adds the memory pages where the save still brings bytes. False if one of them is not owed by it: nothing keeps that one closed.
[[nodiscard]] bool SavePages(const void* ticket, std::vector<u64>& pages);
/// The held word of a "done" is due on this memory page.
[[nodiscard]] bool WordOnSavePage(u64 page) noexcept;
#ifdef NX2_COH_DIAG
/// A report or a held word is due there.
[[nodiscard]] bool ReportOnPage(u64 page) noexcept;
/// A save or a report is due on one of these bytes of memory (at most 64).
[[nodiscard]] bool DueOnBytes(u64 place, u32 size) noexcept;
#endif
/// Why a save did not bring something, as far as whoever lands it can say. What is still due when it ends is counted (line `save_ends`).
enum class Unlanded : u8 { NeverAsked, LeftOut, NoMapping, Short, Exception, Planted, Leaving, Count };
void SaveUnlanded(const void* ticket, Unlanded why) noexcept;
/// EDEN_NX2_BOOK_SAVE_DUE=plant: whether this image save shall find no mapping for this part, until one was caught.
[[nodiscard]] bool PlantUnmapped(const void* ticket) noexcept;
/// The buffer copy's bytes went into memory in one step (W1b), or were found equal there.
void BufferBrought(u64 begin, u64 end) noexcept;
/// Bytes nobody can name were put into memory there: older than what the views have, if any has it.
void MemoryGot(u64 begin, u64 end) noexcept;

// ---- The comparison
/// A piece of an image that the book names beside another view or memory (`older`: that it says is older than memory).
struct Look {
    struct Side {
        u64 handle{}; ///< The host image or buffer; 0: memory
        u64 offset{}; ///< In its own guest bytes
        u64 device{}; ///< Where the cache finds it: two images can show one place at two device addresses
        bool buffer{};
        u64 key{}; ///< The book's, with the edge: which of the places it shows
    };
    std::array<Side, 2> sides;
    u64 serial{}, place{}, size{};
    bool older{};
    bool used{}; ///< ... and it was used so
};
constexpr u64 LookBytes = 64 << 10;
/// At the end of a picture: pieces of images that were looked at least. `max` at most.
[[nodiscard]] std::vector<Look> WantLooks(size_t max) noexcept;
/// Right after a copy between two images was recorded: a piece both have now.
[[nodiscard]] std::vector<Look> WantPair(u64 from, u64 to) noexcept;
/// Memory's bytes there now: what stays of them where a view has no texel. False: the book says something else meanwhile.
[[nodiscard]] bool BeginLook(const Look& look, std::span<u8> memory) noexcept;
/// The chip has passed them. `b` of a look at memory: what BeginLook gave. `gaps`: a view has no texels for some of the bytes.
/// `moved`: bytes that really came from the views, of the side with fewer. None: no evidence.
/// `packed`: one of them is B10G11R11: words that say the same there are the same (Move::SameNumbers).
/// `other_order`: the two images keep the bytes of a GOB in different orders (native, Maxwell): the same texels lie elsewhere.
void EndLook(const Look& look, std::span<const u8> a, std::span<const u8> b, bool gaps, bool other_order, u64 moved, bool packed = false) noexcept;
/// MOVE could not bring it, and why.
void RefusedLook(const Look& look, const char* why) noexcept;
/// The image is used by the operation being set up, its loads and copies are recorded. `by_layer`: of an image in layers only
/// the layers in use are ever loaded, so what it lacks says nothing.
/// True: the check wants to know where the image has texels (ImageTexels).
[[nodiscard]] bool ImageUsed(u64 handle, bool by_layer) noexcept;
void ImageTexels(u64 handle, std::vector<Texels> texels) noexcept;
/// A piece of a buffer copy that is worth a look (size 0: none), and its bytes if the chip does not use them.
[[nodiscard]] std::pair<u64, u64> WantBuffer() noexcept;
void CompareBuffer(u64 begin, std::span<const u8> bytes) noexcept;
/// Under the stripe, before anything lands on this device page.
void BeforeLanding(u64 device_page) noexcept;
/// The saves of a fence are recorded / once a picture.
void Fence() noexcept;
void Frame() noexcept;

} // namespace VideoCommon::CohBook::Feed
