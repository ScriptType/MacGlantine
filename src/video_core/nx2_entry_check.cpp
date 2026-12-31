// SPDX-FileCopyrightText: Copyright 2026 MacGlantine Project
// SPDX-License-Identifier: GPL-3.0-or-later

// Diagnosis form only (nx2_entry_check.h).
#ifdef NX2_COH_DIAG
#include <algorithm>
#include <array>
#include <atomic>
#include <cstdlib>
#include <mutex>
#include <numeric>
#include <string>
#include <string_view>
#include <unordered_map>

#include <fmt/format.h>

#include "common/logging.h"
#include "common/scope_exit.h"
#include "video_core/nx2_coh.h"
#include "video_core/nx2_entry_check.h"

namespace VideoCommon::EntryCheck {
namespace {
constexpr size_t Holders = 6, Plants = static_cast<size_t>(Plant::Count), Whys = static_cast<size_t>(Why::Count);
const bool active = [] {
    const char* const value = std::getenv("EDEN_NX2_COH_ENTRY");
    return !value || value[0] != '0';
}();
std::atomic<bool> running{active};

// A command's place in the order of recording, from 2. The chip's side is looked at when the worker carries the command
// out, long after the recording thread went on: what entered by then is no answer, only what had entered at that place.
std::atomic<u64> recorded{1};
u64 executed{1};         // the worker's
// A place has the command's number in its upper bits. What happens after command n was recorded and before the next one lies
// between the two, in its own order.
constexpr u64 Step = u64{1} << 16;
std::atomic<u64> between{};
u64 Now() {
    return recorded.load(std::memory_order_relaxed) * Step + (std::min)(between.fetch_add(1, std::memory_order_relaxed) + 1, Step - 1);
}
thread_local u64 t_at{}; // 0: not in a command of the scheduler (the presentation has its own command buffers)

/// Device addresses (a window: the host's), or an image's list
struct Memory {
    u64 begin{}, end{};
    std::shared_ptr<const void> list;
    void (*each)(const void*, const EachRange&){};
    void Each(const EachRange& fn) const {
        list ? each(list.get(), fn) : fn(begin, end);
    }
};
/// A live host image or buffer
struct Resource {
    bool image{}, download{}, left{}, used{}, told{}, left_out{}; ///< `told`: its fault has a line
    Why why{};
    Holder kind{};
    u64 bytes{};
    u64 made{};
    u64 owner{};  ///< It is the second host image of this one
    u64 number{}; ///< It entered with it, after the command `entered`
    u64 entered{}, gone{};
    Memory memory;
    u64 listed{};                    ///< When it got its list
    u64 before_entered{}, before_gone{}; ///< Its life before this one: the worker can be behind (a parked image)
    u64 other{}; ///< The image's other handle
    const char* how = "";
    u64 early{}, early_frame{}; ///< The first command that touched it although it had not entered
};
/// A download on its way, by its ticket
struct Save {
    u64 number{}, image{}, begin{}, end{}, at{}, used{};
    u64 birth{}; ///< The number of `image`: its handle can be another one's later
    Memory memory; ///< ... and what it had when the save was taken
};
enum class Fault : u8 { Late, Missing, Kept, Twice, Both, Unsaved, After, Place, Count };
constexpr std::array fault_names{"late", "missing", "kept", "twice", "both", "unsaved", "after", "place"};
static_assert(fault_names.size() == static_cast<size_t>(Fault::Count));

std::mutex mutex; // Leaf lock.
std::unordered_map<u64, Resource> resources; // no more than there are live ones
std::array<Save, 4096> saves{};
u64 next_save{};
std::array<u64, 65536> numbers{}; // the last ones, by their low bits
struct Stretch {
    u64 first{}, last{};
    Reader reader{};
};
std::array<Stretch, 4096> no_saves{}; // places, in order: several for a draw, and the worker is behind
u64 next_no_save{};
u32 no_save_depth{}; // (one inside another is a stretch of its own reader)
std::array<std::array<u64, Holders>, static_cast<size_t>(Fault::Count)> faults{};
std::array<u64, Holders> entered{}, used{};
std::array<u64, Whys> excluded{}, excluded_bytes{};
std::array<u64, static_cast<size_t>(Reader::Count)> excused{};
std::unordered_map<const void*, Holder> lives; // saves and queues
u64 frames{}, unknown{}, idle{}, placed{}, moved{}, clipped{};
bool testing{}; // the self-test's faults have no lines

constexpr std::array holder_names{"image", "buffer", "window", "save", "inline", "queue"};

/// Resources whose uses are in order, per side (0 the recording thread, 1 the worker): no second look until something changes.
std::array<std::array<std::atomic<u64>, 1024>, 2> known{};
std::atomic<u64>& Cell(size_t side, u64 handle) {
    return known[side][(handle * 0x9e3779b97f4a7c15ULL) >> 54];
}
void Forget(u64 handle) {
    for (size_t side = 0; side < 2; ++side) {
        u64 old = handle;
        Cell(side, handle).compare_exchange_strong(old, 0);
    }
}

struct Plan {
    std::array<u32, Plants> every{};
    std::array<std::atomic<u32>, Plants> count{};
    std::array<std::atomic<u32>, Plants> done{};
    Plan() {
        const char* const value = std::getenv("EDEN_NX2_PLANT_ENTRY");
        if (!value) return;
        std::string_view text{value};
        u32 n = 64;
        if (const auto colon = text.find(':'); colon != text.npos) {
            n = (std::max)(1U, static_cast<u32>(std::strtoul(text.data() + colon + 1, nullptr, 10)));
            text = text.substr(0, colon);
        }
        constexpr std::array<std::string_view, Plants> names{"image", "buffer", "window", "save", "leave", "move", "late"};
        for (size_t i = 0; i < Plants; ++i) {
            if (text.find(names[i]) != text.npos) every[i] = n;
        }
    }
} plan;

Holder KindOf(const Resource& resource) {
    return resource.number ? resource.kind : resource.image ? Holder::Image : Holder::Buffer;
}
void Report(Fault fault, Holder kind, const std::string& text) {
    static std::array<u32, static_cast<size_t>(Fault::Count)> lines{};
    ++faults[static_cast<size_t>(fault)][static_cast<size_t>(kind)];
    if (!testing && lines[static_cast<size_t>(fault)]++ < 12) {
        LOG_WARNING(HW_GPU, "coh_entry fault={} kind={} picture={} {}", fault_names[static_cast<size_t>(fault)],
                    holder_names[static_cast<size_t>(kind)], frames, text);
    }
}
std::string Describe(u64 handle, const Resource& r) {
    return fmt::format("handle={:#x} bytes={} number={} commands: made={} entered={} left={} touched={} by={} now={}", handle, r.bytes,
                       r.number, r.made / Step, r.entered / Step, r.gone / Step, r.early / Step, r.how, recorded.load());
}
/// Under the mutex: the one that entered for this one, or itself.
Resource* Owner(Resource& resource) {
    if (!resource.owner) return &resource;
    const auto it = resources.find(resource.owner);
    return it == resources.end() ? &resource : &it->second;
}
/// ... the handle it entered by.
u64 EnteredBy(u64 handle) {
    const auto it = resources.find(handle);
    return it != resources.end() && it->second.owner ? it->second.owner : handle;
}
/// Under the mutex: the stretch without saves that `at` lies in.
const Stretch* Within(u64 at) {
    for (u64 i = 0; i < no_saves.size() && i <= next_no_save; ++i) {
        const Stretch& stretch = no_saves[(next_no_save - i) % no_saves.size()];
        if (stretch.first && stretch.first <= at) return at <= stretch.last ? &stretch : nullptr;
    }
    return nullptr;
}
/// Under the mutex: the command `at` touches it. Whether that is in order.
bool Look(u64 handle, u64 at, const char* how) {
    const auto it = resources.find(handle);
    if (it == resources.end()) {
        ++unknown;
        return false;
    }
    Resource& self = it->second;
    if (self.why != Why::Entered) return true;
    Resource& r = *Owner(self);
    if (r.number && at > r.entered) {
        if (!std::exchange(r.used, true)) ++used[static_cast<size_t>(r.kind)];
        if (r.left && at > r.gone && !r.told) {
            const Stretch* const stretch = Within(at);
            if (stretch && stretch->reader == Reader::Diagnosis) return false; // (it reads what the image takes with it)
            r.told = true;
            r.how = how;
            Report(Fault::After, r.kind, Describe(handle, r));
        }
        return !r.left;
    }
    if (r.before_entered < at && at <= r.before_gone) return false; // (in order, in the life before)
    if (!r.early) {
        r.early = at;
        r.how = how;
        r.early_frame = frames;
        if (r.number) Report(Fault::Late, r.kind, Describe(handle, r));
    }
    return false;
}
void Use(size_t side, u64 handle, u64 at, const char* how) {
    if (!running.load(std::memory_order_relaxed) || !handle || !at) return;
    auto& cell = Cell(side, handle);
    if (cell.load(std::memory_order_relaxed) == handle) return;
    std::scoped_lock lock{mutex};
    if (Look(handle, at, how)) cell.store(handle, std::memory_order_relaxed);
}
/// No memory was left to look: the check saw less than it says.
void NoteClipped() {
    std::scoped_lock lock{mutex};
    ++clipped;
}
/// Under the mutex: touched, and never entered.
void Missing(u64 handle, Resource& resource) {
    if (resource.early && !resource.number && !resource.owner && resource.why == Why::Entered && !std::exchange(resource.told, true)) {
        Report(Fault::Missing, KindOf(resource), Describe(handle, resource));
    }
}
bool Excused(u64 at) {
    const Stretch* const stretch = Within(at);
    if (stretch) ++excused[static_cast<size_t>(stretch->reader)];
    return stretch != nullptr;
}
} // Anonymous namespace

bool Planted(Plant plant) noexcept {
    const auto i = static_cast<size_t>(plant);
    if (!plan.every[i] || testing || ++plan.count[i] % plan.every[i] != 0) return false;
    ++plan.done[i];
    return true;
}

bool LeavesOut(Holder kind, u64 handle) noexcept {
    const Plant plant = kind == Holder::Image ? Plant::Image : Plant::Buffer;
    if (!plan.every[static_cast<size_t>(plant)]) return false;
    std::scoped_lock lock{mutex};
    const auto it = resources.find(handle);
    if (it == resources.end()) return false; // (a self-test's)
    return it->second.left_out = it->second.left_out || Planted(plant);
}
bool Stays(u64 handle) noexcept {
    if (!plan.every[static_cast<size_t>(Plant::Leave)]) return false;
    std::scoped_lock lock{mutex};
    const auto it = resources.find(handle);
    return it != resources.end() && it->second.number && Planted(Plant::Leave);
}
u64 NewNumber() noexcept {
    static std::atomic<u64> last{};
    return ++last;
}

void Entered(Holder kind, u64 handle, u64 number, u64 begin, u64 end) noexcept {
    if (!running.load(std::memory_order_relaxed)) return;
    const u64 at = Now();
    std::scoped_lock lock{mutex};
    if (kind == Holder::Save) {
        ++entered[static_cast<size_t>(kind)];
        const auto image = resources.find(EnteredBy(handle));
        const bool known = image != resources.end();
        saves[next_save++ % saves.size()] = {number, handle, begin, end, at, 0, known ? image->second.number : 0, known ? image->second.memory : Memory{}};
        return;
    }
    if (kind == Holder::Inline || kind == Holder::Queue || (kind == Holder::Window && Planted(Plant::Window))) return;
    const auto it = resources.find(handle);
    if (it == resources.end()) {
        ++unknown;
        return;
    }
    ++entered[static_cast<size_t>(kind)];
    if (std::exchange(numbers[number % numbers.size()], number) == number) {
        Report(Fault::Twice, kind, fmt::format("handle={:#x} number={}", handle, number));
    }
    Resource& r = it->second;
    if (r.why != Why::Entered) Report(Fault::Both, kind, Describe(handle, r));
    if (r.number && !r.left) Report(Fault::Kept, kind, Describe(handle, r));
    if (Resource& first = *Owner(r); &first != &r) { // (it was scaled before it entered: by this handle now)
        r.early = r.early ? r.early : first.early;
        r.other = r.owner;
        r.owner = 0;
        first.owner = handle;
    }
    const bool again = r.number != 0; // (a parked image: what touched it before belongs to what it was)
    r.before_entered = again ? r.entered : 0;
    r.before_gone = again ? r.gone : 0;
    r.kind = kind;
    r.number = number;
    r.entered = at;
    r.memory = {begin, end};
    r.listed = 0;
    r.left = r.used = r.told = false;
    if (again) r.early = 0;
    if (r.early) Report(Fault::Late, kind, Describe(handle, r));
    Forget(handle);
}

void AddedHandle(u64 handle, u64 other) noexcept {
    if (!running.load(std::memory_order_relaxed) || handle == other) return;
    std::scoped_lock lock{mutex};
    if (const auto it = resources.find(other); it != resources.end() && !it->second.number) {
        it->second.owner = handle;
        if (const auto first = resources.find(handle); first != resources.end()) first->second.other = other;
    } else if (const auto self = resources.find(handle); self != resources.end() && !self->second.number) {
        self->second.owner = other; // (it entered by the handle of its scaled image)
        if (const auto first = resources.find(other); first != resources.end()) first->second.other = handle;
    }
    Forget(handle);
    Forget(other);
}

void Left(u64 handle) noexcept {
    if (!running.load(std::memory_order_relaxed)) return;
    std::scoped_lock lock{mutex};
    const auto it = resources.find(handle);
    if (it == resources.end()) return;
    Resource& r = *Owner(it->second);
    r.left = true;
    r.gone = Now();
    Forget(EnteredBy(handle)); // (its short cuts, by both handles)
    Forget(r.other);
}

void Listed(u64 handle, std::shared_ptr<const void> pages, void (*each)(const void*, const EachRange&)) noexcept {
    if (!running.load(std::memory_order_relaxed)) return;
    std::scoped_lock lock{mutex};
    if (const auto it = resources.find(EnteredBy(handle)); it != resources.end()) {
        if (it->second.memory.list) { // (not its first one)
            if (Planted(Plant::Move)) return;
            ++moved;
        }
        it->second.memory.list = std::move(pages);
        it->second.memory.each = each;
        it->second.listed = Now();
    }
}
void Begins(Holder kind, const void* life) noexcept {
    if (!running.load(std::memory_order_relaxed)) return;
    std::scoped_lock lock{mutex};
    if (!lives.emplace(life, kind).second) Report(Fault::Kept, kind, fmt::format("life={}", life));
}
void Ends(Holder kind, const void* life) noexcept {
    if (!running.load(std::memory_order_relaxed)) return;
    std::scoped_lock lock{mutex};
    if (lives.erase(life) == 0) return Report(Fault::Missing, kind, fmt::format("life={}", life));
    if (kind != Holder::Save) ++used[static_cast<size_t>(kind)]; // (a save's: a copy that belongs to it, CopiedOut)
}

void Excluded(u64 handle, Why why, bool download) noexcept {
    if (!running.load(std::memory_order_relaxed) || !handle) return;
    std::scoped_lock lock{mutex};
    const auto it = resources.find(handle);
    if (it == resources.end()) {
        ++unknown;
        return;
    }
    it->second.why = why;
    it->second.download = download;
    ++excluded[static_cast<size_t>(why)];
    excluded_bytes[static_cast<size_t>(why)] += it->second.bytes;
}

void Made(u64 handle, bool image, u64 bytes) noexcept {
    if (!running.load(std::memory_order_relaxed) || !handle) return;
    std::scoped_lock lock{mutex};
    Resource& r = resources[handle];
    r = {};
    r.image = image;
    r.bytes = bytes;
    r.made = Now();
}

void Freed(u64 handle) noexcept {
    if (!running.load(std::memory_order_relaxed) || !handle) return;
    std::scoped_lock lock{mutex};
    const auto it = resources.find(handle);
    if (it == resources.end()) return;
    Resource& r = it->second;
    if (r.why == Why::Entered) {
        Missing(handle, r);
        if (r.number && !r.left) Report(Fault::Kept, r.kind, Describe(handle, r));
        if (!r.number && !r.early && !r.owner) ++idle;
    }
    resources.erase(it);
    Forget(handle);
}

void Recorded() noexcept {
    recorded.fetch_add(1, std::memory_order_relaxed);
    between.store(0, std::memory_order_relaxed);
}
void Executes(u64 count) noexcept {
    executed += count;
    t_at = executed * Step;
}
void Touched(u64 handle, const char* how) noexcept {
    Use(1, handle, t_at, how);
}
void Bound(u64 buffer) noexcept {
    Use(0, buffer, (recorded.load(std::memory_order_relaxed) + 1) * Step, "descriptor");
}

void CopiedOut(u64 source, u64 target, u64 offset, u64 size) noexcept {
    const u64 at = t_at;
    if (!running.load(std::memory_order_relaxed) || !at) return;
    std::scoped_lock lock{mutex};
    const auto from = resources.find(source), to = resources.find(target);
    if (from == resources.end() || to == resources.end() || !to->second.download || from->second.why != Why::Entered) return;
    const Resource& r = *Owner(from->second);
    if (!r.number || KindOf(r) == Holder::Window) return; // (a fault of its own; guest memory itself)
    if (Excused(at)) return;
    // One for each copy; an image's can be several commands.
    const auto over = [&](const Save& save) { return save.used && (at < save.used || at - save.used > 4 * Step); };
    const auto use = [&](Save& save) {
        if (!std::exchange(save.used, at)) ++used[static_cast<size_t>(Holder::Save)];
    };
    // An image is copied out as a whole. Its saves are taken together, one for each range of its memory: the last ones before
    // the copy have to cover all of it.
    std::vector<Save*> own;
    for (u64 i = 0; r.image && i < saves.size() && i < next_save; ++i) {
        Save& save = saves[(next_save - 1 - i) % saves.size()];
        if (save.birth != r.number || save.at >= at) continue;
        if (!own.empty() && save.at / Step != own.front()->at / Step) break;
        own.push_back(&save);
    }
    u64 bare = 0;
    const bool moved_since = !own.empty() && own.front()->at < r.listed && r.listed < at; // (they were taken for other memory)
    if (!own.empty() && !over(*own.front()) && !moved_since) {
        const Memory memory = own.front()->memory;
        std::ranges::sort(own, {}, &Save::begin);
        memory.Each([&](u64 begin, u64 end) {
            for (auto it = std::ranges::partition_point(own, [&](const Save* save) { return save->end <= begin; }); it != own.end() && (*it)->begin < end; ++it) {
                bare += (*it)->begin > begin ? (*it)->begin - begin : 0;
                begin = (std::max)(begin, (*it)->end);
            }
            bare += begin < end ? end - begin : 0;
        });
        if (bare == 0) {
            for (Save* const save : own) use(*save);
            return;
        }
    }
    for (u64 i = 0; bare == 0 && i < saves.size() && i < next_save; ++i) {
        Save& save = saves[(next_save - 1 - i) % saves.size()];
        if (save.at >= at || over(save) || (save.image && (r.image || save.image != OfBuffer))) continue;
        bool fits = !r.image && save.begin < r.memory.begin + offset + size && r.memory.begin + offset < save.end;
        // (a DMA copy out of an image names no image; a save of this kind that nobody used cannot be told from it)
        if (r.image && at - save.at <= 16 * Step) r.memory.Each([&](u64 begin, u64 end) { fits |= save.begin < end && begin < save.end; });
        if (fits) return use(save);
    }
    Report(Fault::Unsaved, Holder::Save, Describe(source, r) + fmt::format(" offset={:#x} size={:#x} command={} memory_without_save={:#x}", offset, size, at / Step, bare));
}

void Placed(u64 handle, std::span<const std::pair<u64, u64>> ranges) noexcept try {
    if (!running.load(std::memory_order_relaxed)) return;
    std::scoped_lock lock{mutex};
    ++placed;
    const auto it = resources.find(EnteredBy(handle));
    if (it == resources.end() || !it->second.number) return; // (a fault of its own)
    std::vector<std::pair<u64, u64>> told;
    it->second.memory.Each([&](u64 begin, u64 end) { told.emplace_back(begin, end); });
    if (told.empty() || std::ranges::equal(told, ranges)) return; // (none: nobody can name its memory)
    Report(Fault::Place, Holder::Image, fmt::format("handle={:#x} ranges={} first={:#x}, told ranges={} first={:#x}", handle, ranges.size(), ranges.empty() ? 0 : ranges.front().first,
                                                    told.size(), told.front().first));
} catch (...) {
    NoteClipped();
}

Asked::Asked() noexcept : at{Now()} {}
void CarriesOut(u64 source, u64 target, u64 offset, u64 size, Asked asked) noexcept {
    if (!running.load(std::memory_order_relaxed)) return;
    {
        std::scoped_lock lock{mutex}; // (no short cut by `known`: this place is an earlier one)
        Look(source, asked.at, "batched copy");
        Look(target, asked.at, "batched copy");
    }
    t_at = asked.at;
    CopiedOut(source, target, offset, size);
    t_at = 0; // (the command that carries them out names them once more)
}

NoSave::NoSave(Reader reader) noexcept {
    std::scoped_lock lock{mutex};
    if (no_save_depth++ != 0) {
        Stretch& around = no_saves[next_no_save++ % no_saves.size()];
        around.last = Now();
        outer = around.reader;
    }
    no_saves[next_no_save % no_saves.size()] = {Now(), ~u64{0}, reader};
}
NoSave::~NoSave() {
    std::scoped_lock lock{mutex};
    no_saves[next_no_save++ % no_saves.size()].last = Now();
    no_saves[next_no_save % no_saves.size()] = --no_save_depth != 0 ? Stretch{Now(), ~u64{0}, outer} : Stretch{};
}

/// Under no lock: the counts.
static void Line() {
    std::scoped_lock lock{mutex};
    const auto word = [](u64 n) { return n ? "EXERCISED" : "NOT_EXERCISED"; };
    for (size_t kind = 0; kind < Holders; ++kind) {
        std::string text;
        for (size_t fault = 0; fault < faults.size(); ++fault) { // ("-": none seen, but nothing was used either)
            const u64 n = faults[fault][kind];
            text += n || used[kind] ? fmt::format(" {}={}", fault_names[fault], n) : fmt::format(" {}=-", fault_names[fault]);
        }
        LOG_INFO(HW_GPU, "coh_entry {} entered={} used={}{} {}", holder_names[kind], entered[kind], used[kind], text, word(used[kind]));
    }
    constexpr std::array why_names{"", "staging", "derived", "scratch", "tables", "query", "present", "test"};
    std::string out;
    for (size_t why = 1; why < Whys; ++why) out += fmt::format(" {}={}/{}KiB", why_names[why], excluded[why], excluded_bytes[why] >> 10);
    u32 planted = 0;
    for (const auto& n : plan.done) planted += n.load();
    LOG_INFO(HW_GPU, "coh_entry pictures={} excluded{} | live={} idle={} unknown={} | copies that are no saves: draw_parameters={} diagnosis={} | images_placed={} moved={} {} | not_looked_at={} | lives={} | planted={}",
             frames, out, resources.size(), idle, unknown, excused[0], excused[1], placed, moved, word(moved), clipped, lives.size(), planted);
}

void Frame() noexcept try {
    if (!running.load(std::memory_order_relaxed)) return;
    {
        std::scoped_lock lock{mutex};
        ++frames;
        if (frames % 64 == 0) {
            for (auto& [handle, resource] : resources) {
                if (resource.early && frames - resource.early_frame > 120) Missing(handle, resource);
            }
        }
    }
    if (frames % 1800 == 0) Line();
} catch (...) {
}

void End() noexcept {
    if (!running.exchange(false)) return;
    {
        std::scoped_lock lock{mutex};
        for (auto& [handle, resource] : resources) Missing(handle, resource);
    }
    Line();
}

/// Every fault once, and the same steps in order without one. Afterwards nothing is left of it.
void SelfTest() noexcept try {
    if (!running.load()) return;
    const auto counts = [] {
        std::scoped_lock lock{mutex};
        std::array<u64, static_cast<size_t>(Fault::Count)> sums{};
        for (size_t i = 0; i < sums.size(); ++i) sums[i] = std::accumulate(faults[i].begin(), faults[i].end(), u64{0});
        return sums;
    };
    testing = true;
    SCOPE_EXIT { testing = false; };
    std::string wrong;
    const auto expect = [&](const char* name, int fault, auto&& steps) { // -1: none
        const auto before = counts();
        saves = {};
        steps();
        const auto after = counts();
        for (int i = 0; i < static_cast<int>(before.size()); ++i) {
            if (after[i] - before[i] != (i == fault ? 1U : 0U)) wrong += fmt::format(" {}({}={})", name, fault_names[i], after[i] - before[i]);
        }
    };
    constexpr u64 A = 0xE0000010, B = 0xE0000020, Down = 0xE0000030, Page = 0xF0000;
    const u64 now = recorded.load();
    u64 number = ~u64{0} >> 1; // (none that is ever given out)
    const auto touch = [](u64 handle, u64 at) {
        t_at = at * Step;
        Touched(handle, "self-test");
        t_at = 0;
    };
    const auto of = [](Fault fault) { return static_cast<int>(fault); };
    const auto gone = [](u64 handle) {
        Left(handle);
        Freed(handle);
    };
    expect("in order", -1, [&] {
        Made(A, true, 4096);
        Entered(Holder::Image, A, ++number, 0, 4096);
        touch(A, now + 1);
        gone(A);
    });
    expect("touched, then entered", of(Fault::Late), [&] {
        Made(A, true, 4096);
        touch(A, now);
        Entered(Holder::Image, A, ++number, 0, 4096);
        gone(A);
    });
    expect("entered, the worker behind", of(Fault::Late), [&] {
        Made(A, true, 4096);
        Entered(Holder::Image, A, ++number, 0, 4096);
        touch(A, now);
        gone(A);
    });
    expect("the scaled image", -1, [&] {
        Made(A, true, 4096);
        Made(B, true, 4096);
        Entered(Holder::Image, A, ++number, 0, 4096);
        AddedHandle(A, B);
        touch(B, now + 1);
        Left(A);
        Freed(B);
        Freed(A);
    });
    expect("scaled, then entered by that handle", of(Fault::Late), [&] {
        Made(A, true, 4096);
        Made(B, true, 4096);
        AddedHandle(A, B);
        touch(B, now);
        Entered(Holder::Image, B, ++number, 0, 4096);
        AddedHandle(A, B);
        touch(A, now + 1);
        Left(A);
        Freed(B);
        Freed(A);
    });
    expect("never entered", of(Fault::Missing), [&] {
        Made(A, false, 4096);
        touch(A, now);
        Freed(A);
    });
    expect("a handle used again, the first still there", of(Fault::Kept), [&] {
        Made(A, false, 4096);
        Entered(Holder::Window, A, ++number, 0, 4096);
        Freed(A);
    });
    expect("a number used again", of(Fault::Twice), [&] {
        Made(A, false, 4096);
        Entered(Holder::Buffer, A, number, 0, 4096);
        gone(A);
    });
    expect("excluded and entered", of(Fault::Both), [&] {
        Made(A, false, 4096);
        Excluded(A, Why::Test, false);
        Entered(Holder::Buffer, A, ++number, 0, 4096);
        gone(A);
    });
    expect("touched after it left", of(Fault::After), [&] {
        Made(A, false, 4096);
        Entered(Holder::Buffer, A, ++number, 0, 4096);
        Left(A);
        touch(A, now + 1);
        Freed(A);
    });
    const auto batched = [&](bool first) {
        Made(A, false, 4096);
        Made(B, false, 4096);
        Entered(Holder::Buffer, A, ++number, 0x5000, 0x6000);
        Entered(Holder::Buffer, B, ++number, 0x5000, 0x6000);
        std::optional<Asked> asked;
        if (first) asked.emplace();
        Left(A);
        if (!first) asked.emplace();
        CarriesOut(A, B, 0, 4096, *asked);
        gone(B);
        Freed(A);
    };
    expect("a copy asked for, then its source leaves", -1, [&] { batched(true); });
    const auto witness = [&](Reader reader) {
        Made(A, true, 4096);
        Entered(Holder::Image, A, ++number, 0, 4096);
        Left(A);
        std::optional<NoSave> reads{std::in_place, reader};
        const Asked asked;
        reads.reset();
        t_at = asked.at;
        Touched(A, "barrier");
        t_at = 0;
        Freed(A);
    };
    expect("a diagnosis reads what has left", -1, [&] { witness(Reader::Diagnosis); });
    expect("a draw's parameters out of what has left", of(Fault::After), [&] { witness(Reader::DrawParameters); });
    expect("a save comes and goes", -1, [&] {
        Begins(Holder::Save, &number);
        Ends(Holder::Save, &number);
    });
    expect("a queue comes twice", of(Fault::Kept), [&] {
        Begins(Holder::Queue, &number);
        Begins(Holder::Queue, &number);
        Ends(Holder::Queue, &number);
    });
    expect("a save goes that never came", of(Fault::Missing), [&] { Ends(Holder::Inline, &number); });
    expect("its source left, then the copy is asked for", of(Fault::After), [&] { batched(false); });
    const auto second = [&](bool scaled_last, bool leaves_by_scaled) { // used by one handle, left by either, used by the same again
        Made(A, true, 4096);
        Made(B, true, 4096);
        Entered(Holder::Image, A, ++number, 0, 4096);
        AddedHandle(A, B);
        const u64 used_by = scaled_last ? B : A;
        touch(used_by, now + 1);
        Left(leaves_by_scaled ? B : A);
        touch(used_by, now + 2);
        Freed(B);
        Freed(A);
    };
    expect("scaled: used by A, left by B, used by A", of(Fault::After), [&] { second(false, true); });
    expect("scaled: used by B, left by A, used by B", of(Fault::After), [&] { second(true, false); });
    using Ranges = std::initializer_list<std::pair<u64, u64>>;
    const auto readback = [&](u64 image, bool listed, Ranges ranges) { // an image's copy, and the only saves there are
        Made(A, true, 4096);
        Made(Down, false, 8192);
        Excluded(Down, Why::Test, true);
        Entered(Holder::Image, A, ++number, 0x5000, 0x7000);
        if (listed) Listed(A, std::make_shared<int>(), [](const void*, const EachRange& fn) {
            fn(0x20000, 0x21000);
            fn(0x40000, 0x41000);
        });
        for (const auto& [lo, hi] : ranges) Entered(Holder::Save, image, ++number, lo, hi);
        t_at = (now + 1) * Step;
        CopiedOut(A, Down, 0, 0);
        t_at = 0;
        gone(A);
        Freed(Down);
    };
    expect("an image's own save", -1, [&] { readback(A, false, {{0x5000, 0x7000}}); });
    expect("... of a part only", of(Fault::Unsaved), [&] { readback(A, false, {{0x5000, 0x6000}}); });
    expect("a DMA copy's save on its memory", -1, [&] { readback(0, false, {{0x6000, 0x7000}}); });
    expect("a DMA copy's save elsewhere", of(Fault::Unsaved), [&] { readback(0, false, {{0x9000, 0xa000}}); });
    expect("a buffer's save on its memory", of(Fault::Unsaved), [&] { readback(OfBuffer, false, {{0x5000, 0x7000}}); });
    expect("a list's two saves", -1, [&] { readback(A, true, {{0x20000, 0x21000}, {0x40000, 0x41000}}); });
    expect("one of a list's two saves", of(Fault::Unsaved), [&] { readback(A, true, {{0x20000, 0x21000}}); });
    expect("a list: its first address and size", of(Fault::Unsaved), [&] { readback(A, true, {{0x5000, 0x7000}}); });
    expect("a parked image comes again, the worker is behind", -1, [&] {
        Made(A, true, 4096);
        Entered(Holder::Image, A, ++number, 0, 4096);
        const Asked asked;
        Left(A);
        Entered(Holder::Image, A, ++number, 0, 4096);
        t_at = asked.at;
        Touched(A, "self-test");
        t_at = 0;
        gone(A);
    });
    expect("a parked image, touched between its two lives", of(Fault::Late), [&] {
        Made(A, true, 4096);
        Entered(Holder::Image, A, ++number, 0, 4096);
        Left(A);
        const Asked asked;
        Entered(Holder::Image, A, ++number, 0, 4096);
        t_at = asked.at;
        Touched(A, "self-test");
        t_at = 0;
        gone(A);
    });
    const auto move = [&](bool copied_before) { // its list changes between the save and the copy, or while the worker is behind
        static constexpr auto Each = [](const void* list, const EachRange& fn) { fn(*static_cast<const u64*>(list), *static_cast<const u64*>(list) + 0x1000); };
        Made(A, true, 4096);
        Made(Down, false, 8192);
        Excluded(Down, Why::Test, true);
        Entered(Holder::Image, A, ++number, 0x5000, 0x7000);
        Listed(A, std::make_shared<u64>(0x20000), Each);
        Entered(Holder::Save, A, ++number, 0x20000, 0x21000);
        std::optional<Asked> asked{std::in_place};
        Listed(A, std::make_shared<u64>(0x60000), Each);
        if (!copied_before) asked.emplace();
        t_at = asked->at;
        CopiedOut(A, Down, 0, 0);
        t_at = 0;
        gone(A);
        Freed(Down);
    };
    expect("copied, then other memory, the worker is behind", -1, [&] { move(true); });
    expect("a save of the memory before", of(Fault::Unsaved), [&] { move(false); });
    expect("a save of the handle's image before", of(Fault::Unsaved), [&] {
        Made(A, true, 4096);
        Entered(Holder::Image, A, ++number, 0x5000, 0x7000);
        Entered(Holder::Save, A, ++number, 0x5000, 0x7000);
        gone(A);
        readback(A, false, {});
    });
    const auto copy = [&](bool save, u64 at) {
        Made(A, false, 8192);
        Made(Down, false, 8192);
        Excluded(Down, Why::Test, true);
        Entered(Holder::Buffer, A, ++number, 0x5000, 0x7000);
        if (save) Entered(Holder::Save, 0, ++number, 0x6000, 0x7000);
        t_at = at * Step;
        CopiedOut(A, Down, 0x1000, 0x1000);
        t_at = 0;
        gone(A);
        Freed(Down);
    };
    expect("a copy with its save", -1, [&] { copy(true, now + 1); });
    expect("a copy, the save is another's", of(Fault::Unsaved), [&] { copy(false, now + 9); });
    expect("a draw's parameters, no save", -1, [&] {
        std::optional<NoSave> parameters{std::in_place, Reader::DrawParameters};
        std::optional<Asked> asked{std::in_place};
        parameters.reset();
        Made(A, false, 8192);
        Made(Down, false, 8192);
        Excluded(Down, Why::Test, true);
        Entered(Holder::Buffer, A, ++number, 0x5000, 0x7000);
        t_at = asked->at;
        CopiedOut(A, Down, 0, 4);
        t_at = 0;
        gone(A);
        Freed(Down);
    });
    const auto compared = [&](bool behind) { // a DMA copy's comparison reads its source / a copy out behind it, that nobody has a save for
        std::optional<NoSave> own{std::in_place, Reader::Diagnosis};
        std::optional<Asked> asked{std::in_place};
        own.reset();
        if (behind) asked.emplace();
        Made(A, false, 8192);
        Made(Down, false, 8192);
        Excluded(Down, Why::Test, true);
        Entered(Holder::Buffer, A, ++number, 0x5000, 0x7000);
        t_at = asked->at;
        CopiedOut(A, Down, 0x40, 0x130);
        t_at = 0;
        gone(A);
        Freed(Down);
    };
    expect("a comparison's readback", -1, [&] { compared(false); });
    expect("no save, right behind a comparison", of(Fault::Unsaved), [&] { compared(true); });
    const auto nested = [&](bool after) { // a draw's parameters, out of what has left: read inside a diagnosis' stretch / and the diagnosis goes on behind it
        Made(A, true, 4096);
        Entered(Holder::Image, A, ++number, 0, 4096);
        Left(A);
        std::optional<NoSave> diagnosis{std::in_place, Reader::Diagnosis};
        std::optional<NoSave> parameters{std::in_place, Reader::DrawParameters};
        std::optional<Asked> asked{std::in_place};
        parameters.reset();
        if (after) asked.emplace();
        diagnosis.reset();
        t_at = asked->at;
        Touched(A, "barrier");
        t_at = 0;
        Freed(A);
    };
    expect("a draw's parameters inside a diagnosis", of(Fault::After), [&] { nested(false); });
    expect("the diagnosis behind them", -1, [&] { nested(true); });
    {
        std::scoped_lock lock{mutex};
        faults = {};
        entered = used = {};
        excluded = excluded_bytes = {};
        saves = {};
        no_saves = {};
        excused = {};
        lives.clear();
        clipped = 0;
        next_save = next_no_save = 0;
    }
    if (wrong.empty()) LOG_INFO(HW_GPU, "coh_entry self-test: all cases as expected");
    else {
        Coh::SelftestFailed(1);
        LOG_CRITICAL(HW_GPU, "coh_entry self-test: FAILED:{}", wrong);
    }
} catch (...) {
    Coh::SelftestFailed(1);
    LOG_CRITICAL(HW_GPU, "coh_entry self-test: FAILED: exception");
}
} // namespace VideoCommon::EntryCheck
#endif
