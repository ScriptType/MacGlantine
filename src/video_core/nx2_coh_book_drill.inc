// SPDX-FileCopyrightText: Copyright 2026 MacGlantine Project
// SPDX-License-Identifier: GPL-3.0-or-later

// At every start, before the first event of the game: one small scene for each check, once as it is and once for each planted
// fault, through the feed's own functions, with memory and a book of its own. So a check that is blind shows in the binary that is
// used, also if the game never brings its case.

namespace {
struct DrillScene {
    static constexpr u64 Size = DrillPages * PageSize, Base = 0x40000000; ///< Device address of its first byte
    alignas(PageSize) std::array<u8, Size> memory{};
    std::array<std::vector<u8>, 3> bytes; ///< Of images 1 and 2 and the buffer copy: the bytes of all of memory's places
    u8 next = 1;
    /// Who has the newest bytes there.
    static std::vector<Name> Around(u64 place) {
        std::vector<Book::Piece> pieces;
        The().Look(place, place + 1, pieces, 1);
        std::vector<Name> out;
        if (!pieces.empty()) out.assign(pieces.front().what.hold.begin(), pieces.front().what.hold.end());
        return out;
    }
    static bool Has(u64 place, Name name) {
        const auto names = Around(place);
        return std::ranges::find(names, name) != names.end();
    }
    bool report_known = false, edges_known = false, busy_known = false, evidence_known = false;
    bool rest_stays = false, orphans_known = false, both_lost = false, given = false, handed = false;
    bool padding_known = false, reaches_known = false, shows_known = false;
    bool other_order = false; ///< The second image keeps the bytes of a GOB in the other order
    static inline bool swapped = false; ///< The first two device pages have each other's memory

    static constexpr u64 OpenPage = 15; ///< Never closed: a load of it holds nothing, a native store there comes unseen
    static constexpr u64 Image = 1, Other = 2, Buffer = 3, Program = 4;
    void Fill(std::span<u8> at) {
        for (u8& b : at) b = next;
        ++next;
    }
    void Store(u64 lo, u64 hi) {
        Fill(std::span{memory}.subspan(lo, hi - lo));
        Stored(Base + lo, Base + hi);
    }
    void Load(u64 image, u64 lo, u64 hi) {
        const std::pair range{lo, hi};
        ImageLoads(image, Base, {&range, 1});
        std::copy(memory.begin() + lo, memory.begin() + hi, bytes[image - 1].begin() + lo);
    }
    void Draw(u64 image, bool clear = false) {
        Fill(bytes[image - 1]);
        ImageWritten(image, true, clear);
    }
    void SaveAndLand(u64 image) {
        const int ticket = 0;
        SaveBegins(&ticket, image, Base, Base + Size);
        const std::vector<u8> taken = bytes[image - 1];
        for (u64 page = 0; page < Size; page += PageSize) {
            BeforeLanding((Base + page) / PageSize);
            std::copy_n(taken.begin() + page, PageSize, memory.begin() + page);
            Landed(&ticket, Base + page, Base + page + PageSize);
        }
        SaveEnds(&ticket);
    }
    void EndPicture() {
        for (const Look& look : WantLooks(4)) {
            std::vector<u8> before_(look.size);
            // (as the cache finds them: by device address)
            if (std::ranges::any_of(look.sides, [&](const Look::Side& s) { return s.handle && PlaceOf(s.device) != look.place; })) {
                RefusedLook(look, "gone");
                continue;
            }
            if (!BeginLook(look, before_)) continue;
            const auto side = [&](const Look::Side& s) { return std::span<const u8>{bytes[s.handle - 1]}.subspan(s.offset, look.size); };
            EndLook(look, side(look.sides[0]), look.sides[1].handle ? side(look.sides[1]) : std::span<const u8>{before_}, false,
                    other_order && look.sides[1].handle != 0, look.size);
        }
        if (const auto [at, size] = WantBuffer(); size != 0) CompareBuffer(at, std::span<const u8>{bytes[2]}.subspan(at - Base, size));
        Frame();
    }
    /// The game stores into the page that is never closed: nobody hears of it.
    void Unseen() {
        Fill(std::span{memory}.subspan(OpenPage * PageSize, 0x40));
    }
    /// A shader writes through the buffer copy that was bound, although a younger one lies over the same bytes; once, whatever the
    /// other write notifications arrive; and not behind the copy's end.
    void Reaching() {
        constexpr u64 Younger = Other + 92;
        constexpr u64 At = 0xc000, End = 0xd000;
        Stored(Base + At, Base + End);
        BufferLoads(Base + At, Base + End);
        Entered(What::Buffer, Younger, Base + At, Base + End);
        BufferLoads(Base + At, Base + End);
        const Name own = by_handle.at(Buffer).name, younger = by_handle.at(Younger).name;
        const u64 outputs = seen.outputs, twice_before = seen.both_guessed_bytes, past = seen.bound_past_bytes;
        const Bound bound{.buffer = Buffer, .program = 1, .why = WordUnknown, .stage = 5, .storage = true, .guessed = true};
        {
            const Resolves told{bound, false, Base + At, Base + Size + 0x100, true};
            Written(false, Base + At, Base + At + 0x10, true); // duplicate notification
        }
        { const Resolves dropped{bound, false, Base + At, Base + End, false}; }
        reaches_known = Has(At, own) && !Has(At, younger) && !Has(At, Memory) && seen.outputs == outputs + 1 && seen.bound_past_bytes == past + 0x100 && Now().buffer == 0;
        reaches_known &= seen.bindings == 1 && seen.bindings_guessed == 1 && binds.size() == 1 && binds.begin()->second.most == Size + 0x100 - At;
        // The same bytes through an image, in one operation: counted, and by whom.
        waiting.push_back({by_handle.at(Image).name, std::vector<Part>{{At, At + 0x800}}, false, false, false});
        waiting.push_back({own, std::vector<Part>{{At, End}}, false, false, true});
        OperationAccepted();
        reaches_known &= seen.both_guessed_bytes == twice_before + 0x800 && twice.size() != 0;
        Left(Younger);
    }
    /// Two slices of a volume, a GOB of each in turn; and an image of two levels with padding between them.
    void Showing() {
        constexpr u64 Slice = Other + 93, Levels = Other + 95, Gob = 0x200;
        Stored(Base + 0xc000, Base + 0xe000);
        for (const u64 i : {0, 1}) {
            Entered(What::Image, Slice + i, Base + 0xc000 + i * Gob, Base + 0xd000 + i * Gob);
            std::vector<Texels> gobs;
            for (u64 at = 0; at < 0x1000; at += 2 * Gob) gobs.push_back({.lo = at, .hi = at + Gob});
            ImageShows(Slice + i, gobs, true);
            const std::pair whole{u64{0}, u64{0x1000}};
            ImageLoads(Slice + i, Base + 0xc000 + i * Gob, {&whole, 1});
        }
        const Name one = by_handle.at(Slice).name, two = by_handle.at(Slice + 1).name;
        shows_known = by_handle.at(Slice).shows.size() == 4 && Has(0xc000, one) && !Has(0xc000, two) && Has(0xc200, two) && !Has(0xc200, one);
        ImageWritten(Slice, false, false); // drawn over: the other slice and memory between keep theirs
        shows_known &= Around(0xc000) == std::vector<Name>{one} && Has(0xc200, two) && Has(0xc200, Memory) && Has(0xc600, two);
        const int ticket = 0; // its save brings nothing into the gaps
        SaveBegins(&ticket, Slice, Base + 0xc000, Base + 0xd000);
        const u64 padding = seen.landed_padding_bytes;
        Landed(&ticket, Base + 0xc000, Base + 0xd000);
        SaveEnds(&ticket);
        shows_known &= Has(0xc000, Memory) && Has(0xc200, Memory) && Has(0xc200, two) && seen.landed_padding_bytes == padding + 0x800;
        Entered(What::Image, Levels, Base + 0xd000, Base + 0xe000);
        ImageShows(Levels, {{.lo = 0, .hi = 0x600, .level = 0}, {.lo = 0x600, .hi = 0x800, .level = 0, .rest = true}, {.lo = 0xa00, .hi = 0xc00, .level = 1}}, false);
        const std::pair whole{u64{0}, u64{0x1000}};
        ImageLoads(Levels, Base + 0xd000, {&whole, 1});
        const Name name = by_handle.at(Levels).name;
        ImageWritten(Levels, true, false, {.level = 1, .levels = 1, .layer = 0, .layers = 1});
        shows_known &= Has(0xd000, name) && Has(0xd000, Memory) && !Has(0xd800, name) && Around(0xda00) == std::vector<Name>{name} && !Has(0xdc00, name) && seen.writes_in_part == 1;
        shows_known &= OnRest(name, 0xd600, 0xd601) && !OnRest(name, 0xd5ff, 0xd600);
        ImageWritten(Levels, true, false); // (the reach was for one write)
        shows_known &= Around(0xd000) == std::vector<Name>{name};
        // Its memory goes and comes again: the same place, by its texels.
        Remapped(Base + 0xd000, PageSize, true);
        Remapped(Base + 0xd000, PageSize, false);
        shows_known &= by_handle.at(Levels).shows.size() == 2 && seen.images_shown == 3 && seen.slices == 2 && The().Sound();
        // A copy between images of unlike blocks: half of the texels keep their address, the others go elsewhere in the target.
        const std::pair stay{Base + 0xd000, Base + 0xd200}, go{Base + 0xd200, Base + 0xd400};
        Stored(Base + 0xd000, Base + 0xe000);
        const std::pair same{u64{0xd000}, u64{0xe000}};
        ImageLoads(Image, Base, {&same, 1});
        ImageLoads(Levels, Base + 0xd000, {&whole, 1});
        ImageCopied(Image, Levels, {&stay, 1}, {&go, 1});
        shows_known &= Has(0xd000, name) && !Has(0xd200, name) && Has(0xd200, Memory) && seen.copies_moved == 1 && seen.copy_moved_bytes == Gob;
        for (const u64 handle : {Slice, Slice + 1, Levels}) Left(handle);
    }
    void Play() {
        swapped = false;
        for (auto& b : bytes) b.assign(Size, 0);
        Fill(memory);
        for (const u64 image : {Image, Other}) {
            Entered(What::Image, image, Base, Base + Size);
            Load(image, 0, Size);
        }
        Entered(What::Buffer, Buffer, Base, Base + Size);
        BufferLoads(Base, Base + Size);
        bytes[2].assign(memory.begin(), memory.end());
        Entered(What::Shader, Program, Base + 0x3000, Base + 0x3100);
        ShaderUsed(Program);
        EndPicture();
        Unseen();
        Store(0x100, 0x200); // nobody has it now
        if (ImageUsed(Image, false)) ImageTexels(Image, {{0x200, Size, 1}, {0, 0x180, 0}}); // half of it is padding
        EndPicture();
        (void)ImageUsed(Image, false);
        EndPicture(); // (looks at what it was used with)
        padding_known = seen.old_level0_bytes == 0x80 && seen.old_no_texel_bytes == 0x80 && seen.old_mips_bytes == PageSize; // (the open page)
        { // a shader's write into the buffer copy, and memory read over it
            const Into into{{.buffer = Buffer}};
            Written(false, Base + 0x7000, Base + 0x7010, true);
        }
        BufferLoads(Base + 0x7000, Base + 0x7010);
        Load(Image, 0x100, 0x200);
        EndPicture();
        Fill(bytes[Image - 1]); // covered, saved and landed: image and memory have it, but on the open page only memory
        ImageWritten(Image, false, false);
        SaveAndLand(Image);
        Unseen();
        EndPicture();
        Store(OpenPage * PageSize, Size); // a write of the chip into memory and the buffer copy, as an inline upload does it
        std::copy(memory.begin() + OpenPage * PageSize, memory.end(), bytes[2].begin() + OpenPage * PageSize);
        Filled(Base + OpenPage * PageSize, Base + Size);
        Unseen();
        for (int i = 0; i < 2; ++i) EndPicture();
        const std::pair all{Base, Base + Size}; // the other image gets a copy, then the first is drawn: two views, then one
        Draw(Image);
        for (u64 i = 0; i < Size; ++i) bytes[Image - 1][i] = static_cast<u8>(i >> 4); // (one value everywhere has no order)
        ImageCopied(Image, Other, {&all, 1});
        for (u64 i = 0; i < Size; ++i) bytes[Other - 1][(i & ~u64{0x60}) | (i & 0x20) << 1 | (i & 0x40) >> 1] = bytes[Image - 1][i];
        other_order = true;
        EndPicture();
        other_order = false;
        Draw(Image);
        Draw(Other, true); // a clear that does not cover, over bytes it lacks
        Draw(Other);
        Store(0x3000, 0x3100); // over the program: the shader cache drops it
        Left(Program);
        auto& reports = ShelfOf(0x5000).reports; // (all of them lie on that page)
        {
            ReportBegins(Base + 0x5000, Base + 0x5004);
            const ReportTelling told{Base + 0x5000, 4};
            Stored(Base + 0x5000, Base + 0x5004); // (the emit itself: not a store)
            const u64 heard = The().Read().stores;
            Stored(Base + 0x5040, Base + 0x5044); // (another store told meanwhile is one)
            report_known = The().Read().stores == heard + 1 && !Has(0x5000, Memory);
            Written(true, Base + 0x5000, Base + 0x5004, false);
        }
        const u64 lies = ReportNamed(Base + 0x5000, 77).place;
        Store(0x5000, 0x5004); // over the report before its value comes: the query cache drops it
        ReportDropped(Base + 0x5000, 77, lies);
        // One of 16 bytes: a reader brings the first 8 early, its own operation all of it later. The other 8 stay awaited, and
        // who loaded in between is not struck by the same bytes again.
        ReportBegins(Base + 0x5010, Base + 0x5020);
        report_known &= lies == 0x5000 && ReportNamed(Base + 0x5010, 78).place == 0x5010;
        Store(0x5800, 0x5804); // another value of the game in its page: that store would wait
        {
            const ReportOf book{78};
            Fill(std::span{memory}.subspan(0x5010, 8));
            ReportWritten(Base + 0x5010, Base + 0x5018);
            report_known &= !reports.empty() && Around(0x5010) == std::vector<Name>{Memory, reports.begin()->second.back().report} && Around(0x5018).size() == 2 && !Has(0x5018, Memory);
            Load(Image, 0x5010, 0x5018);
            const Name image = by_handle.at(Image).name;
            report_known &= Has(0x5010, image);
            Fill(std::span{memory}.subspan(0x5018, 8));
            ReportWritten(Base + 0x5010, Base + 0x5020);
            report_known &= Has(0x5010, image) && Has(0x5010, Memory) && Has(0x5018, Memory);
        }
        ReportOver(Base + 0x5010, 78, 0x5010);
        report_known &= reports.empty() && report_on[5] == 0;
        // Two held releases into one word: the first one lands and is over while the second waits, which stays the newest.
        for (const u64 word : {1, 2}) {
            ReportBegins(Base + 0x5030, Base + 0x5034);
            ReportNamed(Base + 0x5030, HeldReport(word));
        }
        for (const u64 word : {1, 2}) {
            Fill(std::span{memory}.subspan(0x5030, 4));
            {
                const ReportOf book{HeldReport(word)};
                ReportWritten(Base + 0x5030, Base + 0x5034);
            }
            ReportOver(Base + 0x5030, HeldReport(word), 0x5030);
            report_known &= Has(0x5030, Memory) == (word == 2) && report_on[5] == 2 - word && reports.empty() == (word == 2);
        }
        for (u64 id = 1; id <= 65; ++id) {
            ReportBegins(Base + 0x5030, Base + 0x5034);
            ReportNamed(Base + 0x5030, HeldReport(id));
        }
        report_known &= reports.at(0x5030).size() == 65 && seen.reports_most == 65 && seen.reports_extra == 1 && !seen.reports_forgotten;
        for (u64 id = 1; id <= 65; ++id) ReportOver(Base + 0x5030, HeldReport(id), 0x5030);
        EndPicture();
        Fill(bytes[Other - 1]);
        ImageWritten(Other, false, false);
        Remapped(Base, 2 * PageSize, true); // the first two pages get each other's memory, and nobody gives the images a new list
        swapped = true;
        Remapped(Base, 2 * PageSize, false);
        orphans_known = The().Nobodys() == 2 * PageSize;
        rest_stays = std::ranges::any_of(Around(4 * PageSize), [](Name n) { return n != Memory; });
        (void)ImageUsed(Other, false);
        for (int i = 0; i < 2; ++i) EndPicture();
        Fill(bytes[Other - 1]); // the last holder goes away unsaved: memory has nothing newer, whatever the book must say now
        ImageWritten(Other, false, false);
        Left(Other);
        (void)ImageUsed(Image, false);
        Fill(bytes[Image - 1]); // what lands there is newer again
        ImageWritten(Image, false, false);
        SaveAndLand(Image);
        orphans_known &= The().Nobodys() == 0;
        // One operation with two targets over each other, the second not known to cover: both had the bytes, now nobody has.
        Entered(What::Image, Other, Base, Base + Size);
        const std::pair whole{Base, Base + Size};
        ImageWritten(Image, false, false);
        ImageCopied(Image, Other, {&whole, 1});
        waiting.push_back({by_handle.at(Image).name, Places(by_handle.at(Image).shows), false, false});
        waiting.push_back({by_handle.at(Other).name, Places(by_handle.at(Other).shows), false, false});
        OperationAccepted();
        both_lost = The().Nobodys() == Size && The().Read().unmerged_bytes == Size;
        // A drawing into bytes its view never had: nobody has them. Memory given back: memory's, and a save of before is dead.
        Store(0x6000, 0x7000);
        ImageWritten(Image, true, false);
        both_lost &= The().Nobodys() == Size;
        ImageWritten(Image, false, false);
        const int ticket = 0;
        SaveBegins(&ticket, Image, Base + 0x8000, Base + 0x9000);
        ReportBegins(Base + 0x8010, Base + 0x8014);
        ReportNamed(Base + 0x8010, HeldReport(1));
        GivenAway(0x8000, 0x1000);
        ReportOver(Base + 0x8010, HeldReport(1), 0x8010); // (ended with its page where the book decides, else here)
        std::vector<Book::Piece> pieces;
        The().Look(0x8000, 0x9000, pieces, 4);
        given = pieces.size() == 1 && pieces[0].what.hold.Has(Memory) && pieces[0].what.hold.count == 1 && pieces[0].what.due.size() == 0 && report_on[8] == 0;
        SaveEnds(&ticket);
        // A copy named beside memory with another byte is handed over: whoever is right, the book is wrong.
        Store(0xa000, 0xb000);
        BufferLoads(Base + 0xa000, Base + 0xb000);
        // 257 stretches: the difference is past the end of the first batch of 256.
        for (u64 i = 1; i < 256; i += 2) Store(0xa000 + i, 0xa001 + i);
        const u64 wrong = seen.wrong_handover, bytes_wrong = seen.wrong_handover_bytes;
        BeforeLanding((Base + 0xa000) / PageSize);
        memory[0xa123] ^= 1;
        BufferBrought(Base + 0xa000, Base + 0xb000);
        handed = seen.wrong_handover - wrong == 1 && seen.wrong_handover_bytes - bytes_wrong == 1;
        seen.wrong_handover.store(wrong);
        Store(0xa000, 0xb000); // restore memory's ownership also at the 128 intervening stores
        // A save of what was not the newest lands over newer bytes: not agreed, whatever memory is called.
        Entered(What::Image, Other + 90, Base, Base + Size);
        SaveBegins(&ticket, Other + 90, Base + 0xa000, Base + 0xb000);
        const u64 over = seen.land_over_newer_bytes;
        BeforeLanding((Base + 0xa000) / PageSize);
        memory[0xa200] ^= 1;
        Landed(&ticket, Base + 0xa000, Base + 0xb000);
        SaveEnds(&ticket);
        handed &= seen.land_over_newer_bytes - over == 0x1000;
        Left(Other + 90);
        // An image that shows the first page twice; only the second one is loaded: that edge has it, and a look goes there.
        constexpr u64 Twice = Other + 91;
        Entered(What::Image, Twice, Base, Base + PageSize);
        const std::array list{Piece{0, Base, PageSize}, Piece{PageSize, Base, PageSize}};
        Stored(Base, Base + PageSize); // (the pages are swapped: device page 0 is place 1)
        Listed(Twice, list);
        const std::pair second{PageSize, 2 * PageSize};
        ImageLoads(Twice, Base, {&second, 1});
        {
            std::scoped_lock lock{names_mutex};
            const Entry& e = by_handle.at(Twice);
            u32 edge = 9;
            for (const Shows& s : e.shows) edge = s.offset == PageSize ? s.edge : edge;
            const auto look = LookAt(e, {PageSize, 2 * PageSize}, Memory, false), older = LookAt(e, {PageSize, 2 * PageSize}, Memory, true);
            edges_known = Has(PageSize, e.name | edge) && !Has(PageSize, e.name | (1 - edge)) && look && look->sides[0].offset == PageSize && older && older->sides[0].offset == 0;
            // While a store is written and not yet told, its page is not sampled.
            if (look) {
                static std::mutex stripe;
                stripe_of = [](const u8*) { return &stripe; };
                std::promise<void> held, done;
                std::thread store{[&] {
                    const std::scoped_lock lock_{stripe};
                    held.set_value();
                    done.get_future().wait();
                }};
                held.get_future().wait();
                const Stripes taken{look->place, look->size};
                busy_known = !taken;
                done.set_value();
                store.join();
                const Stripes again{look->place, look->size};
                busy_known &= static_cast<bool>(again);
                stripe_of = nullptr;
            }
        }
        Left(Twice);
        // No byte came from the view, or none has a partner in the sample: no evidence.
        Look empty{};
        empty.size = 32;
        empty.sides[0].handle = Image;
        const std::vector<u8> same(32);
        const auto counted = [] { return seen.looks + seen.look_pair_image + seen.look_memory; };
        const u64 before_ = counted();
        for (const bool order : {false, true}) {
            empty.serial = ++serials;
            empty.sides[1] = order ? Look::Side{Other, 32, 0, false, 0} : Look::Side{};
            empty.sides[0].offset = order ? 32 : 0;
            {
                std::scoped_lock lock{names_mutex};
                pending.emplace_back(empty, false);
            }
            EndLook(empty, same, same, false, order, order ? 32 : 0);
        }
        evidence_known = counted() == before_ && seen.looks_empty == 2;
        Left(Other);
        Reaching();
        Showing();
        for (const u64 handle : {Image, Buffer}) Left(handle);
    }
};

/// As if nothing had been: between two scenes and before the game.
void Forget() {
    ForgetSaveEnds(); // (scenes end saves that never land)
#define X(name) seen.name.store(0);
    BOOK_SEEN(X)
#undef X
    for (auto& d : differs) d.store(0);
    for (auto& d : differs_before) d.store(0);
    for (auto& l : lines) l.store(0);
    for (auto& s : spent) s.ns.store(0), s.calls.store(0);
    for (auto& p : plants) p.asked.store(0), p.planted.store(0), p.found.store(0);
    by_handle.clear();
    second.clear();
    by_name.clear();
    buffers.clear();
    images.clear();
    image_spans.clear();
    tickets.clear();
    ticket_chunks.Clear();
    for (Shelf& shelf : shelves) shelf.reports.clear();
    met_reports.clear();
    std::fill_n(report_on.get(), DrillScene::Size / PageSize, u16{0});
    ForgetTaken();
    binds.clear();
    twice.clear();
    without_memory.clear();
    planted_saves.clear();
    suspects.clear();
    waiting.clear();
    refused_looks.clear();
    refused_at.clear();
    moved_pairs.clear();
    pending.clear();
    pending_count.store(0);
    pictures.store(0);
    next_event.store(0);
    next_look.store(0);
    last_buffer.store(0);
    untold_image.handle.store(0);
    unmade_image.handle.store(0);
    untold_store.hi.store(0);
    second_looks.clear();
}
void Drill() {
    // (its lines would crowd out the game's)
    const auto scene = std::make_unique<DrillScene>();
    static const u8* first;
    first = scene->memory.data();
    pointer_of = [](void*, u64 device) -> const u8* {
        return device >= DrillScene::Base && device < DrillScene::Base + DrillScene::Size ? first + ((device - DrillScene::Base) ^ (DrillScene::swapped && device < DrillScene::Base + 2 * PageSize ? PageSize : 0)) : nullptr;
    };
    page_closed = [](void*, u64 page, u64) { return page != DrillScene::OpenPage; };
    backing = first;
    backing_size = DrillScene::Size;
    std::array<bool, static_cast<size_t>(Fault::Count)> wanted{};
    for (size_t i = 0; i < plants.size(); ++i) wanted[i] = std::exchange(plants[i].on, false);
    const u64 every = std::exchange(plant_every, 1);
    const bool any = std::exchange(any_plant, false);
    quiet = true;
    std::string missed;
    u64 looks = 0;
    constexpr size_t Drilled = static_cast<size_t>(Fault::OpMove); // (the operation's own need an operation: they are found in a boot, or by its host test)
    for (size_t i = 0; i <= Drilled; ++i) { // the last one without a fault
        const auto book = std::make_unique<Book>(DrillPages);
        active = book.get();
        Forget();
        if (i < Drilled) plants[i].on = any_plant = true;
        book->plant = LastingPlant();
        running.store(true);
        scene->Play();
        std::string wrong;
        const auto need = [&](bool good, std::string_view what) {
            if (!good) wrong += " " + std::string{what};
        };
        if (i < Drilled) {
            need(plants[i].found != 0, fault_names[i]);
        } else { // (each: a case of the scene that a check or a hook does not see)
            need(WrongSoFar() == 0, "wrong-without-a-fault");
            need(seen.look_pair_image && seen.look_memory && seen.look_buffers && refused_looks.empty(), "looks");
            need(seen.open_filled_bytes != 0, "filled-open-page");
            need(seen.open_landed_bytes != 0, "landed-open-page");
            need(seen.images_moved != 0, "moved-image");
            need(seen.look_other_order != 0, "other-order");
            need(scene->rest_stays, "moved-in-part");
            need(scene->report_known, "report-in-parts");
            need(scene->edges_known, "image-edges");
            need(scene->busy_known, "stripes");
            need(scene->evidence_known, "evidence");
            need(scene->both_lost, "together");
            need(scene->given, "given-away");
            need(scene->handed, "handover");
            need(scene->padding_known, "padding");
            need(scene->orphans_known && seen.lacking_from_nobody != 0, "nobodys");
            need(seen.buffer_load_older_sure == 0x10, "buffer-loaded-older");
            need(seen.used_older_differs == 1 && seen.used_older == 1, "used-older");
            need(seen.report_page_meets == 2 && report_on[5] == 0, "report-page");
            need(scene->reaches_known, "which-output");
            need(scene->shows_known, "place-of-texels");
            need(book->Sound(), "unsound");
            // Make all unrelated evidence gates green before trying the negative controls.
            seen.look_images = 100;
            need(std::string_view{Verdict({})} == "RIGHT", "positive-verdict");
            ImageWritten(0xff00, true, false, {}, true);
            need(seen.null_view_writes == 1 && std::string_view{Verdict({})} == "RIGHT", "null-slot");
            need(std::string_view{Verdict({.left_behind = 1})} == "WRONG", "left-behind");
            ImageWritten(0xff00, true, false);
            need(std::string_view{Verdict({})} == "UNRESOLVED_OUTPUT", "unknown-image");
        }
        running.store(false);
        missed += wrong;
        looks += seen.looks;
        if (i < Drilled) plants[i].on = any_plant = false;
    }
    Forget();
    quiet = false;
    for (size_t i = 0; i < plants.size(); ++i) plants[i].on = wanted[i];
    plant_every = every;
    any_plant = any;
    active = nullptr;
    if (missed.empty()) {
        LOG_INFO(HW_GPU, "coh_book drill: all {} planted faults found, nothing wrong without one ({} looks)", Drilled, looks);
    } else {
        LOG_ERROR(HW_GPU, "coh_book drill: BLIND for{}", missed);
        Coh::SelftestFailed(1);
    }
}
} // Anonymous namespace
