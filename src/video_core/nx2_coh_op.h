// SPDX-FileCopyrightText: Copyright 2026 MacGlantine Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once


#include <functional>
#include <map>
#include <span>
#include <utility>
#include <vector>

#include "common/common_types.h"
#include "video_core/nx2_coh_book.h"

/// One guest operation as the book's rules want it (RULES-BOOK.md 3.7a, "The operation"): what it needs is taken, inputs first,
/// then outputs; all of it becomes one plan; whoever can (renderer_vulkan/vk_book_op.h) carries it out.
///
/// Local to one operation, under both cache locks from Take to the acceptance. It keeps no fact of its own: who has the newest
/// bytes the book says. It moves no byte, waits for nothing and calls nobody but the book.
namespace VideoCommon::CohBook {

/// What the operation does with one view.
struct Want {
    Name view{};
    std::vector<Part> reach;
    bool writes{};
    bool covers{}; ///< It surely writes all of the reach (W2): nothing is brought
    bool guessed{}; ///< Nobody knows that it is read: only memory's bytes are brought
};

class Operation {
public:
    struct Counts {
        u64 takes, clean; ///< Views asked for; nothing lacked
        u64 moves, chained;      ///< Planned; ... whose source got its bytes in this very plan, so the first source is named
        u64 second, dropped, dropped_bytes; ///< Moves by another holder after a refusal; nobody could bring it: the view lacks it still
        u64 reports, report_bytes; ///< ... because a report is the newest there: no wait (T), the view lacks it still and never holds it by a write
        u64 nobody_bytes;        ///< Step 3 only: nobody has them (Lost)
        u64 widened, widened_bytes; ///< Memory's bytes taken along on the same page
        u64 replaced, replaced_bytes; ///< Planned once more, because a store came between two Takes: the later answer counts
        u64 left, left_bytes;    ///< Not moved and nobody else asked: memory's bytes for which a pass would have had to end
        u64 rival, rival_bytes;     ///< ... or not, because who refused wrote there in the same operation: it stays the holder, the writer stale
        u64 instead, instead_bytes; ///< A refused writer became the holder: older bytes than the refused ones may stand between what it wrote
    };

    /// T for each of them. @pre the pages of every reach are closed, and that is in force.
    void Take(Book& book, std::span<const Want> wants) noexcept;
    /// Takes along what v lacks of memory's bytes beside those the plan already brings it from there: what hangs together on the same page,
    /// up to another holder. `all`: v's whole place. `may`: whether these bytes of the view can be written now; asked of both.
    /// Without it a buffer copy that is read piece by piece is filled piece by piece, each time by a copy of its own.
    void Widen(Book& book, Name v, std::span<const Part> all, u32 page_bits, const std::function<bool(const Part&)>& may);
    /// Shared by binding-time uploads and the operation itself. The caller appends to plan, never changes its prefix.
    static void WidenMemory(Book& book, Name v, std::span<const Part> all, u32 page_bits, const std::vector<Move>& plan,
                            const std::function<bool(const Part&)>& may, const std::function<void(const Part&)>& take);
    /// These are not made, and no other holder is asked: the view lacks them still.
    void Leave(Book& book, std::span<const Move> moves);
    /// What has to be moved now, in one batch. Every source is as it was before the batch, and none is a target of it at that place.
    [[nodiscard]] std::span<const Move> Plan() const noexcept {
        return plan;
    }
    /// These parts of the plan could not be moved (F). The new plan brings them from other holders; what no other holder has is
    /// taken back out of the book.
    void Again(Book& book, std::span<const Move> refused);
    /// Where several outputs lie over each other and the last one does not surely cover: these need a merge (W4). `outputs`: in the
    /// order of writing, stores of the program before the attachments.
    struct Overlap {
        u64 lo{}, hi{};
        std::vector<std::pair<size_t, Key>> by; ///< Output, and through which edge; in the order of writing
    };
    [[nodiscard]] static std::vector<Overlap> Overlaps(std::span<const Output> outputs);
    /// For the log: how that was answered. Without a sort, by what encloses them or by their pieces; with one, where something does lie over
    /// something, or a place is in too many runs.
    struct Looked {
        u64 by_ranges, by_pieces, over, many_runs;
    };
    static inline Looked looked{}; ///< The recorder's
    /// W2, W3, W4 at the acceptance. `outputs` as above, each was taken, and what Overlaps names is merged behind the work.
    /// A writer nobody could serve holds what it wrote over the bytes of those who refused, where they are still the only holders and are no
    /// outputs of this operation there themselves.
    /// `members`: of what is merged, who still held it, asked in the same step of the book.
    /// Whether the book is through with the operation too (End).
    [[nodiscard]] bool Accept(Book& book, std::span<const Output> outputs, MergeMembers* members = nullptr);
    /// A page was open right before the batch was to be recorded: nothing of it was made, and nobody else is asked. The views lack it still.
    void Abandon(Book& book, std::span<const Move> moves) noexcept;
    /// All runs of this batch have been recorded or refused; none awaits rollback.
    void Recorded() noexcept { plan.clear(); }
    /// It is over: accepted, or dropped (N: what was moved stays valid).
    void End(Book& book, bool ended = false) noexcept;

    [[nodiscard]] const Counts& Read() const noexcept {
        return counts;
    }

private:
    void Replace(const Move& move);
    void Tidy();
    struct Entered {
        u64 hi{};
        Key from{};
    };
    /// Where a view was entered in this operation: (its key, first byte).
    std::map<std::pair<Key, u64>, Entered> entered;
    std::vector<Move> plan, taken;
    std::vector<std::pair<Key, Key>> tried; ///< Holder and target MOVE refused
    struct Unserved {
        Key to{};
        u64 lo{}, hi{};
        Keys were;
    };
    std::vector<Unserved> unserved; ///< What was dropped, and who had it
    Counts counts{};

    void Add(Book& book, const Move& move) noexcept;
    void Drop(Book& book, const Move& move);
};

} // namespace VideoCommon::CohBook

