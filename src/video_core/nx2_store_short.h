// SPDX-FileCopyrightText: Copyright 2026 MacGlantine Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once


#include <atomic>
#include <cstddef>
#include <mutex>

#include "common/common_types.h"
#include "video_core/nx2_inval_skip.h"

/// A small store of the recorder, EDEN_NX2_BOOK=decide: within one page where nobody but the book has to hear of it, it needs no
/// MemoryManager::StoreScope around it. The order of its steps, apart from who carries them out.
namespace VideoCommon::StoreShort {

/// Short, or why it went the full way. Late: short, and told to the caches behind the bytes.
enum class Way : u8 { Short, Late, Pages, Sparse, Memory, Switch, Query, Report, Program, Trap, Buffer, Count };

inline u8 plant{}; ///< Host test only. 1: no second look; 2: a query's flag is not asked

/// Whoever acts on a store by a flag of its page. Images do not: with `decide` they hear of it from the book alone.
[[nodiscard]] inline Way WhoActs(u8 flags) noexcept {
    if ((flags & InvalSkip::QueryBit) != 0 && plant != 2) return Way::Query;
    if ((flags & InvalSkip::ReportBit) != 0) return Way::Report; // (or the page's memory has a second device address)
    if ((flags & (InvalSkip::ShaderBit | InvalSkip::RejectedBit)) != 0) return Way::Program;
    return (flags & InvalSkip::TrapBit) != 0 ? Way::Trap : Way::Short;
}

/// One store of a row of them, in the game's order (MemoryManager::WriteBlocks)
struct Block {
    u64 dest; ///< GPU address
    const u8* src;
    u64 size;
};

/// `count` stores that follow each other into one page, given by a device address in it. What is asked about the page is asked once for all of them:
/// wait(): for the chip, without a lock; false: the first store is over, nothing is stored. The chip's work is noted by page, and only by the recorder,
/// who is here. needs(): who else has to hear. In one hold of the page's stripe: copy(i), the bytes of each, in order; tell(n), those n to the book, each
/// with its own range, behind ONE full fence. stands(): asked before the bytes of each further store: does the page still lie where it was found? If not, or if
/// somebody acts on its stores by now, the row ends there and the rest begins anew. late(n): the caches are told as at the end of the full way.
/// Returns how many stores are over. 0: nothing was done, the first has to go the full way.
template <class Wait, class Needs, class Stands, class Copy, class Tell, class Late>
[[nodiscard]] size_t OnePage(u64 device, size_t count, std::mutex& stripe, Way& way, Wait&& wait, Needs&& needs, Stands&& stands, Copy&& copy, Tell&& tell, Late&& late) {
    if (!wait()) return 1;
    if ((way = needs()) != Way::Short) return 0;
    size_t done = 0;
    {
        const std::scoped_lock hold{stripe};
        do {
            copy(done);
        } while (++done < count && stands() && WhoActs(InvalSkip::FlagsIn(device, 1)) == Way::Short);
        // Bytes and telling in one hold of the stripe (rules, O1). All bytes, then the fence, then every look: at the page's mark in the book (tell) and at its flags (below). Whoever comes sets mark or flag first and
        // reads memory behind a fence of its own: it has the bytes, or it is seen here.
        std::atomic_thread_fence(std::memory_order_seq_cst);
        tell(done);
    }
    // Needed: a program registered since the first look was read before these bytes, and the front's prepared records do not ask the book for it, only
    // whether an announcement has removed it. Its flag is set before it can be used; the bytes are written before the flag is read.
    if (plant != 1 && WhoActs(InvalSkip::FlagsIn(device, 1)) != Way::Short) {
        late(done);
        way = Way::Late;
    }
    return done;
}

} // namespace VideoCommon::StoreShort

