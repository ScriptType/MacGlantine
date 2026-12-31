// SPDX-FileCopyrightText: Copyright 2023 yuzu Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <atomic>

#include "common/common_funcs.h"
#include "common/common_types.h"

namespace VideoCommon {

enum class QueryFlagBits : u32 {
    HasTimestamp = 1 << 0,       ///< Indicates if this query has a timestamp.
    IsFinalValueSynced = 1 << 1, ///< Indicates if the query has been synced in the host
    IsHostSynced = 1 << 2,       ///< Indicates if the query has been synced in the host
    IsGuestSynced = 1 << 3,      ///< Indicates if the query has been synced with the guest.
    IsHostManaged = 1 << 4,      ///< Indicates if this query points to a host query
    IsRewritten = 1 << 5,        ///< Indicates if this query was rewritten by another query
    IsInvalidated = 1 << 6,      ///< Indicates the value of th query has been nullified.
    IsOrphan = 1 << 7,           ///< Indicates the query has not been set by a guest query.
    IsFence = 1 << 8,            ///< Indicates the query is a fence.
    IsDirectWritten = 1 << 9,    ///< Its value (and timestamp) went into direct guest memory on
                                 ///< the GPU timeline (direct storage buffers): the CPU writes
                                 ///< none.
    IsNoHostCopy = 1 << 10,      ///< The caches are told of its store (TellWord): no copy on the GPU, which
                                 ///< would come after a newer one's.
    IsPayloadFirst = 1 << 11,    ///< A 32-bit count in four words: the guest's payload is the first, the value
                                 ///< the second. The CPU writes it: the GPU's copy is the bare value.
};
DECLARE_ENUM_FLAG_OPERATORS(QueryFlagBits)

// QueryBase::flags is also accessed by std::atomic_ref (PublishFinalValue).
static_assert(std::atomic_ref<QueryFlagBits>::is_always_lock_free &&
              std::atomic_ref<QueryFlagBits>::required_alignment <= alignof(QueryFlagBits));

class QueryBase {
public:
    DAddr guest_address{};
    u64 book_report{}; ///< Full report name for this use of the query, not the slot number.
    u64 book_place{~u64{0}}; ///< ... and where in memory it was accepted (NamedReport)
    QueryFlagBits flags{};
    u64 value{};
    /// The host GPU copied the value its fence writes into the cache buffer (SamplesStreamer
    /// PresyncWrites): ValueInStream. Invalidating the query stores ValueInvalidated, which
    /// stays (CPU threads invalidate while the GPU thread sets it: it sets only from
    /// ValueNotInStream, by compare-exchange). Not in `flags`, which the fencing thread changes:
    /// accessed with std::atomic_ref only (QueryCacheBase::ClassifyReportOperand).
    static constexpr u8 ValueNotInStream = 0, ValueInStream = 1, ValueInvalidated = 2;
    u8 value_in_stream{ValueNotInStream};
    /// Phantom samples the written report adds to `value` (draws the host did not count since
    /// the guest's reset: dropped by async shader building, or no host query was free; set by
    /// the samples streamer's WriteCounter). Such a report is written by the CPU (WriteReport),
    /// never compared or copied raw on the GPU.
    u64 phantom{};
    /// The reports to the same guest slot before and after this one that wait for their fence too
    /// (QueryLocation::raw, under cache_mutex): the cache names only the newest (InvalidateOlder).
    static constexpr u32 NoReport = ~u32{0};
    u32 older{NoReport};
    u32 newer{NoReport};

    /// Sets IsFinalValueSynced once `value` holds the final value, by a release RMW: the
    /// fencing thread does it (PopUnsyncedQueries) without the cache's locks.
    void PublishFinalValue() noexcept {
        SetFlags(QueryFlagBits::IsFinalValueSynced);
    }

    /// ORs `bits` into `flags` by an atomic RMW: the flags of a query other threads can see (the
    /// fencing thread's PublishFinalValue, readers on vCPU threads) change only this way, or a
    /// plain `|=` here could undo a concurrent PublishFinalValue.
    void SetFlags(QueryFlagBits bits) noexcept {
        std::atomic_ref<QueryFlagBits> ref{flags};
        QueryFlagBits current = ref.load(std::memory_order_relaxed);
        while (!ref.compare_exchange_weak(current, current | bits, std::memory_order_release,
                                          std::memory_order_relaxed)) {
        }
    }

protected:
    // Default constructor
    QueryBase() = default;

    // Parameterized constructor
    QueryBase(DAddr address, QueryFlagBits flags_, u64 value_)
        : guest_address(address), flags(flags_), value{value_} {}
};

class GuestQuery : public QueryBase {
public:
    // Parameterized constructor
    GuestQuery(bool isLong, VAddr address, u64 queryValue)
        : QueryBase(address, QueryFlagBits::IsFinalValueSynced, queryValue) {
        if (isLong) {
            flags |= QueryFlagBits::HasTimestamp;
        }
    }
};

class HostQueryBase : public QueryBase {
public:
    // Default constructor
    HostQueryBase() : QueryBase(0, QueryFlagBits::IsHostManaged | QueryFlagBits::IsOrphan, 0) {}

    // Parameterized constructor
    HostQueryBase(bool has_timestamp, VAddr address)
        : QueryBase(address, QueryFlagBits::IsHostManaged, 0), start_bank_id{}, size_banks{},
          start_slot{}, size_slots{} {
        if (has_timestamp) {
            flags |= QueryFlagBits::HasTimestamp;
        }
    }

    u32 start_bank_id{};
    u32 size_banks{};
    size_t start_slot{};
    size_t size_slots{};
    /// The operation writing its report may add a nonzero amend value (GPU thread only).
    bool amend_nonzero{};
};

} // namespace VideoCommon
