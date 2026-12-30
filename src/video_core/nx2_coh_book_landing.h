// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <atomic>
#include <functional>
#include <memory>
#include <span>
#include <vector>

#include "common/common_types.h"

namespace VideoCommon { struct BufferCopy; }
namespace VideoCommon::BookLanding {

enum class Path : u8 { BufferPop, BufferSync, ImagePop, ImageSync, Dma };
struct SaveToken;
// Keep reference-count cleanup branches out of PGO-hashed cache functions.
struct Ticket {
    Ticket() noexcept;
    explicit Ticket(std::shared_ptr<SaveToken> token) noexcept;
    Ticket(const Ticket&) noexcept;
    Ticket(Ticket&&) noexcept;
    Ticket& operator=(const Ticket&) noexcept;
    Ticket& operator=(Ticket&&) noexcept;
    ~Ticket();
    explicit operator bool() const noexcept { return bool(state); }
    SaveToken* operator->() const noexcept { return state.get(); }
    SaveToken& operator*() const noexcept { return *state; }
    /// A slice of this capture only. The book resolves its device address on the frozen route.
    struct Slice { u64 device, size; };
    [[nodiscard]] Slice At(u64 offset, u64 size) const noexcept;
private:
    std::shared_ptr<SaveToken> state;
};

// A synchronous buffer readback can wait once for multiple disjoint copies.
class BufferTickets {
public:
    BufferTickets(u64 base, std::span<const BufferCopy> copies) noexcept;
    ~BufferTickets();
    const Ticket& operator[](const BufferCopy& copy) const noexcept;
private:
    const BufferCopy* first;
    std::vector<Ticket> tickets;
};
/// Frozen at recording, retained by the actual download, including while its source retires.
[[nodiscard]] Ticket CaptureTicket(Path path, u64 image, u64 begin, u64 end) noexcept;
/// The ticket's bytes are in Maxwell GOB order (Coh::Ingress): its landing marks nothing.
void MarkTicketMaxwell(const Ticket& ticket) noexcept;
/// `keep_x8`: as LandBook.
u64 LandGuest(const Ticket& ticket, u64 begin, u64 end, const u8* data, bool keep_x8 = false) noexcept;

/// A save of the book (nx2_coh_book_saves.inc): bytes [begin, end) of the backing. For each page, under its stripe, `due` is asked for the
/// parts that still land, and calls back for each; it tells the book in the same hold. Without a lock of a cache, on any thread.
/// exact_from: first backing byte of this part that must be published in order (3.7t).
using BookLand = std::function<void(u64 begin, u64 end, u64 exact_from)>;
using BookDue = std::function<void(u64 begin, u64 end, const BookLand& land)>;
/// `keep_x8`: texels of 4 bytes whose upper byte nobody wrote. It is taken from memory in the same hold of the page's lock, where no store comes between:
/// memory keeps its own, and the texels still land in one run.
u64 LandBook(u64 begin, u64 end, const u8* data, const BookDue& due, bool keep_x8 = false) noexcept;
inline std::atomic<u64> busy{}; ///< Ownership diagnosis: the vCPU already held the stripe.

} // namespace VideoCommon::BookLanding
