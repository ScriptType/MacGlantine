// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// Included by nx2_coh_book_feed.cpp. Only the book owns the frozen route, due bytes and debt.
namespace VideoCommon::BookLanding {

// Its address names a live ticket in the book; its lifetime ends after the last copy releases it.
struct SaveToken {
    Path path;
    u64 begin, end;
    bool maxwell{};
};
static std::pmr::synchronized_pool_resource ticket_pool;

Ticket::Ticket() noexcept = default;
Ticket::Ticket(std::shared_ptr<SaveToken> token) noexcept : state{std::move(token)} {}
Ticket::Ticket(const Ticket&) noexcept = default;
Ticket::Ticket(Ticket&&) noexcept = default;
Ticket& Ticket::operator=(const Ticket&) noexcept = default;
Ticket& Ticket::operator=(Ticket&&) noexcept = default;
Ticket::~Ticket() = default;

BufferTickets::BufferTickets(u64 base, std::span<const BufferCopy> copies) noexcept
    : first{copies.data()} {
    try {
        tickets.reserve(copies.size());
        for (const BufferCopy& copy : copies) {
            const u64 begin = base + copy.src_offset;
            tickets.push_back(CaptureTicket(Path::BufferSync, 0, begin, begin + copy.size));
        }
    } catch (...) {
        tickets.clear();
        ++CohBook::Feed::seen.sample_full;
    }
}
BufferTickets::~BufferTickets() = default;
const Ticket& BufferTickets::operator[](const BufferCopy& copy) const noexcept {
    static const Ticket empty;
    return tickets.empty() ? empty : tickets[&copy - first];
}

void MarkTicketMaxwell(const Ticket& ticket) noexcept {
    if (ticket) ticket->maxwell = true;
#ifdef NX2_COH_DIAG
    if (ticket && Coh::Ingress::active) Coh::Ingress::NoteMaxwellWrite(ticket->begin, ticket->end - ticket->begin);
#endif
}

Ticket CaptureTicket(Path path, u64 image, u64 begin, u64 end) noexcept try {
    if (begin >= end || EntryCheck::Planted(EntryCheck::Plant::Save)) return {};
    std::pmr::polymorphic_allocator<SaveToken> pool{&ticket_pool};
    std::shared_ptr<SaveToken> ticket{pool.new_object<SaveToken>(), [](SaveToken* t) {
        CohBook::Feed::SaveEnds(t);
        EntryCheck::Ends(EntryCheck::Holder::Save, t);
        std::pmr::polymorphic_allocator<SaveToken>{&ticket_pool}.delete_object(t);
    }, pool};
    ticket->path = path;
    ticket->begin = begin;
    ticket->end = end;
    const bool buffer = path == Path::BufferPop || path == Path::BufferSync;
    EntryCheck::Entered(EntryCheck::Holder::Save, buffer ? EntryCheck::OfBuffer : image, EntryCheck::NewNumber(), begin, end);
    EntryCheck::Begins(EntryCheck::Holder::Save, &*ticket);
    CohBook::Feed::SaveBegins(&*ticket, image, begin, end);
    return Ticket{std::move(ticket)};
} catch (...) {
    return {};
}

Ticket::Slice Ticket::At(u64 offset, u64 size) const noexcept {
    if (!state || offset >= state->end - state->begin) return {};
    const u64 device = state->begin + offset;
    return {device, (std::min)(size, state->end - device)};
}

u64 LandGuest(const Ticket& ticket, u64 begin, u64 end, const u8* data, bool keep_x8) noexcept {
    if (!ticket || !data) return 0;
    const bool native = ticket->path == Path::ImagePop || ticket->path == Path::ImageSync || ticket->path == Path::Dma;
    return CohBook::Feed::LandTicket(&*ticket, begin, end, data, native && Coh::Ingress::active && !ticket->maxwell, keep_x8);
}

// 3.7t: a polling core may see a sequence number before the fence. Even
// within a step the number can be anywhere: publish naturally aligned,
// indivisible stores in order. Never widen a store beyond the due range.
// The source is staging memory (also for mirrors), not the guest backing.
static void PublishBookBytes(u8* dst, const u8* src, size_t size, size_t plain) noexcept {
    if (plain) {
        std::memmove(dst, src, plain);
        dst += plain;
        src += plain;
        size -= plain;
    }
    if (!size) return;
    const auto put = [&]<class T>() {
        T value;
        std::memcpy(&value, src, sizeof(T));
        std::atomic_ref<T>(*reinterpret_cast<T*>(dst)).store(value, std::memory_order_release);
        dst += sizeof(T);
        src += sizeof(T);
        size -= sizeof(T);
    };
    // Before every exact part, even after a hole, a page boundary or an earlier run.
#if defined(__aarch64__)
    asm volatile("dmb ishst" ::: "memory");
#else
    std::atomic_thread_fence(std::memory_order_release);
#endif
    if (reinterpret_cast<std::uintptr_t>(dst) & 1) put.template operator()<u8>();
    if (size >= 2 && (reinterpret_cast<std::uintptr_t>(dst) & 2)) put.template operator()<u16>();
    if (size >= 4 && (reinterpret_cast<std::uintptr_t>(dst) & 4)) put.template operator()<u32>();
    while (size >= 8) put.template operator()<u64>();
    if (size >= 4) put.template operator()<u32>();
    if (size >= 2) put.template operator()<u16>();
    if (size) put.template operator()<u8>();
}

u64 LandBook(u64 begin, u64 end, const u8* data, const BookDue& due, bool keep_x8) noexcept {
    u64 total = 0;
    try {
        for (u64 at = begin; at < end;) {
            const u64 page = at & ~u64{4095};
            const u64 stop = (std::min)(end, page + 4096);
            auto* host = Common::GuestBytes::Landing(Common::PageGate::g_backing + page);
            std::unique_lock stripe{Core::Memory::CachedWriteLock(host), std::try_to_lock};
            if (!stripe.owns_lock()) {
                static const bool debug = [] {
                    const char* value = std::getenv("EDEN_NX2_HV_OWNERSHIP_CHECK");
                    return value && value[0] == '1';
                }();
                if (debug) {
                    // The debug vCPU may be waiting for this thread with the stripe held.
                    busy.fetch_add(1, std::memory_order_relaxed);
                    at = stop;
                    continue;
                }
                auto& waiters = Core::Memory::CachedWriteLockWaiters();
                waiters.fetch_add(1, std::memory_order_relaxed);
                stripe.lock();
                waiters.fetch_sub(1, std::memory_order_relaxed);
            }
            // Ask by save name, publish the due pieces, then tell. One stripe hold for all three.
            const Core::Memory::BackingWriteScope own;
            due(at, stop, [&](u64 lo, u64 hi, u64 exact_from) {
#ifdef NX2_COH_DIAG
                Common::Nx2Direct::g_watched.Host(host + (lo - page), hi - lo, Common::Nx2Direct::Watched::Landing);
#endif
                const u8* from = data + (lo - begin);
                std::array<u8, 4096> mixed;
                if (keep_x8) {
                    std::memcpy(mixed.data(), from, hi - lo);
                    for (u64 x = lo | 3; x < hi; x += 4) mixed[x - lo] = host[x - page];
                    from = mixed.data();
                }
                PublishBookBytes(host + (lo - page), from, hi - lo,
                                 std::clamp(exact_from, lo, hi) - lo);
                total += hi - lo;
            });
            at = stop;
        }
    } catch (...) {
        ++CohBook::Feed::seen.sample_full;
    }
    return total;
}

} // namespace VideoCommon::BookLanding
