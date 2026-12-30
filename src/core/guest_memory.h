// SPDX-FileCopyrightText: Copyright 2023 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <atomic>
#include <iterator>
#include <memory>
#include <optional>
#include <span>
#include <type_traits>
#include <vector>

#include "common/assert.h"
#include "common/scratch_buffer.h"

#include "common/nx2_guest_writable.h"

namespace Core::Memory {

/// Read traps (Memory::RasterizerArmReadTraps) by configuration: no reactive flushing, not NCE
/// (they need a fastmem arena as well).
bool ReadTrapsConfigured();


/// Writers of guest backing that don't go through Memory's rasterizer path (GPU-side writes:
/// inline, DMA, query and semaphore values, downloads; kernel copies) count themselves in for the
/// write (BackingWriteScope). A transfer copying GPU bytes back excludes them: it fails if one is
/// in, and one arriving meanwhile waits the microseconds of the copy. No per-thread state, so a
/// guest fiber that yields inside a scope and resumes on another host thread is fine (it only
/// keeps transfers from copying back for that long); scopes are still kept to the write itself.
bool TryExcludeBackingWrites();
void EndBackingWriteExclusion();

class BackingWriteScope {
public:
#ifdef NX2_COH_DIAG
    // Only the GPU recorder has thread affinity; guest fibers can migrate.
    static inline thread_local unsigned recorder_depth{};
#endif
    BackingWriteScope();
    ~BackingWriteScope();
    BackingWriteScope(const BackingWriteScope&) = delete;
    BackingWriteScope& operator=(const BackingWriteScope&) = delete;
};

enum GuestMemoryFlags : u32 {
    Read = 1 << 0,
    Write = 1 << 1,
    Safe = 1 << 2,
    Cached = 1 << 3,

    SafeRead = Read | Safe,
    SafeWrite = Write | Safe,
    SafeReadWrite = SafeRead | SafeWrite,
    SafeReadCachedWrite = SafeReadWrite | Cached,

    UnsafeRead = Read,
    UnsafeWrite = Write,
    UnsafeReadWrite = UnsafeRead | UnsafeWrite,
    UnsafeReadCachedWrite = UnsafeReadWrite | Cached,
};

template <typename M, typename T, GuestMemoryFlags FLAGS>
class GuestMemory {
    using iterator = T*;
    using const_iterator = const T*;
    using value_type = T;
    using element_type = T;
    using iterator_category = std::contiguous_iterator_tag;

public:
    /// Without the Write flag the span may be guest memory itself: to read only.
    using Access = std::conditional_t<(FLAGS & GuestMemoryFlags::Write) != 0, T, const T>;

    GuestMemory() = delete;
    explicit GuestMemory(M& memory, u64 addr, std::size_t size,
                         Common::ScratchBuffer<T>* backup = nullptr)
        : m_memory{&memory}, m_addr{addr}, m_size{size} {
        static_assert(FLAGS & GuestMemoryFlags::Read || FLAGS & GuestMemoryFlags::Write);
        if constexpr (!(FLAGS & GuestMemoryFlags::Read)) {
            if (!this->TrySetSpan()) {
                if (backup) {
                    backup->resize_destructive(this->size());
                    m_data_span = *backup;
                    m_span_valid = true;
                    m_is_data_copy = true;
                } else {
                    m_data_copy.resize(this->size());
                    m_data_span = std::span(m_data_copy);
                    m_span_valid = true;
                    m_is_data_copy = true;
                }
            }
        } else if constexpr (FLAGS & GuestMemoryFlags::Read) {
            Read(addr, size, backup);
        }
    }

    ~GuestMemory()
        requires((FLAGS & GuestMemoryFlags::Write) == 0)
    = default;

    GuestMemory(GuestMemory&& rhs) = default;
    GuestMemory& operator=(GuestMemory&& rhs) = default;

    Access* data() noexcept {
        return m_data_span.data();
    }

    const T* data() const noexcept {
        return m_data_span.data();
    }

    size_t size() const noexcept {
        return m_size;
    }

    size_t size_bytes() const noexcept {
        return this->size() * sizeof(T);
    }

    [[nodiscard]] Access* begin() noexcept {
        return this->data();
    }

    [[nodiscard]] const T* begin() const noexcept {
        return this->data();
    }

    [[nodiscard]] Access* end() noexcept {
        return this->data() + this->size();
    }

    [[nodiscard]] const T* end() const noexcept {
        return this->data() + this->size();
    }

    Access& operator[](size_t index) noexcept {
        return m_data_span[index];
    }

    const T& operator[](size_t index) const noexcept {
        return m_data_span[index];
    }

    /// Only for a span whose write tells nobody: a store that tells is one place from its beginning.
    void SetAddressAndSize(u64 addr, std::size_t size) noexcept
        requires((FLAGS & (GuestMemoryFlags::Safe | GuestMemoryFlags::Cached)) == 0)
    {
        m_addr = addr;
        m_size = size;
        m_addr_changed = true;
    }

    std::span<Access> Read(u64 addr, std::size_t size,
                      Common::ScratchBuffer<T>* backup = nullptr) noexcept {
        m_addr = addr;
        m_size = size;
        if (m_size == 0) {
            m_is_data_copy = true;
            return {};
        }

        if (this->TrySetSpan()) {
            if constexpr (FLAGS & GuestMemoryFlags::Safe && M::HAS_FLUSH_INVALIDATION) {
                m_memory->FlushRegion(m_addr, this->size_bytes());
            } else if constexpr (!(FLAGS & GuestMemoryFlags::Safe) &&
                                 requires { m_memory->NoteUnsafeSpanRead(m_addr, m_size); }) {
                // Read in place without a flush (the dlpages tripwire counts its gap pages).
                if (M::GapProbeOn()) [[unlikely]] {
                    m_memory->NoteUnsafeSpanRead(m_addr, this->size_bytes());
                }
            }
        } else {
            if (backup) {
                backup->resize_destructive(this->size());
                m_data_span = *backup;
            } else {
                m_data_copy.resize(this->size());
                m_data_span = std::span(m_data_copy);
            }
            m_is_data_copy = true;
            m_span_valid = true;
            if constexpr (FLAGS & GuestMemoryFlags::Safe) {
                m_memory->ReadBlock(m_addr, m_data_span.data(), this->size_bytes());
            } else {
                m_memory->ReadBlockUnsafe(m_addr, m_data_span.data(), this->size_bytes());
            }
        }
        return m_data_span;
    }

    void Write(std::span<T> write_data) noexcept {
        if constexpr ((FLAGS & (GuestMemoryFlags::Cached | GuestMemoryFlags::Safe)) != 0) {
            m_memory->WriteBlock(m_addr, write_data.data(), this->size_bytes());
        } else {
            m_memory->WriteBlockUnsafe(m_addr, write_data.data(), this->size_bytes());
        }
    }

    bool TrySetSpan() noexcept {
        if constexpr ((FLAGS & GuestMemoryFlags::Write) && requires { M::WritesByPage(); }) {
            // A writable span can cover many stripes. Reuse the normal staged
            // route so each successful page is published before its unlock.
            if (M::WritesByPage()) return false;
        }
        if (const u8* ptr = m_memory->GetSpan(m_addr, this->size_bytes()); ptr) {
            m_data_span = {reinterpret_cast<T*>(Common::GuestBytes::Span(ptr)), this->size()};
            m_span_valid = true;
            m_is_data_copy = false;
            return true;
        }
        return false;
    }

protected:
    /// One to write exists only as part of a GuestMemoryScoped: in place its scope tells the caches.
    ~GuestMemory()
        requires((FLAGS & GuestMemoryFlags::Write) != 0)
    = default;

    bool IsDataCopy() const noexcept {
        return m_is_data_copy;
    }

    bool AddressChanged() const noexcept {
        return m_addr_changed;
    }

    M* m_memory;
    u64 m_addr{};
    size_t m_size{};
    std::span<T> m_data_span{};
    std::vector<T> m_data_copy{};
    bool m_span_valid{false};
    bool m_is_data_copy{false};
    bool m_addr_changed{false};
};

/// What a scoped span holds while its caller writes: with `Tells` the store itself (M::StoreScope),
/// which nothing may land on until the caches are told at its end; else only the exclusion.
template <typename M, bool Tells>
struct ScopedStore {
    using Type = std::optional<typename M::StoreScope>;
};
template <typename M>
struct ScopedStore<M, false> {
    using Type = BackingWriteScope;
};

/// A span to write, in guest memory itself where the range is contiguous there. In place the store
/// begins with the span (after the read-back of a Safe one) and ends with it: keep it to the write.
template <typename M, typename T, GuestMemoryFlags FLAGS>
class GuestMemoryScoped : public GuestMemory<M, T, FLAGS> {
    static_assert((FLAGS & GuestMemoryFlags::Write) != 0);
    static constexpr bool Tells = (FLAGS & (GuestMemoryFlags::Safe | GuestMemoryFlags::Cached)) != 0;

public:
    GuestMemoryScoped() = delete;
    explicit GuestMemoryScoped(M& memory, u64 addr, std::size_t size,
                               Common::ScratchBuffer<T>* backup = nullptr)
        : GuestMemory<M, T, FLAGS>(memory, addr, size, backup) {
        if constexpr (Tells) {
            if (!this->IsDataCopy() && this->size() != 0) {
                m_store.emplace(memory, addr, this->size_bytes(), typename M::StoreScope::InPlace{});
            }
        }
    }

    ~GuestMemoryScoped() {
        if (this->size() == 0) [[unlikely]] {
            return;
        }
        if (this->AddressChanged() || this->IsDataCopy()) {
            ASSERT(this->m_span_valid);
            if constexpr ((FLAGS & (GuestMemoryFlags::Cached | GuestMemoryFlags::Safe)) != 0) {
                this->m_memory->WriteBlock(this->m_addr, this->data(), this->size_bytes());
            } else {
                this->m_memory->WriteBlockUnsafe(this->m_addr, this->data(), this->size_bytes());
            }
        }
        // (else in place: m_store ends now and tells)
    }

private:
    typename ScopedStore<M, Tells>::Type m_store;
};

} // namespace Core::Memory
