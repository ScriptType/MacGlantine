// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2022 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <atomic>
#include <iterator>
#include <cstring>
#include <memory>
#include <new>
#include <type_traits>

#if defined(__APPLE__) || defined(__linux__)
#include <sys/mman.h>
#endif

namespace Common {

namespace ScratchDetail {
/// Buffers of at least this size are mapped from the system and unmapped when freed: a freed
/// heap block of this size stays in the allocator's large cache, dirty, and memory pressure does
/// not return it (MKW: 0.45-0.75 GB of freed blit and unswizzle scratch).
inline constexpr size_t MapBytes = size_t{8} << 20;
/// Buffers mapped since boot (census: each one faults its pages in afresh), and of those the
/// ones over 64 MiB.
inline std::atomic<unsigned long long> maps{0};
inline std::atomic<unsigned long long> maps_over_64m{0};

} // namespace ScratchDetail

/**
 * ScratchBuffer class
 * This class creates a default initialized heap allocated buffer for cases such as intermediate
 * buffers being copied into entirely, where value initializing members during allocation or resize
 * is redundant.
 */
template <typename T>
class ScratchBuffer {
    /// Frees what Allocate made: unmaps a mapped buffer (mapped_bytes != 0), else delete[].
    struct Deleter {
        size_t mapped_bytes{};
        void operator()(T* pointer) const noexcept {
#if defined(__APPLE__) || defined(__linux__)
            if (mapped_bytes != 0) {
                munmap(pointer, mapped_bytes);
                return;
            }
#endif
            delete[] pointer;
        }
    };
    using Storage = std::unique_ptr<T[], Deleter>;

    /// Default-initialized storage for `count` elements, as make_unique_for_overwrite gives.
    static Storage Allocate(size_t count) {
#if defined(__APPLE__) || defined(__linux__)
        if constexpr (std::is_trivially_default_constructible_v<T> &&
                      std::is_trivially_destructible_v<T>) {
            if (count * sizeof(T) >= ScratchDetail::MapBytes) {
                // (The system rounds both calls to whole pages.)
                const size_t length = count * sizeof(T);
                void* const mapped = mmap(nullptr, length, PROT_READ | PROT_WRITE,
                                          MAP_PRIVATE | MAP_ANON, -1, 0);
                if (mapped != MAP_FAILED) {
                    ScratchDetail::maps.fetch_add(1, std::memory_order_relaxed);
                    if (length > (size_t{64} << 20)) {
                        ScratchDetail::maps_over_64m.fetch_add(1, std::memory_order_relaxed);
                    }
                    // Starts the array's lifetime; default-initialization of a trivial type
                    // writes nothing, so the pages stay untouched until used.
                    return Storage{::new (mapped) T[count], Deleter{length}};
                }
            }
        }
#endif
        return Storage{new T[count], Deleter{}};
    }

public:
    using element_type = T;
    using value_type = T;
    using size_type = size_t;
    using difference_type = std::ptrdiff_t;
    using pointer = T*;
    using const_pointer = const T*;
    using reference = T&;
    using const_reference = const T&;
    using iterator = pointer;
    using const_iterator = const_pointer;
    using iterator_category = std::random_access_iterator_tag;
    using iterator_concept = std::contiguous_iterator_tag;

    ScratchBuffer() = default;

    explicit ScratchBuffer(size_type initial_capacity)
        : last_requested_size{initial_capacity}
        , buffer_capacity{initial_capacity}
        , buffer{Allocate(initial_capacity)} {}

    ~ScratchBuffer() = default;
    ScratchBuffer(const ScratchBuffer&) = delete;
    ScratchBuffer& operator=(const ScratchBuffer&) = delete;

    ScratchBuffer(ScratchBuffer&& other) noexcept {
        swap(other);
        other.last_requested_size = 0;
        other.buffer_capacity = 0;
        other.buffer.reset();
    }

    ScratchBuffer& operator=(ScratchBuffer&& other) noexcept {
        swap(other);
        other.last_requested_size = 0;
        other.buffer_capacity = 0;
        other.buffer.reset();
        return *this;
    }

    /// This will only grow the buffer's capacity if size is greater than the current capacity.
    /// The previously held data will remain intact.
    void resize(size_type size) {
        if (size > buffer_capacity) {
            Storage new_buffer = Allocate(size);
            if (buffer_capacity != 0) {
                std::memcpy(new_buffer.get(), buffer.get(), buffer_capacity * sizeof(T));
            }
            buffer = std::move(new_buffer);
            buffer_capacity = size;
        }
        last_requested_size = size;
    }

    /// This will only grow the buffer's capacity if size is greater than the current capacity.
    /// The previously held data will be destroyed if a reallocation occurs.
    void resize_destructive(size_type size) {
        if (size > buffer_capacity) {
            buffer_capacity = size;
            buffer = Allocate(buffer_capacity);
        }
        last_requested_size = size;
    }

    [[nodiscard]] pointer data() noexcept {
        return buffer.get();
    }

    [[nodiscard]] const_pointer data() const noexcept {
        return buffer.get();
    }

    [[nodiscard]] iterator begin() noexcept {
        return data();
    }

    [[nodiscard]] const_iterator begin() const noexcept {
        return data();
    }

    [[nodiscard]] iterator end() noexcept {
        return data() + last_requested_size;
    }

    [[nodiscard]] const_iterator end() const noexcept {
        return data() + last_requested_size;
    }

    [[nodiscard]] reference operator[](size_type i) {
        return buffer[i];
    }

    [[nodiscard]] const_reference operator[](size_type i) const {
        return buffer[i];
    }

    [[nodiscard]] size_type size() const noexcept {
        return last_requested_size;
    }

    [[nodiscard]] size_type capacity() const noexcept {
        return buffer_capacity;
    }

    /// Frees the buffer; the next resize allocates it again.
    void release() noexcept {
        buffer.reset();
        buffer_capacity = 0;
        last_requested_size = 0;
    }

    void swap(ScratchBuffer& other) noexcept {
        std::swap(last_requested_size, other.last_requested_size);
        std::swap(buffer_capacity, other.buffer_capacity);
        std::swap(buffer, other.buffer);
    }

private:
    size_type last_requested_size{};
    size_type buffer_capacity{};
    Storage buffer{};
};

} // namespace Common
