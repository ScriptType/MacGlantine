// SPDX-FileCopyrightText: Copyright 2026 MacGlantine Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

namespace Common {

/// Who writes guest memory through a host pointer. The raw getters return const: every other writer goes through a
/// function that tells the caches (Memory::Write*, MemoryManager::WriteBlock, StoreScope, StoreBacking). Each use of a
/// function here has its row in tools/nx2/guest_writers.tsv; one without a row stops the build.
namespace GuestBytes {
#define NX2_GUEST_WRITE(Name)                                                                      \
    template <typename T>                                                                          \
    [[nodiscard, gnu::always_inline]] constexpr T* Name(const T* pointer) noexcept {               \
        return const_cast<T*>(pointer);                                                            \
    }
NX2_GUEST_WRITE(Store)         ///< Inside a function that stores and tells itself
NX2_GUEST_WRITE(Landing)       ///< Bytes a view held come back: must never tell
NX2_GUEST_WRITE(KernelCopy)    ///< The kernel copies between processes (named exception, tells nobody)
NX2_GUEST_WRITE(KernelMessage) ///< An IPC message buffer (named exception)
NX2_GUEST_WRITE(KernelSetup)   ///< Kernel structures in pages no game has
NX2_GUEST_WRITE(ServiceMemory) ///< Shared memory a service keeps for the game (named exception)
NX2_GUEST_WRITE(Span)          ///< A GuestMemory span: in place its scope tells (GuestMemoryScoped)
NX2_GUEST_WRITE(Window)        ///< Memory imported for the GPU (direct windows): its writes tell as GPU writes
NX2_GUEST_WRITE(Test)          ///< The gate's self-tests and checks by a switch
#undef NX2_GUEST_WRITE
} // namespace GuestBytes

} // namespace Common
