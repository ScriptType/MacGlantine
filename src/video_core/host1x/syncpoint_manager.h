// SPDX-FileCopyrightText: 2021 yuzu Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <array>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <functional>
#include <list>
#include <mutex>

#include "common/common_types.h"

namespace Tegra {

namespace Host1x {

class SyncpointManager {
public:
    static constexpr size_t NUM_MAX_SYNCPOINTS = 192;

    u32 GetGuestSyncpointValue(u32 id) const {
        return syncpoints_guest[id].load(std::memory_order_acquire);
    }

    u32 GetHostSyncpointValue(u32 id) const {
        return syncpoints_host[id].load(std::memory_order_acquire);
    }

    /// The guest increments whose work is done: a fence-backed one counts once its fence is
    /// released (IncrementHost; see FenceManager::SignalSyncPoint), any other at once. What the
    /// guest-visible page shows.
    u32 GetCompletedGuestSyncpointValue(u32 id) const {
        return syncpoints_completed[id].load(std::memory_order_acquire);
    }

    /// Identifies a registered action for its deregistration: unique for the manager's lifetime,
    /// so a handle whose action already ran (and whose list node is gone or reused) never matches
    /// a later one. 0: no action is registered (it ran at registration).
    using ActionHandle = u64;

    struct RegisteredAction {
        explicit RegisteredAction(u32 expected_value_, ActionHandle id_,
                                  std::function<void()>&& action_)
            : expected_value{expected_value_}, id{id_}, action{std::move(action_)} {}
        u32 expected_value;
        ActionHandle id;
        std::function<void()> action;
    };

    template <typename Func>
    ActionHandle RegisterGuestAction(u32 syncpoint_id, u32 expected_value, Func&& action) {
        return RegisterAction(syncpoints_guest[syncpoint_id], guest_action_storage[syncpoint_id],
                              expected_value, std::move(action));
    }

    template <typename Func>
    ActionHandle RegisterHostAction(u32 syncpoint_id, u32 expected_value, Func&& action) {
        return RegisterAction(syncpoints_host[syncpoint_id], host_action_storage[syncpoint_id],
                              expected_value, std::move(action));
    }

    /// Runs `action` once the completed guest value (GetCompletedGuestSyncpointValue) reaches
    /// expected_value: for what the guest is told, like the values on its page.
    template <typename Func>
    ActionHandle RegisterCompletedAction(u32 syncpoint_id, u32 expected_value, Func&& action) {
        return RegisterAction(syncpoints_completed[syncpoint_id],
                              completed_action_storage[syncpoint_id], expected_value,
                              std::move(action), true);
    }

    /// Deregistering a handle whose action already ran, or 0, does nothing; one whose action is
    /// running on another thread returns once it has finished.
    void DeregisterGuestAction(u32 syncpoint_id, ActionHandle handle);

    void DeregisterCompletedAction(u32 syncpoint_id, ActionHandle handle);

    void DeregisterHostAction(u32 syncpoint_id, ActionHandle handle);

    /// fence_backed: the matching IncrementHost(id, true) runs when its fence is released
    /// (FenceManager::SignalSyncPoint); the increment completes there.
    void IncrementGuest(u32 syncpoint_id, bool fence_backed = false);

    void IncrementHost(u32 syncpoint_id, bool fence_backed = false);

    void WaitGuest(u32 syncpoint_id, u32 expected_value);

    void WaitHost(u32 syncpoint_id, u32 expected_value);

    bool IsReadyGuest(u32 syncpoint_id, u32 expected_value) const {
        return syncpoints_guest[syncpoint_id].load(std::memory_order_acquire) >= expected_value;
    }

    bool IsReadyHost(u32 syncpoint_id, u32 expected_value) const {
        return syncpoints_host[syncpoint_id].load(std::memory_order_acquire) >= expected_value;
    }

    /// A guest-visible copy of the completed guest values, a u64 per syncpoint (the nx2:gsv
    /// syncpoint page): every completion stores into it, so the guest sees a value when it
    /// completes instead of at the next poll. Up to MaxGuestMirrors at once: false when full.
    bool AttachGuestMirror(u64* values, u32 count);
    /// Stops the stores into `values` (if attached); returns once none is in flight.
    void DetachGuestMirror(const u64* values);
    /// Raises values[0, count) to the completed guest values; true if any changed.
    bool RefreshGuestMirror(u64* values, u32 count) const;

    /// How a store into guest memory by host pointer is made (Host1x: published for the GPU
    /// caches where a device page maps it): runs the store. Set once, before any mirror.
    using GuestStore = std::function<void(void* host, size_t size, const std::function<void()>&)>;
    void SetGuestStore(GuestStore store) {
        guest_store = std::move(store);
    }

private:
    /// False (logged) for an id past the table.
    static bool InTable(u32 syncpoint_id, const char* what);

    void Increment(u32 syncpoint_id, bool guest, bool completes);

    /// completed: a completed action, run in completed_batches.
    ActionHandle RegisterAction(std::atomic<u32>& syncpoint,
                                std::list<RegisteredAction>& action_storage, u32 expected_value,
                                std::function<void()>&& action, bool completed = false);

    void DeregisterAction(std::list<RegisteredAction>& action_storage, ActionHandle handle);

    void Wait(std::atomic<u32>& syncpoint, std::condition_variable& wait_cv, u32 expected_value);

    /// Actions an increment (or a register that found its value reached) took out of their
    /// storage, run after `guard` is released.
    struct ReadyBatch {
        std::list<RegisteredAction> actions;
        std::list<RegisteredAction>::iterator running{}; ///< Valid while has_running
        bool has_running{};
    };

    /// Runs the batch (already pushed onto `queue`) once every earlier batch of `queue` has
    /// finished. `lk` holds `guard`.
    void RunInOrder(ReadyBatch& batch, std::unique_lock<std::mutex>& lk,
                    std::deque<ReadyBatch*>& queue);

    /// Raises a mirrored value (RaiseMirror) through guest_store; true if it changed.
    bool StoreMirror(u64& slot, u32 value) const;

    GuestStore guest_store = [](void*, size_t, const std::function<void()>& store) { store(); };
    static constexpr size_t MaxGuestMirrors = 4;
    struct GuestMirror {
        std::atomic<u64*> values{};
        std::atomic<u32> count{};
    };
    std::array<GuestMirror, MaxGuestMirrors> guest_mirrors{};
    std::mutex guest_mirror_mutex; ///< Attach and detach (never taken by an increment)
    std::atomic<u32> guest_mirror_stores{}; ///< Completions between loading mirrors and storing

    std::array<std::atomic<u32>, NUM_MAX_SYNCPOINTS> syncpoints_guest{};
    std::array<std::atomic<u32>, NUM_MAX_SYNCPOINTS> syncpoints_completed{};
    std::array<std::atomic<u32>, NUM_MAX_SYNCPOINTS> syncpoints_host{};
    /// Bit 0: fence-backed guest increments seen, bit 1: immediate ones (the completed count
    /// assumes a syncpoint gets only one kind; logged once if not).
    std::array<std::atomic<u8>, NUM_MAX_SYNCPOINTS> increment_kinds{};

    ActionHandle next_action_id{1}; ///< Under guard

    std::array<std::list<RegisteredAction>, NUM_MAX_SYNCPOINTS> guest_action_storage;
    std::array<std::list<RegisteredAction>, NUM_MAX_SYNCPOINTS> host_action_storage;
    std::array<std::list<RegisteredAction>, NUM_MAX_SYNCPOINTS> completed_action_storage;

    /// Guards the action lists, the batches and the waits. Never held while an action runs: an
    /// action (Composite) can block in present for a frame.
    std::mutex guard;
    std::condition_variable wait_guest_cv;
    std::condition_variable wait_host_cv;
    std::condition_variable action_done_cv; ///< An action finished or a batch left the queue
    /// Batches not finished yet, in the order they were taken out (under guard). Only the front
    /// one runs, so actions run one at a time and in order, as when they ran under `guard` (two
    /// composites must not run at once, nor frames present out of order).
    std::deque<ReadyBatch*> batches;
    /// Completed actions (nx2:syncpt slot events): their own queue, so they never wait behind a
    /// guest or host batch blocked in present. They do not block, and their order relative to
    /// those batches does not matter.
    std::deque<ReadyBatch*> completed_batches;
};

} // namespace Host1x

} // namespace Tegra
