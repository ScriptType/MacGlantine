// SPDX-FileCopyrightText: Copyright 2025 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: 2021 yuzu Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <thread>

#include "common/logging.h"
#include "common/nx2_frame_timeline.h"
#include "video_core/host1x/syncpoint_manager.h"
#include "video_core/nx2.h"

namespace Tegra {

namespace Host1x {

namespace {

// Raises a mirrored value to `value` (in 32-bit wrapping order). Two increments of a syncpoint,
// or an increment and a refresh, can store out of order; the guest must never see it go back.
bool RaiseMirror(u64& slot, u32 value) {
    std::atomic_ref<u64> mirrored{slot};
    u64 current = mirrored.load(std::memory_order_relaxed);
    while (static_cast<s32>(value - static_cast<u32>(current)) > 0) {
        if (mirrored.compare_exchange_weak(current, value, std::memory_order_release,
                                           std::memory_order_relaxed)) {
            return true;
        }
    }
    return false;
}

} // Anonymous namespace

SyncpointManager::ActionHandle SyncpointManager::RegisterAction(
    std::atomic<u32>& syncpoint, std::list<RegisteredAction>& action_storage, u32 expected_value,
    std::function<void()>&& action, bool completed) {
    if (syncpoint.load(std::memory_order_acquire) >= expected_value) {
        action();
        return {};
    }

    {
        std::scoped_lock lk(guard);
        if (syncpoint.load(std::memory_order_relaxed) < expected_value) {
            auto it = action_storage.begin();
            while (it != action_storage.end()) {
                if (it->expected_value >= expected_value) {
                    break;
                }
                ++it;
            }
            const ActionHandle id = next_action_id++;
            action_storage.emplace(it, expected_value, id, std::move(action));
            return id;
        }
    }
    ReadyBatch batch;
    batch.actions.emplace_back(expected_value, ActionHandle{}, std::move(action));
    std::unique_lock lk(guard);
    auto& queue = completed ? completed_batches : batches;
    queue.push_back(&batch);
    RunInOrder(batch, lk, queue);
    return {};
}

void SyncpointManager::DeregisterAction(std::list<RegisteredAction>& action_storage,
                                        ActionHandle handle) {
    if (handle == ActionHandle{}) {
        return;
    }
    std::unique_lock lk(guard);

    // Found by id, not by list node: the node of an action that already ran is gone, and its
    // address may belong to a newer action by now.
    for (auto it = action_storage.begin(); it != action_storage.end(); it++) {
        if (it->id == handle) {
            action_storage.erase(it);
            return;
        }
    }
    // An increment may have taken the action out to run it. Not started yet: drop it. Running:
    // wait for it, so it never runs after this returns (as when actions ran under the lock). An
    // action must not deregister itself.
    for (auto* const queue : {&batches, &completed_batches}) {
        for (ReadyBatch* const batch : *queue) {
            for (auto it = batch->actions.begin(); it != batch->actions.end(); it++) {
                if (it->id != handle) {
                    continue;
                }
                if (!batch->has_running || batch->running != it) {
                    batch->actions.erase(it);
                    return;
                }
                action_done_cv.wait(lk, [&] {
                    return std::ranges::none_of(*queue, [&](const ReadyBatch* other) {
                        return other->has_running && other->running->id == handle;
                    });
                });
                return;
            }
        }
    }
}

void SyncpointManager::DeregisterGuestAction(u32 syncpoint_id, ActionHandle handle) {
    DeregisterAction(guest_action_storage[syncpoint_id], handle);
}

void SyncpointManager::DeregisterCompletedAction(u32 syncpoint_id, ActionHandle handle) {
    DeregisterAction(completed_action_storage[syncpoint_id], handle);
}

void SyncpointManager::DeregisterHostAction(u32 syncpoint_id, ActionHandle handle) {
    DeregisterAction(host_action_storage[syncpoint_id], handle);
}

bool SyncpointManager::InTable(u32 syncpoint_id, const char* what) {
    if (syncpoint_id < NUM_MAX_SYNCPOINTS) [[likely]] {
        return true;
    }
    // Ids from command lists (Host1x IncSyncpt takes 8 bits, Control waits a whole word): past
    // the table they would index the value, kind and action arrays out of bounds.
    LOG_ERROR(HW_GPU, "{} of syncpoint {} past the table, ignored", what, syncpoint_id);
    return false;
}

void SyncpointManager::IncrementGuest(u32 syncpoint_id, bool fence_backed) {
    if (!InTable(syncpoint_id, "Guest increment")) [[unlikely]] {
        return;
    }
    // Stamped before the increment runs the actions it wakes.
    Common::FrameTimeline::Record(Common::FrameTimeline::Ev::SyncptGuest, syncpoint_id,
                                  syncpoints_guest[syncpoint_id].load(std::memory_order_relaxed) + 1);
    // Logged once, by the increment that adds the second kind.
    const u8 kind = fence_backed ? 1 : 2;
    if ((increment_kinds[syncpoint_id].load(std::memory_order_relaxed) & kind) == 0) {
        const u8 seen = increment_kinds[syncpoint_id].fetch_or(kind, std::memory_order_relaxed);
        if ((seen & kind) == 0 && (seen | kind) == 3) {
            LOG_WARNING(HW_GPU, "Syncpoint {} gets fence-backed and immediate increments: its "
                        "completed value may run ahead of fence-backed work", syncpoint_id);
        }
    }
    Increment(syncpoint_id, true, !fence_backed);
}

void SyncpointManager::IncrementHost(u32 syncpoint_id, bool fence_backed) {
    if (!InTable(syncpoint_id, "Host increment")) [[unlikely]] {
        return;
    }
    // Stamped before the increment runs the actions it wakes.
    Common::FrameTimeline::Record(Common::FrameTimeline::Ev::SyncptHost, syncpoint_id,
                                  syncpoints_host[syncpoint_id].load(std::memory_order_relaxed) + 1);
    Increment(syncpoint_id, false, fence_backed);
}

void SyncpointManager::WaitGuest(u32 syncpoint_id, u32 expected_value) {
    if (!InTable(syncpoint_id, "Guest wait")) [[unlikely]] {
        return;
    }
    Wait(syncpoints_guest[syncpoint_id], wait_guest_cv, expected_value);
}

void SyncpointManager::WaitHost(u32 syncpoint_id, u32 expected_value) {
    if (!InTable(syncpoint_id, "Host wait")) [[unlikely]] {
        return;
    }
    Wait(syncpoints_host[syncpoint_id], wait_host_cv, expected_value);
}

bool SyncpointManager::AttachGuestMirror(u64* values, u32 count) {
    std::scoped_lock lk{guest_mirror_mutex};
    // A free slot: no completion still stores through it (DetachGuestMirror drained them), so
    // none reads the count written here with an old pointer.
    const auto slot = std::ranges::find_if(guest_mirrors, [](const GuestMirror& mirror) {
        return mirror.values.load(std::memory_order_relaxed) == nullptr;
    });
    if (slot == guest_mirrors.end()) {
        return false;
    }
    count = (std::min)(count, static_cast<u32>(NUM_MAX_SYNCPOINTS));
    // Overwrite whatever the page held; from the publish on, increments store too. One between
    // the fill and the publish missed the mirror, but the refresh sees it: its completion
    // (seq_cst) either precedes the fence, or its load of the mirror comes after the fence and
    // sees it.
    guest_store(values, count * sizeof(u64), [&] {
        for (u32 id = 0; id < count; ++id) {
            std::atomic_ref<u64>{values[id]}.store(GetCompletedGuestSyncpointValue(id),
                                                   std::memory_order_relaxed);
        }
    });
    slot->count.store(count, std::memory_order_relaxed);
    slot->values.store(values, std::memory_order_seq_cst);
    std::atomic_thread_fence(std::memory_order_seq_cst);
    RefreshGuestMirror(values, count);
    return true;
}

void SyncpointManager::DetachGuestMirror(const u64* values) {
    std::scoped_lock lk{guest_mirror_mutex};
    for (GuestMirror& mirror : guest_mirrors) {
        if (mirror.values.load(std::memory_order_relaxed) != values) {
            continue;
        }
        mirror.values.store(nullptr, std::memory_order_seq_cst);
        // A completion counts itself before it loads the mirrors (both seq_cst): one that still
        // saw `values` is counted here, so this waits for its store. Completions never take
        // guest_mirror_mutex, so this wait ends.
        while (guest_mirror_stores.load(std::memory_order_seq_cst) != 0) {
            std::this_thread::yield();
        }
        return;
    }
}

bool SyncpointManager::RefreshGuestMirror(u64* values, u32 count) const {
    count = (std::min)(count, static_cast<u32>(NUM_MAX_SYNCPOINTS));
    bool changed = false;
    for (u32 id = 0; id < count; ++id) {
        changed |= StoreMirror(values[id], GetCompletedGuestSyncpointValue(id));
    }
    return changed;
}

bool SyncpointManager::StoreMirror(u64& slot, u32 value) const {
    const u64 current = std::atomic_ref<u64>{slot}.load(std::memory_order_relaxed);
    if (static_cast<s32>(value - static_cast<u32>(current)) <= 0) {
        return false;
    }
    bool changed = false;
    guest_store(&slot, sizeof(slot), [&] { changed = RaiseMirror(slot, value); });
    return changed;
}

void SyncpointManager::Increment(u32 syncpoint_id, bool guest, bool completes) {
    auto& syncpoint = guest ? syncpoints_guest[syncpoint_id] : syncpoints_host[syncpoint_id];
    auto& wait_cv = guest ? wait_guest_cv : wait_host_cv;
    auto& action_storage =
        guest ? guest_action_storage[syncpoint_id] : host_action_storage[syncpoint_id];
    auto new_value{syncpoint.fetch_add(1, std::memory_order_acq_rel) + 1};
    u32 completed{};
    if (completes) {
        // The guest reads completed values from its page: a fence-backed increment shows there
        // once its fence is released, i.e. every guest-observable effect of the work before it
        // is done (the guest may free or reuse what that work used; see SignalSyncPoint for
        // stubbed fences), any other at once. Lock-free: the GPU and fencing threads complete
        // increments while vCPU threads run. seq_cst for AttachGuestMirror (the same instruction
        // as acq_rel on arm64).
        completed = syncpoints_completed[syncpoint_id].fetch_add(1, std::memory_order_seq_cst) + 1;
        guest_mirror_stores.fetch_add(1, std::memory_order_seq_cst);
        for (GuestMirror& mirror : guest_mirrors) {
            if (u64* const values = mirror.values.load(std::memory_order_seq_cst);
                values && syncpoint_id < mirror.count.load(std::memory_order_relaxed)) {
                StoreMirror(values[syncpoint_id], completed);
            }
        }
        guest_mirror_stores.fetch_sub(1, std::memory_order_release);
    }
    if (guest) {
        // GPU channels acquire on guest values through the syncpoint shim (MemoryManager::Read):
        // in command order, the record-time value is the one they need.
        Tegra::Nx2SemaphoreWaiters::Get().Wake();
    }

    ReadyBatch batch;
    std::unique_lock lk(guard);
    // Before any action runs: waiters need only the value.
    wait_cv.notify_all();
    // Splicing keeps the handles valid, so a deregister still finds them in the batch.
    const auto take = [](ReadyBatch& into, std::list<RegisteredAction>& storage, u32 value) {
        auto it = storage.begin();
        while (it != storage.end() && it->expected_value <= value) {
            ++it;
        }
        into.actions.splice(into.actions.end(), storage, storage.begin(), it);
        return !into.actions.empty();
    };
    // Queued now: the batch keeps its place among the others, as before completed actions.
    const bool queued = take(batch, action_storage, new_value);
    if (queued) {
        batches.push_back(&batch);
    }
    if (completes) {
        // On their own queue, before waiting for this batch's turn: never behind a batch blocked
        // in present.
        ReadyBatch completed_batch;
        if (take(completed_batch, completed_action_storage[syncpoint_id], completed)) {
            completed_batches.push_back(&completed_batch);
            RunInOrder(completed_batch, lk, completed_batches);
        }
    }
    if (queued) {
        RunInOrder(batch, lk, batches);
    }
}

void SyncpointManager::RunInOrder(ReadyBatch& batch, std::unique_lock<std::mutex>& lk,
                                  std::deque<ReadyBatch*>& queue) {
    // Behind the batches taken out before this one (the caller queued it), then run without
    // `guard`: register, deregister, waits and other increments go on while an action blocks.
    action_done_cv.wait(lk, [&] { return queue.front() == &batch; });
    while (!batch.actions.empty()) {
        batch.running = batch.actions.begin();
        batch.has_running = true;
        lk.unlock();
        batch.running->action();
        lk.lock();
        batch.actions.erase(batch.running);
        batch.has_running = false;
        action_done_cv.notify_all();
    }
    queue.pop_front();
    action_done_cv.notify_all();
}

void SyncpointManager::Wait(std::atomic<u32>& syncpoint, std::condition_variable& wait_cv,
                            u32 expected_value) {
    const auto pred = [&]() { return syncpoint.load(std::memory_order_acquire) >= expected_value; };
    if (pred()) {
        return;
    }

    std::unique_lock lk(guard);
    wait_cv.wait(lk, pred);
}

} // namespace Host1x

} // namespace Tegra
