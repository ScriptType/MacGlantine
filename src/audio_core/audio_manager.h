// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2022 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <array>
#include <atomic>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <thread>

#include "common/common_types.h"
#include "common/polyfill_thread.h"

#include "audio_core/audio_event.h"

namespace AudioCore {

/**
 * The AudioManager's main purpose is to wait for buffer events for the audio in and out managers,
 * and call an associated callback to release buffers.
 *
 * Execution pattern is:
 *     Buffers appended ->
 *     Buffers queued and played by the backend stream ->
 *     When consumed, set the corresponding manager event and signal the audio manager ->
 *     Consumed buffers are released, game is signalled ->
 *     Game appends more buffers.
 *
 * This is only used by audio in and audio out.
 */
class AudioManager {
    using BufferEventFunc = std::function<void()>;
    struct Callbacks;

public:
    /**
     * A manager's registered callback. Destroying it unregisters the callback and waits for a call
     * to it in progress. It shares the callback table with the AudioManager, so a manager destroyed
     * after the audio core (sessions close after shutdown) never touches the audio core.
     */
    class Registration {
    public:
        Registration(std::shared_ptr<Callbacks> callbacks, size_t index, u64 token);
        ~Registration();
        Registration(const Registration&) = delete;
        Registration& operator=(const Registration&) = delete;

    private:
        std::shared_ptr<Callbacks> callbacks;
        size_t index;
        u64 token;
    };

    explicit AudioManager();

    /**
     * Shutdown the audio manager.
     */
    void Shutdown();

    /**
     * Register an in or out manager, keeping a function to be called when its event is signalled.
     * Several managers of one type can be registered (Switch 2 hands out an audio out manager per
     * request); each gets called. The callback stays registered until the returned object is gone.
     *
     * @param type        - AudioInManager or AudioOutManager.
     * @param buffer_func - Function to be called on signal.
     * @return The registration, or nullptr once the manager thread has stopped.
     */
    std::unique_ptr<Registration> SetManager(Event::Type type, BufferEventFunc buffer_func);

    /**
     * Set an event to signalled, and signal the thread.
     *
     * @param type      - Manager type to set.
     * @param signalled - Set the event to true or false?
     */
    void SetEvent(Event::Type type, bool signalled);

private:
    /// Unused
    bool needs_update{};
    /// Events to be set and signalled
    Event events{};
    /// Callbacks for each manager type, shared with their registrations
    std::shared_ptr<Callbacks> callbacks;
    /// Main thread for waiting and callbacks
    std::jthread thread;
};

} // namespace AudioCore
