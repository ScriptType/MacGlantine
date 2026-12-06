// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2022 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <vector>

#include "audio_core/audio_manager.h"
#include "common/thread.h"
#include "core/core.h"

namespace AudioCore {

struct AudioManager::Callbacks {
    /// Guards `table` and `next_token`; never held while calling a callback.
    std::mutex table_mutex;
    /// Held by the manager thread while it calls callbacks, so unregistering can wait for them.
    std::mutex running;
    std::array<std::map<u64, BufferEventFunc>, 3> table;
    u64 next_token{};
};

AudioManager::Registration::Registration(std::shared_ptr<Callbacks> callbacks_, size_t index_,
                                         u64 token_)
    : callbacks{std::move(callbacks_)}, index{index_}, token{token_} {}

AudioManager::Registration::~Registration() {
    {
        std::scoped_lock l{callbacks->table_mutex};
        callbacks->table[index].erase(token);
    }
    // A call already copied out of the table may still run: wait for it.
    std::scoped_lock l{callbacks->running};
}

AudioManager::AudioManager() : callbacks{std::make_shared<Callbacks>()} {
    thread = std::jthread([this](std::stop_token stop_token) {
        Common::SetCurrentThreadName("AudioManager");
        std::unique_lock l{events.GetAudioEventLock()};
        events.ClearEvents();
        std::vector<BufferEventFunc> due;
        while (!stop_token.stop_requested()) {
            const auto timed_out{events.Wait(l, std::chrono::seconds(2))};
            if (events.CheckAudioEventSet(Event::Type::Max)) {
                break;
            }
            std::scoped_lock running{callbacks->running};
            for (size_t i = 0; i < callbacks->table.size(); i++) {
                const auto event_type = Event::Type(i);
                if (events.CheckAudioEventSet(event_type) || timed_out) {
                    due.clear();
                    {
                        std::scoped_lock table{callbacks->table_mutex};
                        for (const auto& [token, func] : callbacks->table[i]) {
                            due.push_back(func);
                        }
                    }
                    for (const auto& func : due) {
                        func();
                    }
                }
                events.SetAudioEvent(event_type, false);
            }
        }
    });
}

void AudioManager::Shutdown() {
    events.SetAudioEvent(Event::Type::Max, true);
    if (thread.joinable()) {
        thread.request_stop();
        thread.join();
    }
}

std::unique_ptr<AudioManager::Registration> AudioManager::SetManager(const Event::Type type,
                                                                     BufferEventFunc buffer_func) {
    if (!thread.joinable()) {
        return nullptr;
    }
    const auto index{events.GetManagerIndex(type)};
    u64 token;
    {
        std::scoped_lock l{callbacks->table_mutex};
        token = ++callbacks->next_token;
        callbacks->table[index].emplace(token, std::move(buffer_func));
    }
    needs_update = true;
    events.SetAudioEvent(type, true);
    return std::make_unique<Registration>(callbacks, index, token);
}

void AudioManager::SetEvent(const Event::Type type, const bool signalled) {
    events.SetAudioEvent(type, signalled);
}

} // namespace AudioCore
