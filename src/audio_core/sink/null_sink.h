// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2018 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <algorithm>
#include <chrono>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "audio_core/common/common.h"
#include "audio_core/sink/sink.h"
#include "audio_core/sink/sink_stream.h"
#include "common/polyfill_thread.h"
#include "common/sound_hold.h"
#include "common/thread.h"

namespace Core {
class System;
} // namespace Core

namespace AudioCore::Sink {
class NullSinkStreamImpl final : public SinkStream {
public:
    explicit NullSinkStreamImpl(Core::System& system_, StreamType type_)
        : SinkStream{system_, type_} {
        if (type == StreamType::Render || type == StreamType::Out) {
            consumer = std::jthread([this](std::stop_token stop_token) { Consume(stop_token); });
        }
    }
    ~NullSinkStreamImpl() override {}
    bool TryAppendOutputBlock(SinkBuffer& buffer, std::span<s16> samples) override {
        return type == StreamType::Sysmix && buffer.frames == TargetSampleCount &&
               buffer.frames_played == 0 &&
               !buffer.consumed && !Common::SoundHold::Held() &&
               (samples.size() == TargetSampleCount * 2 || samples.size() == TargetSampleCount * 6);
    }
    /// Preserve guest PCM pacing without host callbacks: one block per 5 ms pump.
    u32 SysmixQueueLimit() const override {
        return 1;
    }
    bool IsReady() const override {
        return true;
    }
    // As a device's: the base Start/Stop do nothing, so `paused` stayed true, WaitFreeSpace never
    // waited and the queued blocks filled the queue until appending blocked the DSP for good.
    void Start(bool = false) override {
        paused = false;
    }
    void Stop() override {
        SignalPause();
        // As a device's stop, which returns once its callback is done: callers clear the queue
        // right after, and a block the consumer is still playing must not race that.
        std::scoped_lock lk{consume_mutex};
    }
    std::vector<s16> ReleaseBuffer(u64) override {
        return {};
    }

private:
    /// Plays queued output in real time and discards it, as a device's callback would. Without
    /// it the audio renderer, which waits only for free queue space, runs unthrottled (silent
    /// runs then measured a free-running renderer and audio service, not the game's workload).
    void Consume(std::stop_token stop_token) {
        Common::SetCurrentThreadName("NullSinkStream");
        constexpr std::chrono::microseconds period{TargetSampleCount * 1'000'000ULL /
                                                   TargetSampleRate};
        std::vector<s16> discarded(TargetSampleCount * GetDeviceChannels());
        auto next = std::chrono::steady_clock::now();
        while (!stop_token.stop_requested()) {
            next += period;
            std::this_thread::sleep_until(next);
            if (std::scoped_lock lk{consume_mutex}; !paused) {
                ProcessAudioOutAndRender(discarded, TargetSampleCount);
            }
            // Make up for late wake-ups, but after a host stall skip all but 20 blocks of it.
            next = (std::max)(next, std::chrono::steady_clock::now() - 20 * period);
        }
    }

    std::mutex consume_mutex; ///< Held while the consumer plays a block (Stop waits for it)
    std::jthread consumer;
};

/**
 * A sink for when no audio out is wanted: output streams are played in real time into nothing.
 */
class NullSink final : public Sink {
public:
    explicit NullSink(std::string_view) {}
    ~NullSink() override = default;

    SinkStream* AcquireSinkStream(Core::System& system, u32 system_channels_, const std::string&,
                                  StreamType type) override {
        // One per caller, as the other sinks: each renderer session and audout has its own queue
        // and pause state.
        SinkStreamPtr& stream =
            sink_streams.emplace_back(std::make_unique<NullSinkStreamImpl>(system, type));
        stream->SetSystemChannels(system_channels_);
        stream->SetDeviceVolume(device_volume);
        return stream.get();
    }

    void CloseStream(SinkStream* stream) override {
        std::erase_if(sink_streams, [stream](const SinkStreamPtr& s) { return s.get() == stream; });
    }
    void CloseStreams() override {
        sink_streams.clear();
    }
    f32 GetDeviceVolume() const override {
        return device_volume;
    }
    void SetDeviceVolume(f32 volume) override {
        device_volume = volume;
        for (auto& stream : sink_streams) {
            stream->SetDeviceVolume(volume);
        }
    }
    void SetSystemVolume(f32 volume) override {}

private:
    std::vector<SinkStreamPtr> sink_streams{};
};

} // namespace AudioCore::Sink
