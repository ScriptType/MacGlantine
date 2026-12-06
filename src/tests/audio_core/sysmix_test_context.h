// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "audio_core/sink/sink.h"
#include "audio_core/sink/sink_stream.h"
#include "common/settings.h"
#include "tests/core/guest_test_context.h"

namespace SysmixTests {

// A host sink for tests (upstream's sysmix_test_context.h): streams that are ready or not, that
// can fail to start or stop, and that report each admitted block.
class Stream final : public AudioCore::Sink::SinkStream {
public:
    Stream(Core::System& emu_system, AudioCore::Sink::StreamType stream_type, u32 channels,
           bool ready_)
        : SinkStream{emu_system, stream_type}, ready{ready_} {
        device_channels = channels;
    }
    bool IsReady() const override {
        return ready && !failed;
    }
    void Start(bool = false) override {
        if (IsReady() && !fail_start) {
            paused = false;
        }
    }
    void Stop() override {
        SignalPause();
        if (fail_stop) {
            MarkFaulted();
        }
    }
    bool TryAppendOutputBlock(AudioCore::Sink::SinkBuffer& buffer, std::span<s16> samples) override {
        const bool accepted = SinkStream::TryAppendOutputBlock(buffer, samples);
        if (accepted && on_admit) {
            on_admit();
        }
        return accepted;
    }
    bool ready;
    bool fail_start{};
    bool fail_stop{};
    std::function<void()> on_admit;
};

class Sink final : public AudioCore::Sink::Sink {
public:
    AudioCore::Sink::SinkStream* AcquireSinkStream(Core::System& system, u32 channels,
        const std::string&, AudioCore::Sink::StreamType type) override {
        auto stream = std::make_unique<Stream>(system, type, host_channels, ready);
        stream->SetSystemChannels(channels);
        stream->fail_start = fail_start;
        last = stream.get();
        streams.push_back(std::move(stream));
        return last;
    }
    void CloseStream(AudioCore::Sink::SinkStream* stream) override {
        std::erase_if(streams, [stream](const auto& value) { return value.get() == stream; });
        if (last == stream) {
            last = nullptr;
        }
        ++closed;
    }
    void CloseStreams() override {
        streams.clear();
        last = nullptr;
    }
    f32 GetDeviceVolume() const override { return 1.0f; }
    void SetDeviceVolume(f32) override {}
    void SetSystemVolume(f32) override {}
    Stream* last{};
    u32 host_channels{2};
    bool ready{true};
    bool fail_start{};
    u32 closed{};
    std::vector<std::unique_ptr<Stream>> streams;
};

/// The guest context of tests/core/guest_test_context.h with a test sink, full volume and no
/// mute while it lives.
class Context : public Tests::GuestContext {
public:
    Context() {
        Settings::values.volume.SetValue(100);
        Settings::values.audio_muted.SetValue(false);
    }
    ~Context() {
        sink.CloseStreams();
        Settings::values.volume.SetValue(previous_volume);
        Settings::values.audio_muted.SetValue(previous_muted);
    }
    void Unmap(u64 address) {
        process->GetPageTable().GetImpl().entries.GetAndFault(address >> 12).Store(
            false, Common::PageType::Unmapped, 0);
    }

    const u8 previous_volume = Settings::values.volume.GetValue();
    const bool previous_muted = Settings::values.audio_muted.GetValue();
    Sink sink;
};

} // namespace SysmixTests
