// SPDX-FileCopyrightText: Copyright 2026 MacGlantine Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <cstring>
#include <optional>
#include <span>
#include <vector>

#include "common/common_types.h"

namespace Service::Sockets {

/// One message in the buffer of SendMMsg or RecvMMsg.
struct GuestMessage {
    std::span<u8> name;
    std::vector<std::span<u8>> parts; ///< Its data
    std::span<u8> control;
    std::span<u8> flags;  ///< A u32, as is the next
    std::span<u8> length; ///< Of the data sent or received
};

/// Takes the messages from the buffer in which nn::socket hands them to SendMMsg and RecvMMsg (after Lichii 3e8f0c0efa;
/// compared with nn::socket::detail::SendMMsg and RecvMMsg of SDK 18265daea210). A byte nobody reads, then for each message:
/// u32 name size, name, u32 number of parts, for each part u64 size and data, u32 control size, control data, u32 flags,
/// u32 length.
class GuestMessages {
public:
    explicit GuestMessages(std::span<u8> buffer) : rest{buffer} {
        (void)Take(1);
    }

    /// The next message, or nothing if the buffer ends before it does.
    std::optional<GuestMessage> Next() {
        GuestMessage message;
        u32 parts = 0;
        if (!TakeSized<u32>(message.name) || !Read(parts)) {
            return std::nullopt;
        }
        for (u32 i = 0; i < parts; ++i) {
            // Each part takes at least its size from the buffer, so a wrong number ends here soon.
            if (!TakeSized<u64>(message.parts.emplace_back())) {
                return std::nullopt;
            }
        }
        const bool whole = TakeSized<u32>(message.control) && TakeInto(message.flags, sizeof(u32)) &&
                           TakeInto(message.length, sizeof(u32));
        return whole ? std::optional{std::move(message)} : std::nullopt;
    }

private:
    std::optional<std::span<u8>> Take(u64 size) {
        if (size > rest.size()) {
            rest = {};
            return std::nullopt;
        }
        const auto taken = rest.first(static_cast<size_t>(size));
        rest = rest.subspan(static_cast<size_t>(size));
        return taken;
    }

    bool TakeInto(std::span<u8>& field, u64 size) {
        const auto taken = Take(size);
        field = taken.value_or(std::span<u8>{});
        return taken.has_value();
    }

    template <typename T>
    bool Read(T& value) {
        const auto taken = Take(sizeof(T));
        if (taken) {
            std::memcpy(&value, taken->data(), sizeof(T));
        }
        return taken.has_value();
    }

    template <typename Size>
    bool TakeSized(std::span<u8>& field) {
        Size size{};
        return Read(size) && TakeInto(field, size);
    }

    std::span<u8> rest;
};

/// Writes the answer of RecvMMsg, in the same form.
class GuestMessageWriter {
public:
    void Add(std::span<const u8> name, const GuestMessage& message, u32 length) {
        PutSized<u32>(name);
        Put(static_cast<u32>(message.parts.size()));
        for (const auto part : message.parts) {
            PutSized<u64>(part);
        }
        Put(u32{}); // no control data
        Put(u32{}); // no flags
        Put(length);
    }

    [[nodiscard]] const std::vector<u8>& Bytes() const {
        return bytes;
    }

private:
    template <typename T>
    void Put(T value) {
        const u8* const begin = reinterpret_cast<const u8*>(&value);
        bytes.insert(bytes.end(), begin, begin + sizeof(T));
    }

    template <typename Size>
    void PutSized(std::span<const u8> field) {
        Put(static_cast<Size>(field.size()));
        bytes.insert(bytes.end(), field.begin(), field.end());
    }

    std::vector<u8> bytes = std::vector<u8>(1);
};

} // namespace Service::Sockets
