// SPDX-FileCopyrightText: Copyright 2026 MacGlantine Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <string>
#include <string_view>

#include "common/common_types.h"

// What the servers of a closed network (closed_network_host.h) say. They keep nothing: who asks is read from what the game
// sends along, the account's ID token at first and then the session cookie. So the same user is the same player at every start.
namespace Network::ClosedNetwork {

/// The ID token of an account, as the account service hands it out: a JWT without a signature that names the account.
std::string MakeIdToken(u64 account_id);

enum class Outcome {
    Answered,
    Empty, ///< Success without content, to a question we do not know
    Refused,
};

struct NplnAnswer {
    u32 grpc_status{};
    std::string message; ///< Protobuf
    bool stays_open{};   ///< A stream of the server: more could follow, until the client ends it
    Outcome outcome = Outcome::Answered;
};

/// `path` is "/<service>/<method>", `message` the protobuf message of the request.
NplnAnswer AnswerNpln(std::string_view path, std::string_view message);

struct PublisherRequest {
    std::string method;
    std::string path;
    std::string host;
    std::string cookie;
    std::string body;
};

struct PublisherAnswer {
    u32 status = 200;
    std::string body;   ///< JSON
    std::string cookie; ///< To set, or empty
    std::string name;   ///< Of the question, for the log
    std::string keys;   ///< The names of the JSON keys in it, for the log
    bool has_session{}; ///< Whether it came with our cookie
    Outcome outcome = Outcome::Answered;
};

PublisherAnswer AnswerPublisher(const PublisherRequest& request);

} // namespace Network::ClosedNetwork
