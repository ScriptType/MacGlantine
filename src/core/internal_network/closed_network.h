// SPDX-FileCopyrightText: Copyright 2026 MacGlantine Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <array>
#include <atomic>
#include <charconv>
#include <optional>
#include <string>
#include <string_view>

#include "common/common_types.h"
#include "common/socket_types.h"
#include "core/constants.h"

/// A network that exists only inside this process, for a game whose servers are gone: the console says it is online, also in
/// flight mode and without a connection of the Mac, but its sockets reach loopback only and no name is ever looked up on the
/// host. The servers the game asks for get addresses of their own from a range kept for documentation (RFC 5737), so a
/// connection to one names the server, and never meets a program that happens to listen on this Mac.
/// (Idea: upstream core/internal_network/local_redirect, which sends such names to a server the user runs.)
namespace Network::ClosedNetwork {

struct Server {
    std::string_view domain; ///< This name and all below it
    IPv4Address address;
};

/// The Duskbloods Network Test: the publisher's service, and Nintendo's NPLN (accounts, sessions, matchmaking).
inline constexpr std::array<Server, 2> Servers{{
    {"fromsoftware-game.net", {192, 0, 2, 1}},
    {"npln.srv.nintendo.net", {192, 0, 2, 2}},
}};

/// Of all its servers.
inline constexpr u16 Port = 443;

/// The one address the console has in it, and the only one its sockets can be bound to.
inline constexpr IPv4Address ConsoleAddress{127, 0, 0, 1};

namespace Detail {
inline std::atomic<bool> active{};
}

/// Whether a program runs in one.
inline constexpr bool IsFor(u64 program_id) {
    return program_id == Core::Constants::DUSKBLOODS_NETWORK_TEST;
}

/// Decided once for each application, by the core (System::EnterClosedNetwork) before the application runs, and undone after
/// the services are gone. An applet that runs in between changes nothing.
inline void Enter(u64 program_id) {
    Detail::active.store(IsFor(program_id), std::memory_order_release);
}
inline void Leave() {
    Detail::active.store(false, std::memory_order_release);
}

/// Whether the application is in it.
inline bool Active() {
    return Detail::active.load(std::memory_order_acquire);
}

/// The server at an address.
inline const Server* ServerAt(const IPv4Address& address) {
    for (const Server& server : Servers) {
        if (server.address == address) {
            return &server;
        }
    }
    return nullptr;
}

/// The address of a name in this network: a server's, or the one a dotted number or "localhost" already is.
inline std::optional<IPv4Address> Resolve(std::string_view host) {
    std::string name{host};
    for (char& c : name) {
        c = c >= 'A' && c <= 'Z' ? static_cast<char>(c - 'A' + 'a') : c;
    }
    if (name.ends_with('.')) {
        name.pop_back();
    }
    if (name == "localhost") {
        return IPv4Address{127, 0, 0, 1};
    }
    for (const Server& server : Servers) {
        if (name == server.domain ||
            (name.size() > server.domain.size() && name.ends_with(server.domain) &&
             name[name.size() - server.domain.size() - 1] == '.')) {
            return server.address;
        }
    }
    IPv4Address address{};
    const char* at = name.data();
    const char* const end = at + name.size();
    for (size_t i = 0; i < address.size(); ++i) {
        const auto [next, error] = std::from_chars(at, end, address[i]);
        const bool last = i + 1 == address.size();
        if (error != std::errc{} || (last ? next != end : next == end || *next != '.')) {
            return std::nullopt;
        }
        at = next + 1;
    }
    return address;
}

} // namespace Network::ClosedNetwork
