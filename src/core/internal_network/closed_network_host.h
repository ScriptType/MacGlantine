// SPDX-FileCopyrightText: Copyright 2026 MacGlantine Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <memory>

#include "core/internal_network/closed_network.h"
#include "core/internal_network/network.h"

namespace Network {
class SocketBase;
}

namespace Network::ClosedNetwork {

/// The servers of a closed network (closed_network.h), inside this process: TLS with our own certificate, HTTP/2 for NPLN,
/// HTTP/1.1 for the publisher. It listens nowhere: a connection is a pair of joined sockets, one end for the guest and one
/// for the one thread here, which sleeps while nothing comes. Lives from before the game's services to after them, so it
/// outlasts every socket of the guest.
///
/// Its log is the ledger: a line for each connection and each request, and a sum for each name at the end. Names of methods,
/// messages and JSON keys are in it, values are not.
class Host {
public:
    Host();
    ~Host();

    /// Connects `socket` to `server`, which was asked for as `address`. From any thread.
    [[nodiscard]] Errno Connect(SocketBase& socket, const Server& server, const SockAddrIn& address);

private:
    class Impl;
    std::unique_ptr<Impl> impl;
};

} // namespace Network::ClosedNetwork
