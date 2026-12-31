// SPDX-FileCopyrightText: Copyright 2026 MacGlantine Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <optional>
#include <vector>

#include "common/common_types.h"

namespace Network::ClosedNetwork {

/// Who the servers of a closed network (closed_network.h) say they are, all as DER.
struct Identity {
    std::vector<u8> authority;   ///< The authority the game is given as a root it trusts
    std::vector<u8> certificate; ///< The servers' certificate, signed by it
    std::vector<u8> key;         ///< The key of that certificate
};

/// Made at the first question and valid for this run only: nothing is stored, the authority's own key is dropped once it
/// has signed, and only the emulated game ever trusts it. Nothing when OpenSSL fails.
const std::optional<Identity>& GetIdentity();

} // namespace Network::ClosedNetwork
