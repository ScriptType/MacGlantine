// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2023 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <map>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "common/common_types.h"

#include "core/hle/result.h"

namespace Network {
class SocketBase;
}

namespace Service::SSL {

constexpr Result ResultNoSocket{ErrorModule::SSLSrv, 103};
constexpr Result ResultInvalidSocket{ErrorModule::SSLSrv, 106};
constexpr Result ResultTimeout{ErrorModule::SSLSrv, 205};
constexpr Result ResultInternalError{ErrorModule::SSLSrv, 999}; // made up

// ResultWouldBlock is returned from Read and Write, and oddly, DoHandshake,
// with no way in the latter case to distinguish whether the client should poll
// for read or write.  The one official client I've seen handles this by always
// polling for read (with a timeout).
constexpr Result ResultWouldBlock{ErrorModule::SSLSrv, 204};

/// This is nn::ssl::Connection::VerifyOption
enum VerifyOption : u32 {
    VerifyPeerCa = 1U << 0,   ///< The server's certificate comes from an authority we trust
    VerifyHostName = 1U << 1, ///< It is for the host that was asked for
    VerifyDateCheck = 1U << 2,
    VerifyDefault = VerifyPeerCa | VerifyHostName, ///< What a console does unless told otherwise
};

/// Certificates a program brought along, to trust beside the system's.
struct ServerPki {
    bool is_pem{};
    std::vector<u8> data;
};

class SSLConnectionBackend {
public:
    virtual ~SSLConnectionBackend() {}
    virtual void SetSocket(std::shared_ptr<Network::SocketBase> socket) = 0;
    /// To be called once, before the handshake. 0: the server is not checked at all; else at least what `option` names is.
    virtual Result SetVerification(u32 option, const std::map<u64, ServerPki>& imported) = 0;
    virtual Result DoHandshake() = 0;
    virtual Result Read(size_t* out_size, std::span<u8> data) = 0;
    virtual Result Peek(size_t* out_size, std::span<u8> data) = 0;
    virtual Result Write(size_t* out_size, std::span<const u8> data) = 0;
    virtual Result GetServerCerts(std::vector<std::vector<u8>>* out_certs) = 0;
    virtual Result SetHostName(const char* hostname) = 0;
    virtual Result GetHostName(std::span<u8> hostname, u32* out_size) = 0;
    virtual int Pending() = 0;
    virtual Result SetRenegotiationMode(u32 mode) = 0;
    virtual Result GetRenegotiationMode(u32* mode) = 0;
};

Result CreateSSLConnectionBackend(std::unique_ptr<SSLConnectionBackend>* out_backend);

} // namespace Service::SSL
