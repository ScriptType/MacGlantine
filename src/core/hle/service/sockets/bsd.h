// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2018 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <array>
#include <atomic>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <utility>
#include <vector>
#include <variant>

#include "common/common_types.h"
#include "common/socket_types.h"
#include "core/hle/service/service.h"
#include "core/hle/service/sockets/event_fd.h"
#include "core/hle/service/sockets/poll_notifier.h"
#include "core/hle/service/sockets/sockets.h"
#include "network/network.h"

namespace Core {
class System;
}

namespace Network {
class SocketBase;
class Socket;
} // namespace Network

namespace Service::Sockets {

class BSD_USA final : public ServiceFramework<BSD_USA> {
public:
    /// The services of one server share the notifier, which signals the server's deferral event.
    explicit BSD_USA(Core::System& system_, const char* name, bool is_user,
                     std::shared_ptr<PollNotifier> notifier);
    ~BSD_USA() override;

    // These methods are called from SSL; the first two are also called from
    // this class for the corresponding IPC methods.
    // On the real device, the SSL service makes IPC calls to this service.
    std::variant<s32, Errno> DuplicateSocketImpl(s32 fd);
    Errno CloseImpl(s32 fd);
    std::optional<std::shared_ptr<Network::SocketBase>> GetSocket(s32 fd);

private:
    /// Maximum number of file descriptors
    static constexpr size_t MAX_FD = 128;

    /// Shared by the descriptors of one socket: closing one closes the socket for all.
    struct DescriptorState {
        /// Raised after every change that may end a wait (see PollNotifier).
        std::atomic<u64> changes{};
        std::atomic<bool> closed{};
        /// What the guest set last, by level and option: what it reads back of options the host is not asked for.
        std::mutex options_mutex;
        std::map<std::pair<u32, u32>, std::vector<u8>> options;
    };

    struct FileDescriptor {
        /// One of the two is set, except for a room connection, which is accepted without a socket.
        std::shared_ptr<Network::SocketBase> socket;
        std::shared_ptr<EventFd> event_fd;
        std::shared_ptr<DescriptorState> state = std::make_shared<DescriptorState>();
        s32 flags = 0;
        bool is_connection_based = false;
    };

    /// A Select's descriptors, over the whole table.
    using FdSet = std::array<u64, MAX_FD / 64>;
    using FdSets = std::array<FdSet, 3>; ///< Read, write, except

    /// What a call that waits goes on with when it is tried again.
    struct DeferredCall {
        PollNotifier::Clock::time_point deadline = PollNotifier::Clock::time_point::max();
        std::vector<PollFD> pollfds;                  ///< Poll
        size_t nfds{};                                ///< Select
        FdSets fd_sets{};                             ///< Select
        std::shared_ptr<const DescriptorState> state; ///< Read, Write: the descriptor waited on
        std::shared_ptr<PollNotifier::Wait> wait;
    };

    struct AcceptWork {
        void Execute(BSD_USA* bsd);
        void Response(HLERequestContext& ctx);

        s32 fd;
        std::vector<u8> write_buffer;
        s32 ret{};
        Errno bsd_errno{};
    };

    struct ConnectWork {
        void Execute(BSD_USA* bsd);
        void Response(HLERequestContext& ctx);

        s32 fd;
        std::span<const u8> addr;
        Errno bsd_errno{};
    };

    struct SendWork {
        void Execute(BSD_USA* bsd);
        void Response(HLERequestContext& ctx);

        s32 fd;
        u32 flags;
        std::span<const u8> message;
        s32 ret{};
        Errno bsd_errno{};
    };

    struct SendToWork {
        void Execute(BSD_USA* bsd);
        void Response(HLERequestContext& ctx);

        s32 fd;
        u32 flags;
        std::span<const u8> message;
        std::span<const u8> addr;
        s32 ret{};
        Errno bsd_errno{};
    };

    void RegisterClient(HLERequestContext& ctx);
    void StartMonitoring(HLERequestContext& ctx);
    void Unknown36(HLERequestContext& ctx);
    void Socket(HLERequestContext& ctx);
    void SocketExempt(HLERequestContext& ctx);
    void Select(HLERequestContext& ctx);
    void Poll(HLERequestContext& ctx);
    void Accept(HLERequestContext& ctx);
    void Bind(HLERequestContext& ctx);
    void Connect(HLERequestContext& ctx);
    void GetPeerName(HLERequestContext& ctx);
    void GetSockName(HLERequestContext& ctx);
    void GetSockOpt(HLERequestContext& ctx);
    void Listen(HLERequestContext& ctx);
    void Fcntl(HLERequestContext& ctx);
    void SetSockOpt(HLERequestContext& ctx);
    void Shutdown(HLERequestContext& ctx);
    void Recv(HLERequestContext& ctx);
    void RecvFrom(HLERequestContext& ctx);
    void Send(HLERequestContext& ctx);
    void SendTo(HLERequestContext& ctx);
    void RecvMMsg(HLERequestContext& ctx);
    void SendMMsg(HLERequestContext& ctx);
    void Write(HLERequestContext& ctx);
    void Read(HLERequestContext& ctx);
    void Close(HLERequestContext& ctx);
    void DuplicateSocket(HLERequestContext& ctx);
    void CreateEventFd(HLERequestContext& ctx);

    template <typename Work>
    void ExecuteWork(HLERequestContext& ctx, Work work);

    std::pair<s32, Errno> SocketImpl(Domain domain, Type type, Protocol protocol);
    /// Look at the descriptors once, without waiting: the number of those ready, or an error. Fill
    /// in what is ready, and what to wait on.
    std::pair<s32, Errno> PollImpl(std::vector<PollFD>& fds,
                                   std::vector<PollNotifier::Watch>& watches);
    std::pair<s32, Errno> SelectImpl(size_t nfds, FdSets& fd_sets,
                                     std::vector<PollNotifier::Watch>& watches);

    /// Defers ctx until one of the watches changes or call's deadline passes. False if calls can no
    /// longer wait, as emulation stops.
    bool Defer(HLERequestContext& ctx, std::shared_ptr<DeferredCall> call,
               std::vector<PollNotifier::Watch>&& watches);
    /// The call that ctx deferred before, if it is being tried again.
    static std::shared_ptr<DeferredCall> TakeDeferredCall(HLERequestContext& ctx);
    /// Answers a Recv, a RecvFrom (with_address) or a Read of a socket, or defers it.
    void ReceiveWork(HLERequestContext& ctx, s32 fd, u32 flags, bool with_address);
    /// Answers a Read or Write of an eventfd, or defers it. operation tries it once.
    template <typename Operation>
    void EventFdWork(HLERequestContext& ctx, std::shared_ptr<DeferredCall> call,
                     const FileDescriptor& descriptor, Operation operation);
    std::pair<s32, Errno> AcceptImpl(s32 fd, std::vector<u8>& write_buffer);
    Errno BindImpl(s32 fd, std::span<const u8> addr);
    Errno ConnectImpl(s32 fd, std::span<const u8> addr);
    Errno GetPeerNameImpl(s32 fd, std::vector<u8>& write_buffer);
    Errno GetSockNameImpl(s32 fd, std::vector<u8>& write_buffer);
    Errno ListenImpl(s32 fd, s32 backlog);
    std::pair<s32, Errno> FcntlImpl(s32 fd, FcntlCmd cmd, s32 arg);
    Errno GetSockOptImpl(s32 fd, u32 level, OptName optname, std::vector<u8>& optval);
    Errno SetSockOptImpl(s32 fd, u32 level, OptName optname, std::span<const u8> optval);
    Errno ShutdownImpl(s32 fd, s32 how);
    std::pair<s32, Errno> RecvFromImpl(const FileDescriptor& descriptor, u32 flags,
                                       std::vector<u8>& message, std::vector<u8>& addr);
    std::pair<s32, Errno> SendImpl(s32 fd, u32 flags, std::span<const u8> message);
    std::pair<s32, Errno> SendMMsgImpl(s32 fd, u32 count, u32 flags, std::span<u8> buffer);
    std::pair<s32, Errno> SendToImpl(s32 fd, u32 flags, std::span<const u8> message,
                                     std::span<const u8> addr);

    /// Puts a descriptor in the first free slot; -1 if there is none.
    static s32 AddDescriptor(FileDescriptor&& descriptor);
    /// The open descriptor at fd, or null. The caller holds file_descriptors_mutex.
    static FileDescriptor* FindDescriptor(s32 fd) noexcept;
    /// A copy of the open descriptor at fd: its socket outlives a close by another thread. Logs one
    /// that is not open.
    static std::optional<FileDescriptor> CopyDescriptor(s32 fd);
    /// The same, for calls that need a socket.
    static std::optional<FileDescriptor> CopySocketDescriptor(s32 fd);

    void BuildErrnoResponse(HLERequestContext& ctx, Errno bsd_errno) const noexcept;

    static inline std::array<std::optional<FileDescriptor>, MAX_FD> file_descriptors{};
    /// Guards file_descriptors. Not held across a call that can block.
    static inline std::mutex file_descriptors_mutex;

    std::shared_ptr<PollNotifier> notifier;

    /// Callback to parse and handle a received wifi packet.
    void OnProxyPacketReceived(const Network::ProxyPacket& packet);

    // Callback identifier for the OnProxyPacketReceived event.
    Network::RoomMember::CallbackHandle<Network::ProxyPacket> proxy_packet_received;

protected:
    std::unique_lock<std::mutex> LockService() noexcept override;
    bool is_user = false;
};

class BSDCFG final : public ServiceFramework<BSDCFG> {
public:
    explicit BSDCFG(Core::System& system_, const char *name);
    ~BSDCFG() override;
};

class BSD_NU final : public ServiceFramework<BSD_NU> {
public:
    explicit BSD_NU(Core::System& system_);
    ~BSD_NU() override;
};

} // namespace Service::Sockets
