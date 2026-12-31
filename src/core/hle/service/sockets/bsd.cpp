// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2018 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

#include <fmt/ranges.h>

#include "common/alignment.h"
#include "common/logging.h"
#include "common/socket_types.h"
#include "core/core.h"
#include "core/hle/kernel/k_thread.h"
#include "core/hle/service/ipc_helpers.h"
#include "core/hle/service/sockets/bsd.h"
#include "core/hle/service/sockets/message_buffer.h"
#include "core/hle/service/sockets/sockets_translate.h"
#include "core/internal_network/closed_network.h"
#include "core/internal_network/closed_network_host.h"
#include "core/internal_network/network.h"
#include "core/internal_network/socket_proxy.h"
#include "core/internal_network/sockets.h"
#include "network/network.h"
#include <common/settings.h>

namespace Service::Sockets {

namespace {

bool IsConnectionBased(Type type) {
    switch (type) {
    case Type::STREAM:
        return true;
    case Type::DGRAM:
        return false;
    default:
        UNIMPLEMENTED_MSG("Unimplemented type={}", type);
        return false;
    }
}

/// Whether flight mode keeps a socket on the loopback interface, the only one it leaves a
/// console. Games build socket pairs from loopback TCP sockets with no network at all.
/// A game in a closed network has no other interface either, for datagrams too.
bool LoopbackOnly(bool is_connection_based) {
    return Network::ClosedNetwork::Active() ||
           (is_connection_based && Settings::values.airplane_mode.GetValue());
}

bool IsLoopback(const Network::SockAddrIn& address) {
    return address.ip[0] == 127;
}

template <typename T>
T GetValue(std::span<const u8> buffer) {
    T t{};
    std::memcpy(&t, buffer.data(), (std::min)(sizeof(T), buffer.size()));
    return t;
}

template <typename T>
void PutValue(std::span<u8> buffer, const T& t) {
    std::memcpy(buffer.data(), &t, (std::min)(sizeof(T), buffer.size()));
}

void PushResult(HLERequestContext& ctx, std::pair<s32, Errno> result) {
    IPC::ResponseBuilder rb{ctx, 4};
    rb.Push(ResultSuccess);
    rb.Push<s32>(result.first);
    rb.PushEnum(result.second);
}

/// The buffer of SendMMsg and RecvMMsg, which the guest declares as one for the answer.
std::vector<u8> ReadMessages(HLERequestContext& ctx) {
    std::vector<u8> buffer;
    if (!ctx.BufferDescriptorB().empty()) {
        const auto& guest = ctx.BufferDescriptorB()[0];
        buffer.resize(guest.Size());
        if (!ctx.GetMemory().ReadBlock(guest.Address(), buffer.data(), buffer.size())) {
            buffer.clear();
        }
    }
    return buffer;
}

} // Anonymous namespace

void BSD_USA::AcceptWork::Execute(BSD_USA* bsd) {
    std::tie(ret, bsd_errno) = bsd->AcceptImpl(fd, write_buffer);
}

void BSD_USA::AcceptWork::Response(HLERequestContext& ctx) {
    if (write_buffer.size() > 0) {
        ctx.WriteBuffer(write_buffer);
    }

    IPC::ResponseBuilder rb{ctx, 5};
    rb.Push(ResultSuccess);
    rb.Push<s32>(ret);
    rb.PushEnum(bsd_errno);
    rb.Push<u32>(static_cast<u32>(write_buffer.size()));
}

void BSD_USA::ConnectWork::Execute(BSD_USA* bsd) {
    bsd_errno = bsd->ConnectImpl(fd, addr);
}

void BSD_USA::ConnectWork::Response(HLERequestContext& ctx) {
    IPC::ResponseBuilder rb{ctx, 4};
    rb.Push(ResultSuccess);
    rb.Push<s32>(bsd_errno == Errno::SUCCESS ? 0 : -1);
    rb.PushEnum(bsd_errno);
}

void BSD_USA::SendWork::Execute(BSD_USA* bsd) {
    std::tie(ret, bsd_errno) = bsd->SendImpl(fd, flags, message);
}

void BSD_USA::SendWork::Response(HLERequestContext& ctx) {
    IPC::ResponseBuilder rb{ctx, 4};
    rb.Push(ResultSuccess);
    rb.Push<s32>(ret);
    rb.PushEnum(bsd_errno);
}

void BSD_USA::SendToWork::Execute(BSD_USA* bsd) {
    std::tie(ret, bsd_errno) = bsd->SendToImpl(fd, flags, message, addr);
}

void BSD_USA::SendToWork::Response(HLERequestContext& ctx) {
    IPC::ResponseBuilder rb{ctx, 4};
    rb.Push(ResultSuccess);
    rb.Push<s32>(ret);
    rb.PushEnum(bsd_errno);
}

void BSD_USA::RegisterClient(HLERequestContext& ctx) {
    LOG_WARNING(Service, "(STUBBED) called");

    IPC::ResponseBuilder rb{ctx, 3};

    rb.Push(ResultSuccess);
    rb.Push<s32>(0); // bsd errno
}

void BSD_USA::StartMonitoring(HLERequestContext& ctx) {
    LOG_WARNING(Service, "(STUBBED) called");

    IPC::ResponseBuilder rb{ctx, 2};

    rb.Push(ResultSuccess);
}

void BSD_USA::Unknown36(HLERequestContext& ctx) {
    // Sent once per session by nn::socket::Initialize (SDK 18+) right before StartMonitoring:
    // in u32 (first word of the socket config) and the client pid, out u32 where non-zero fails
    // the initialization.
    IPC::ResponseBuilder rb{ctx, 3};
    rb.Push(ResultSuccess);
    rb.Push<u32>(0);
}

void BSD_USA::Socket(HLERequestContext& ctx) {
    IPC::RequestParser rp{ctx};
    const u32 domain = rp.Pop<u32>();
    const u32 type = rp.Pop<u32>();
    const u32 protocol = rp.Pop<u32>();

    LOG_DEBUG(Service, "called. domain={} type={} protocol={}", domain, type, protocol);

    const auto [fd, bsd_errno] = SocketImpl(Domain(domain), Type(type), Protocol(protocol));

    IPC::ResponseBuilder rb{ctx, 4};
    rb.Push(ResultSuccess);
    rb.Push<s32>(fd);
    rb.PushEnum(bsd_errno);
}

void BSD_USA::SocketExempt(HLERequestContext& ctx) {
    IPC::RequestParser rp{ctx};
    const u32 domain = rp.Pop<u32>();
    const u32 type = rp.Pop<u32>();
    const u32 protocol = rp.Pop<u32>();

    LOG_DEBUG(Service, "called. domain={} type={} protocol={}", domain, type, protocol);

    auto [fd, bsd_errno] = SocketImpl(Domain(domain), Type(type), Protocol(protocol));
    if (bsd_errno == Errno::SUCCESS) {
        bsd_errno = ShutdownImpl(fd, 0);
    }

    IPC::ResponseBuilder rb{ctx, 4};
    rb.Push(ResultSuccess);
    rb.Push<s32>(fd);
    rb.PushEnum(bsd_errno);
}

void BSD_USA::Select(HLERequestContext& ctx) {
    struct InputParameters {
        s32 nfds;
        s64 timeout_seconds;
        s64 timeout_microseconds;
        u8 timeout_is_null;
    };
    static_assert(sizeof(InputParameters) == 0x20);

    auto call = TakeDeferredCall(ctx);
    if (!call) {
        IPC::RequestParser rp{ctx};
        const auto input = rp.PopRaw<InputParameters>();

        LOG_DEBUG(Service, "called. nfds={} timeout={}s+{}us null={}", input.nfds,
                  input.timeout_seconds, input.timeout_microseconds, input.timeout_is_null);

        const bool has_timeout = input.timeout_is_null == 0;
        if (input.nfds < 0 ||
            (has_timeout && (input.timeout_seconds < 0 || input.timeout_microseconds < 0 ||
                             input.timeout_microseconds >= 1'000'000))) {
            return PushResult(ctx, {-1, Errno::INVAL});
        }
        call = std::make_shared<DeferredCall>();
        call->nfds = (std::min)(static_cast<size_t>(input.nfds), MAX_FD);
        for (size_t set = 0; set < call->fd_sets.size(); ++set) {
            if (ctx.CanReadBuffer(set) && ctx.GetReadBufferSize(set) != 0) {
                call->fd_sets[set] = GetValue<FdSet>(ctx.ReadBuffer(set));
            }
        }
        // As on FreeBSD, a timeout past INT32_MAX seconds waits without limit.
        if (has_timeout && input.timeout_seconds <= (std::numeric_limits<s32>::max)()) {
            call->deadline = PollNotifier::Clock::now() +
                             std::chrono::seconds{input.timeout_seconds} +
                             std::chrono::microseconds{input.timeout_microseconds};
        }
    }

    FdSets fd_sets = call->fd_sets;
    std::vector<PollNotifier::Watch> watches;
    auto result = SelectImpl(call->nfds, fd_sets, watches);
    if (result.first == 0 && PollNotifier::Clock::now() < call->deadline) {
        if (Defer(ctx, call, std::move(watches))) {
            return;
        }
        result = {-1, Errno::INTR};
    }
    // The sets only go back when the select succeeds, by whole 64-bit words.
    if (result.first >= 0) {
        const size_t set_size = Common::AlignUp(call->nfds, 64) / 8;
        for (size_t set = 0; set < fd_sets.size(); ++set) {
            const size_t size =
                ctx.CanWriteBuffer(set) ? (std::min)(set_size, ctx.GetWriteBufferSize(set)) : 0;
            if (size != 0) {
                ctx.WriteBuffer(fd_sets[set].data(), size, set);
            }
        }
    }
    PushResult(ctx, result);
}

void BSD_USA::Poll(HLERequestContext& ctx) {
    auto call = TakeDeferredCall(ctx);
    if (!call) {
        IPC::RequestParser rp{ctx};
        const s32 nfds = rp.Pop<s32>();
        const s32 timeout = rp.Pop<s32>();

        LOG_DEBUG(Service, "called. nfds={} timeout={}", nfds, timeout);

        if (nfds <= 0) {
            // When no entries are provided, -1 is returned with errno zero
            return PushResult(ctx, {-1, Errno::SUCCESS});
        }
        const size_t size = static_cast<size_t>(nfds) * sizeof(PollFD);
        const auto read_buffer = ctx.ReadBuffer();
        if (read_buffer.size() < size || ctx.GetWriteBufferSize() < size || timeout < -1) {
            return PushResult(ctx, {-1, Errno::INVAL});
        }
        call = std::make_shared<DeferredCall>();
        call->pollfds.resize(static_cast<size_t>(nfds));
        std::memcpy(call->pollfds.data(), read_buffer.data(), size);
        if (timeout >= 0) {
            call->deadline = PollNotifier::Clock::now() + std::chrono::milliseconds{timeout};
        }
    }

    std::vector<PollFD> fds = call->pollfds;
    std::vector<PollNotifier::Watch> watches;
    auto result = PollImpl(fds, watches);
    if (result.first == 0 && PollNotifier::Clock::now() < call->deadline) {
        if (Defer(ctx, call, std::move(watches))) {
            return;
        }
        result = {-1, Errno::INTR};
    }
    if (result.first >= 0) {
        ctx.WriteBuffer(fds);
    }
    PushResult(ctx, result);
}

void BSD_USA::Accept(HLERequestContext& ctx) {
    IPC::RequestParser rp{ctx};
    const s32 fd = rp.Pop<s32>();

    LOG_DEBUG(Service, "called. fd={}", fd);

    ExecuteWork(ctx, AcceptWork{
                         .fd = fd,
                         .write_buffer = std::vector<u8>(ctx.GetWriteBufferSize()),
                     });
}

void BSD_USA::Bind(HLERequestContext& ctx) {
    IPC::RequestParser rp{ctx};
    const s32 fd = rp.Pop<s32>();

    LOG_DEBUG(Service, "called. fd={} addrlen={}", fd, ctx.GetReadBufferSize());
    BuildErrnoResponse(ctx, BindImpl(fd, ctx.ReadBuffer()));
}

void BSD_USA::Connect(HLERequestContext& ctx) {
    IPC::RequestParser rp{ctx};
    const s32 fd = rp.Pop<s32>();

    LOG_DEBUG(Service, "called. fd={} addrlen={}", fd, ctx.GetReadBufferSize());

    ExecuteWork(ctx, ConnectWork{
                         .fd = fd,
                         .addr = ctx.ReadBuffer(),
                     });
}

void BSD_USA::GetPeerName(HLERequestContext& ctx) {
    IPC::RequestParser rp{ctx};
    const s32 fd = rp.Pop<s32>();

    LOG_DEBUG(Service, "called. fd={}", fd);

    std::vector<u8> write_buffer(ctx.GetWriteBufferSize());
    const Errno bsd_errno = GetPeerNameImpl(fd, write_buffer);

    ctx.WriteBuffer(write_buffer);

    IPC::ResponseBuilder rb{ctx, 5};
    rb.Push(ResultSuccess);
    rb.Push<s32>(bsd_errno != Errno::SUCCESS ? -1 : 0);
    rb.PushEnum(bsd_errno);
    rb.Push<u32>(static_cast<u32>(write_buffer.size()));
}

void BSD_USA::GetSockName(HLERequestContext& ctx) {
    IPC::RequestParser rp{ctx};
    const s32 fd = rp.Pop<s32>();

    LOG_DEBUG(Service, "called. fd={}", fd);

    std::vector<u8> write_buffer(ctx.GetWriteBufferSize());
    const Errno bsd_errno = GetSockNameImpl(fd, write_buffer);

    ctx.WriteBuffer(write_buffer);

    IPC::ResponseBuilder rb{ctx, 5};
    rb.Push(ResultSuccess);
    rb.Push<s32>(bsd_errno != Errno::SUCCESS ? -1 : 0);
    rb.PushEnum(bsd_errno);
    rb.Push<u32>(static_cast<u32>(write_buffer.size()));
}

void BSD_USA::GetSockOpt(HLERequestContext& ctx) {
    IPC::RequestParser rp{ctx};
    const s32 fd = rp.Pop<s32>();
    const u32 level = rp.Pop<u32>();
    const auto optname = static_cast<OptName>(rp.Pop<u32>());

    std::vector<u8> optval(ctx.GetWriteBufferSize());

    LOG_DEBUG(Service, "called. fd={} level={} optname={:#x} len={:#x}", fd, level, optname,
              optval.size());

    const Errno err = GetSockOptImpl(fd, level, optname, optval);

    ctx.WriteBuffer(optval);

    IPC::ResponseBuilder rb{ctx, 5};
    rb.Push(ResultSuccess);
    rb.Push<s32>(err == Errno::SUCCESS ? 0 : -1);
    rb.PushEnum(err);
    rb.Push<u32>(static_cast<u32>(optval.size()));
}

void BSD_USA::Listen(HLERequestContext& ctx) {
    IPC::RequestParser rp{ctx};
    const s32 fd = rp.Pop<s32>();
    const s32 backlog = rp.Pop<s32>();

    LOG_DEBUG(Service, "called. fd={} backlog={}", fd, backlog);

    BuildErrnoResponse(ctx, ListenImpl(fd, backlog));
}

void BSD_USA::Fcntl(HLERequestContext& ctx) {
    IPC::RequestParser rp{ctx};
    const s32 fd = rp.Pop<s32>();
    const s32 cmd = rp.Pop<s32>();
    const s32 arg = rp.Pop<s32>();

    LOG_DEBUG(Service, "called. fd={} cmd={} arg={}", fd, cmd, arg);

    const auto [ret, bsd_errno] = FcntlImpl(fd, static_cast<FcntlCmd>(cmd), arg);

    IPC::ResponseBuilder rb{ctx, 4};
    rb.Push(ResultSuccess);
    rb.Push<s32>(ret);
    rb.PushEnum(bsd_errno);
}

void BSD_USA::SetSockOpt(HLERequestContext& ctx) {
    IPC::RequestParser rp{ctx};

    const s32 fd = rp.Pop<s32>();
    const u32 level = rp.Pop<u32>();
    const OptName optname = static_cast<OptName>(rp.Pop<u32>());
    const auto optval = ctx.ReadBuffer();

    LOG_DEBUG(Service, "called. fd={} level={} optname={:#x} optlen={}", fd, level,
              static_cast<u32>(optname), optval.size());

    BuildErrnoResponse(ctx, SetSockOptImpl(fd, level, optname, optval));
}

void BSD_USA::Shutdown(HLERequestContext& ctx) {
    IPC::RequestParser rp{ctx};

    const s32 fd = rp.Pop<s32>();
    const s32 how = rp.Pop<s32>();

    LOG_DEBUG(Service, "called. fd={} how={}", fd, how);

    BuildErrnoResponse(ctx, ShutdownImpl(fd, how));
}

void BSD_USA::Recv(HLERequestContext& ctx) {
    IPC::RequestParser rp{ctx};

    const s32 fd = rp.Pop<s32>();
    const u32 flags = rp.Pop<u32>();

    LOG_DEBUG(Service, "called. fd={} flags={:#x} len={}", fd, flags, ctx.GetWriteBufferSize());

    ReceiveWork(ctx, fd, flags, false);
}

void BSD_USA::RecvFrom(HLERequestContext& ctx) {
    IPC::RequestParser rp{ctx};

    const s32 fd = rp.Pop<s32>();
    const u32 flags = rp.Pop<u32>();

    LOG_DEBUG(Service, "called. fd={} flags={:#x} len={} addrlen={}", fd, flags,
              ctx.GetWriteBufferSize(0), ctx.GetWriteBufferSize(1));

    ReceiveWork(ctx, fd, flags, true);
}

void BSD_USA::ReceiveWork(HLERequestContext& ctx, s32 fd, u32 flags, bool with_address) {
    std::vector<u8> message(ctx.GetWriteBufferSize(0));
    std::vector<u8> addr(with_address ? ctx.GetWriteBufferSize(1) : 0);
    std::pair<s32, Errno> result{-1, Errno::BADF};

    // One tried again whose descriptor closed meanwhile does not go on with a later one at fd.
    auto call = TakeDeferredCall(ctx);
    const auto descriptor = CopySocketDescriptor(fd);
    // Loaded before the look at closed: a close from here on is a change the wait sees.
    const u64 seen =
        descriptor ? descriptor->state->changes.load(std::memory_order_acquire) : u64{0};
    if (descriptor && !descriptor->state->closed &&
        (!call || call->state == descriptor->state)) {
        const bool may_wait = (flags & Network::FLAG_MSG_DONTWAIT) == 0 &&
                              (descriptor->flags & Network::FLAG_O_NONBLOCK) == 0;
        // Never waits on a host socket: that would hold a thread of the server, also when the
        // emulation stops. A room socket has none to poll and waits by itself, for 5 s at most.
        if (descriptor->socket->IsOpened()) {
            flags |= Network::FLAG_MSG_DONTWAIT;
        }
        result = with_address ? RecvFromImpl(*descriptor, flags, message, addr)
                              : Translate(descriptor->socket->Recv(flags, message));
        if (result.second == Errno::AGAIN && may_wait) {
            if (!call) {
                call = std::make_shared<DeferredCall>();
                call->state = descriptor->state;
            }
            if (Defer(ctx, call, {{.changes = {descriptor->state, &descriptor->state->changes},
                                   .seen = seen,
                                   .socket = descriptor->socket,
                                   .events = Network::PollEvents::In}})) {
                return;
            }
            result = {-1, Errno::INTR};
        }
    }

    ctx.WriteBuffer(message, 0);
    if (!addr.empty()) {
        ctx.WriteBuffer(addr, 1);
    }
    IPC::ResponseBuilder rb{ctx, with_address ? 5u : 4u};
    rb.Push(ResultSuccess);
    rb.Push<s32>(result.first);
    rb.PushEnum(result.second);
    if (with_address) {
        rb.Push<u32>(static_cast<u32>(addr.size()));
    }
}

void BSD_USA::Send(HLERequestContext& ctx) {
    IPC::RequestParser rp{ctx};

    const s32 fd = rp.Pop<s32>();
    const u32 flags = rp.Pop<u32>();

    LOG_DEBUG(Service, "called. fd={} flags={:#x} len={}", fd, flags, ctx.GetReadBufferSize());

    ExecuteWork(ctx, SendWork{
                         .fd = fd,
                         .flags = flags,
                         .message = ctx.ReadBuffer(),
                     });
}

void BSD_USA::SendTo(HLERequestContext& ctx) {
    IPC::RequestParser rp{ctx};
    const s32 fd = rp.Pop<s32>();
    const u32 flags = rp.Pop<u32>();

    LOG_DEBUG(Service, "called. fd={} flags=0x{} len={} addrlen={}", fd, flags,
              ctx.GetReadBufferSize(0), ctx.GetReadBufferSize(1));

    ExecuteWork(ctx, SendToWork{
                         .fd = fd,
                         .flags = flags,
                         .message = ctx.ReadBuffer(0),
                         .addr = ctx.ReadBuffer(1),
                     });
}

void BSD_USA::SendMMsg(HLERequestContext& ctx) {
    IPC::RequestParser rp{ctx};
    const s32 fd = rp.Pop<s32>();
    const u32 count = rp.Pop<u32>();
    const u32 flags = rp.Pop<u32>();

    LOG_DEBUG(Service, "called. fd={} count={} flags={:#x}", fd, count, flags);

    // The buffer goes both ways: the length sent of each message is written into it.
    std::vector<u8> buffer = ReadMessages(ctx);
    const auto result = SendMMsgImpl(fd, count, flags & Network::FLAG_MSG_DONTWAIT, buffer);
    if (result.first > 0) {
        ctx.WriteBuffer(buffer);
    }
    PushResult(ctx, result);
}

std::pair<s32, Errno> BSD_USA::SendMMsgImpl(s32 fd, u32 count, u32 flags, std::span<u8> buffer) {
    GuestMessages messages{buffer};
    std::vector<u8> data;
    s32 sent = 0;
    // An error counts only if it meets the first message.
    const auto end = [&sent](Errno error) {
        return sent > 0 ? std::pair{sent, Errno::SUCCESS} : std::pair{-1, error};
    };
    for (u32 i = 0; i < count; ++i) {
        const auto message = messages.Next();
        if (!message || (!message->name.empty() && message->name.size() < 16)) {
            return end(Errno::INVAL);
        }
        if (!message->control.empty()) {
            LOG_WARNING(Service, "SendMMsg: control data is not sent, fd={}", fd);
        }
        data.clear();
        for (const auto part : message->parts) {
            data.insert(data.end(), part.begin(), part.end());
        }
        const auto [size, error] = message->name.empty()
                                       ? SendImpl(fd, flags, data)
                                       : SendToImpl(fd, flags, data, message->name);
        if (error != Errno::SUCCESS) {
            return end(error);
        }
        PutValue(message->length, static_cast<u32>(size));
        ++sent;
        if (static_cast<size_t>(size) < data.size()) {
            break; // the rest of this one goes first
        }
    }
    return {sent, Errno::SUCCESS};
}

void BSD_USA::RecvMMsg(HLERequestContext& ctx) {
    struct InputParameters {
        s32 fd;
        u32 count;
        u32 flags;
        INSERT_PADDING_WORDS(1);
        s64 timeout_s;
        s64 timeout_ns;
    };
    static_assert(sizeof(InputParameters) == 0x20);

    IPC::RequestParser rp{ctx};
    const auto input = rp.PopRaw<InputParameters>();
    const auto timeout = std::chrono::seconds{input.timeout_s} + std::chrono::nanoseconds{input.timeout_ns};
    const bool timed = timeout.count() > 0;

    LOG_DEBUG(Service, "called. fd={} count={} flags={:#x} timeout={}s+{}ns", input.fd, input.count,
              input.flags, input.timeout_s, input.timeout_ns);

    // As in ReceiveWork, for one message after the other. Only the first is waited for.
    auto call = TakeDeferredCall(ctx);
    const auto descriptor = CopySocketDescriptor(input.fd);
    const u64 seen =
        descriptor ? descriptor->state->changes.load(std::memory_order_acquire) : u64{0};
    if (!descriptor || descriptor->state->closed || (call && call->state != descriptor->state)) {
        return PushResult(ctx, {-1, Errno::BADF});
    }
    const u32 flags = (input.flags & Network::FLAG_MSG_PEEK) |
                      (descriptor->socket->IsOpened() ? Network::FLAG_MSG_DONTWAIT : 0);

    std::vector<u8> buffer = ReadMessages(ctx);
    GuestMessages messages{buffer};
    GuestMessageWriter answer;
    std::vector<u8> data;
    s32 received = 0;
    Errno error = Errno::SUCCESS;
    while (static_cast<u32>(received) < input.count) {
        const auto message = messages.Next();
        if (!message) {
            error = Errno::INVAL;
            break;
        }
        size_t room = 0;
        for (const auto part : message->parts) {
            room += part.size();
        }
        data.resize(room);
        // A connection has no address for each message.
        std::vector<u8> name(descriptor->is_connection_based ? 0 : message->name.size());
        s32 size;
        std::tie(size, error) = name.size() >= 16
                                    ? RecvFromImpl(*descriptor, flags, data, name)
                                    : Translate(descriptor->socket->Recv(flags, data));
        if (error != Errno::SUCCESS) {
            break;
        }
        std::span<const u8> left{data.data(), static_cast<size_t>(size)};
        for (const auto part : message->parts) {
            const size_t here = (std::min)(part.size(), left.size());
            std::copy_n(left.begin(), here, part.begin());
            left = left.subspan(here);
        }
        answer.Add(name, *message, static_cast<u32>(size));
        ++received;
    }

    if (received == 0 && error == Errno::AGAIN) {
        const bool waits = timed || ((input.flags & Network::FLAG_MSG_DONTWAIT) == 0 &&
                                     (descriptor->flags & Network::FLAG_O_NONBLOCK) == 0);
        if (waits && !call) {
            call = std::make_shared<DeferredCall>();
            call->state = descriptor->state;
            if (timed) {
                call->deadline = PollNotifier::Clock::now() +
                                 std::chrono::duration_cast<PollNotifier::Clock::duration>(
                                     (std::min<std::chrono::nanoseconds>)(timeout, std::chrono::hours{24}));
            }
        }
        if (waits && PollNotifier::Clock::now() >= call->deadline) {
            return PushResult(ctx, {0, Errno::SUCCESS});
        }
        if (waits) {
            if (Defer(ctx, call, {{.changes = {descriptor->state, &descriptor->state->changes},
                                   .seen = seen,
                                   .socket = descriptor->socket,
                                   .events = Network::PollEvents::In}})) {
                return;
            }
            error = Errno::INTR;
        }
    }
    if (received > 0) {
        ctx.WriteBuffer(answer.Bytes());
    }
    // An error counts only if it meets the first message.
    PushResult(ctx, received > 0 || error == Errno::SUCCESS ? std::pair{received, Errno::SUCCESS}
                                                            : std::pair{-1, error});
}

void BSD_USA::Write(HLERequestContext& ctx) {
    IPC::RequestParser rp{ctx};
    const s32 fd = rp.Pop<s32>();

    LOG_DEBUG(Service, "called. fd={} len={}", fd, ctx.GetReadBufferSize());

    // One tried again whose descriptor closed meanwhile does not go on with a later one at fd.
    auto call = TakeDeferredCall(ctx);
    const auto descriptor = CopyDescriptor(fd);
    if (!descriptor || (call && call->state != descriptor->state)) {
        PushResult(ctx, {-1, Errno::BADF});
    } else if (descriptor->event_fd) {
        EventFdWork(ctx, std::move(call), *descriptor,
                    [&] { return descriptor->event_fd->Write(ctx.ReadBuffer()); });
    } else {
        ExecuteWork(ctx, SendWork{
                             .fd = fd,
                             .flags = 0,
                             .message = ctx.ReadBuffer(),
                         });
    }
}

void BSD_USA::Read(HLERequestContext& ctx) {
    IPC::RequestParser rp{ctx};
    const s32 fd = rp.Pop<s32>();

    LOG_DEBUG(Service, "called. fd={} len={}", fd, ctx.GetWriteBufferSize());

    const auto descriptor = CopyDescriptor(fd);
    if (!descriptor || !descriptor->event_fd) {
        ReceiveWork(ctx, fd, 0, false);
        return;
    }
    auto call = TakeDeferredCall(ctx);
    if (call && call->state != descriptor->state) {
        PushResult(ctx, {-1, Errno::BADF});
        return;
    }
    EventFdWork(ctx, std::move(call), *descriptor, [&] {
        std::vector<u8> message(ctx.GetWriteBufferSize());
        const auto result = descriptor->event_fd->Read(message);
        if (result.first > 0) {
            ctx.WriteBuffer(message.data(), static_cast<size_t>(result.first));
        }
        return result;
    });
}

void BSD_USA::Close(HLERequestContext& ctx) {
    IPC::RequestParser rp{ctx};
    const s32 fd = rp.Pop<s32>();

    LOG_DEBUG(Service, "called. fd={}", fd);

    BuildErrnoResponse(ctx, CloseImpl(fd));
}

/// @brief Only bsd:s is able to dup()
void BSD_USA::DuplicateSocket(HLERequestContext& ctx) {
    struct InputParameters {
        s32 fd;
        u64 reserved;
    };
    static_assert(sizeof(InputParameters) == 0x10);

    struct OutputParameters {
        s32 ret;
        Errno bsd_errno;
    };
    static_assert(sizeof(OutputParameters) == 0x8);

    IPC::RequestParser rp{ctx};
    auto input = rp.PopRaw<InputParameters>();

    IPC::ResponseBuilder rb{ctx, 4};
    rb.Push(ResultSuccess);
    if (is_user) {
        rb.PushRaw(OutputParameters{
            .ret = 0,
            .bsd_errno = Errno::INVAL,
        });
        return;
    }

    auto const res_v = DuplicateSocketImpl(input.fd);
    if (auto* res = std::get_if<s32>(&res_v)) {
        rb.PushRaw(OutputParameters{
            .ret = *res,
            .bsd_errno = Errno::SUCCESS,
        });
    } else {
        auto* err = std::get_if<Errno>(&res_v);
        rb.PushRaw(OutputParameters{
            .ret = 0,
            .bsd_errno = *err,
        });
    }
}

void BSD_USA::CreateEventFd(HLERequestContext& ctx) {
    struct InputParameters {
        u32 flags;
        u64 initval;
    };
    static_assert(sizeof(InputParameters) == 0x10);

    IPC::RequestParser rp{ctx};
    const auto input = rp.PopRaw<InputParameters>();

    if (input.initval > EventFd::MaxCount) {
        return PushResult(ctx, {-1, Errno::INVAL});
    }
    const bool semaphore = (input.flags & EventFd::FlagSemaphore) != 0;
    const bool non_block = (input.flags & EventFd::FlagNonBlock) != 0;
    const s32 fd = AddDescriptor(FileDescriptor{
        .event_fd = std::make_shared<EventFd>(input.initval, semaphore),
        .flags = non_block ? static_cast<s32>(Network::FLAG_O_NONBLOCK) : 0,
    });
    LOG_INFO(Service, "New eventfd fd={} initval={} flags={:#x}", fd, input.initval, input.flags);
    PushResult(ctx, {fd, fd < 0 ? Errno::MFILE : Errno::SUCCESS});
}

bool BSD_USA::Defer(HLERequestContext& ctx, std::shared_ptr<DeferredCall> call,
                    std::vector<PollNotifier::Watch>&& watches) {
    call->wait = std::make_shared<PollNotifier::Wait>(std::move(watches), call->deadline);
    if (!notifier->Defer(call->wait)) {
        return false;
    }
    // No reply is built, so the command buffer keeps the request for when it is tried again.
    ctx.deferred_state = std::move(call);
    ctx.SetIsDeferred();
    return true;
}

std::shared_ptr<BSD_USA::DeferredCall> BSD_USA::TakeDeferredCall(HLERequestContext& ctx) {
    return std::static_pointer_cast<DeferredCall>(std::exchange(ctx.deferred_state, nullptr));
}

template <typename Operation>
void BSD_USA::EventFdWork(HLERequestContext& ctx, std::shared_ptr<DeferredCall> call,
                          const FileDescriptor& descriptor, Operation operation) {
    // Loaded before the look at closed: a close from here on is a change the wait sees.
    const u64 seen = descriptor.state->changes.load(std::memory_order_acquire);
    if (descriptor.state->closed) {
        PushResult(ctx, {-1, Errno::BADF});
        return;
    }
    auto result = operation();
    if (result.second == Errno::SUCCESS) {
        descriptor.state->changes.fetch_add(1, std::memory_order_release);
        notifier->NotifyChange();
    } else if (result.second == Errno::AGAIN &&
               (descriptor.flags & Network::FLAG_O_NONBLOCK) == 0) {
        if (!call) {
            call = std::make_shared<DeferredCall>();
            call->state = descriptor.state;
        }
        if (Defer(ctx, call, {{.changes = {descriptor.state, &descriptor.state->changes},
                               .seen = seen}})) {
            return;
        }
        result = {-1, Errno::INTR};
    }
    PushResult(ctx, result);
}

template <typename Work>
void BSD_USA::ExecuteWork(HLERequestContext& ctx, Work work) {
    work.Execute(this);
    work.Response(ctx);
}

std::pair<s32, Errno> BSD_USA::SocketImpl(Domain domain, Type type, Protocol protocol) {
    // The host network layer only speaks IPv4; refuse other families like a stack without them
    // instead of asserting in the translation tables.
    if (domain != Domain::Unspecified && domain != Domain::INET) {
        return {-1, Errno::AFNOSUPPORT};
    }

    // user bsd:u has restrictions on SOCK_SEQPACKET and SOCK_RAW
    if (is_user && (type == Type::SEQPACKET || type == Type::RAW)) {
        if (type == Type::RAW && domain == Domain::INET && protocol == Protocol::ICMP) {
            // fine, can use on bsd:s and bsd:u
        } else {
            return {-1, Errno::INVAL};
        }
    }

    [[maybe_unused]] const bool unk_flag = (static_cast<u32>(type) & 0x20000000) != 0;
    UNIMPLEMENTED_IF_MSG(unk_flag, "Unknown flag in type");
    type = static_cast<Type>(static_cast<u32>(type) & ~0x20000000);

    FileDescriptor descriptor;
    // ENONMEM might be thrown here

    descriptor.is_connection_based = IsConnectionBased(type);

    // A loopback-only socket is a host one even in a room: room TCP is only stubbed.
    auto room_member = Network::GetRoomMember().lock();
    if (!LoopbackOnly(descriptor.is_connection_based) && room_member &&
        room_member->IsConnected()) {
        descriptor.socket = std::make_shared<Network::ProxySocket>();
    } else {
        descriptor.socket = std::make_shared<Network::Socket>();
    }

    descriptor.socket->Initialize(Translate(domain), Translate(type), Translate(protocol));

    const s32 fd = AddDescriptor(std::move(descriptor));
    if (fd < 0) {
        return {-1, Errno::MFILE};
    }
    LOG_INFO(Service, "New socket fd={}", fd);

    return {fd, Errno::SUCCESS};
}

std::pair<s32, Errno> BSD_USA::PollImpl(std::vector<PollFD>& fds,
                                        std::vector<PollNotifier::Watch>& watches) {
    // The host sockets, and the index of the pollfd of each.
    std::vector<Network::PollFD> host_pollfds;
    std::vector<size_t> host_indices;

    // Held over the host poll, which does not wait, so that no socket closes under it.
    std::scoped_lock lock{file_descriptors_mutex};
    for (size_t i = 0; i < fds.size(); ++i) {
        PollFD& pollfd = fds[i];
        pollfd.revents = PollEvents{};
        // As on FreeBSD, a negative descriptor is left out and one that is not open is reported.
        if (pollfd.fd < 0) {
            continue;
        }
        const FileDescriptor* const descriptor = FindDescriptor(pollfd.fd);
        if (descriptor == nullptr) {
            LOG_TRACE(Service, "File descriptor handle={} is not open", pollfd.fd);
            pollfd.revents = PollEvents::Nval;
            continue;
        }
        watches.push_back({
            .changes = {descriptor->state, &descriptor->state->changes},
            .seen = descriptor->state->changes.load(std::memory_order_acquire),
            .socket = descriptor->socket,
            .events = Translate(pollfd.events),
        });
        if (descriptor->event_fd) {
            pollfd.revents = descriptor->event_fd->Poll(pollfd.events);
        } else if (descriptor->socket) {
            host_indices.push_back(i);
            host_pollfds.push_back({
                .socket = descriptor->socket.get(),
                .events = watches.back().events,
                .revents = Network::PollEvents{},
            });
        }
    }
    if (!host_pollfds.empty()) {
        if (const auto result = Network::Poll(host_pollfds, 0); result.first < 0) {
            return Translate(result);
        }
        for (size_t i = 0; i < host_pollfds.size(); ++i) {
            fds[host_indices[i]].revents = Translate(host_pollfds[i].revents);
        }
    }
    return {static_cast<s32>(std::count_if(fds.begin(), fds.end(),
                                           [](const PollFD& fd) { return True(fd.revents); })),
            Errno::SUCCESS};
}

std::pair<s32, Errno> BSD_USA::SelectImpl(size_t nfds, FdSets& fd_sets,
                                          std::vector<PollNotifier::Watch>& watches) {
    // What each set asks for, and what makes a descriptor ready in it: a hangup or an error does in
    // all of them, or the host poll that waits for the descriptor would end over and over.
    constexpr PollEvents failure = PollEvents::Err | PollEvents::Hup;
    constexpr std::array asked{PollEvents::In, PollEvents::Out, PollEvents::Pri};

    std::vector<PollFD> fds;
    for (size_t fd = 0; fd < nfds; ++fd) {
        PollEvents events{};
        for (size_t set = 0; set < fd_sets.size(); ++set) {
            if ((fd_sets[set][fd / 64] >> (fd % 64) & 1) != 0) {
                events |= asked[set];
            }
        }
        if (True(events)) {
            fds.push_back({.fd = static_cast<s32>(fd), .events = events, .revents = {}});
        }
    }
    if (const auto result = PollImpl(fds, watches); result.first < 0) {
        return result;
    }

    FdSets ready{};
    s32 count = 0;
    for (const PollFD& pollfd : fds) {
        // As on FreeBSD, one descriptor that is not open fails the select.
        if (True(pollfd.revents & PollEvents::Nval)) {
            return {-1, Errno::BADF};
        }
        for (size_t set = 0; set < ready.size(); ++set) {
            if (True(pollfd.events & asked[set]) && True(pollfd.revents & (asked[set] | failure))) {
                ready[set][pollfd.fd / 64] |= u64{1} << (pollfd.fd % 64);
                ++count;
            }
        }
    }
    fd_sets = ready;
    return {count, Errno::SUCCESS};
}

std::pair<s32, Errno> BSD_USA::AcceptImpl(s32 fd, std::vector<u8>& write_buffer) {
    const auto descriptor = CopySocketDescriptor(fd);
    if (!descriptor) {
        return {-1, Errno::BADF};
    }

    auto [result, bsd_errno] = descriptor->socket->Accept();
    if (bsd_errno != Network::Errno::SUCCESS) {
        return {-1, Translate(bsd_errno)};
    }

    const s32 new_fd = AddDescriptor(FileDescriptor{
        .socket = std::move(result.socket),
        .is_connection_based = descriptor->is_connection_based,
    });
    if (new_fd < 0) {
        return {-1, Errno::MFILE};
    }

    const SockAddrIn guest_addr_in = Translate(result.sockaddr_in);
    PutValue(write_buffer, guest_addr_in);

    return {new_fd, Errno::SUCCESS};
}

Errno BSD_USA::BindImpl(s32 fd, std::span<const u8> addr) {
    const auto descriptor = CopySocketDescriptor(fd);
    if (!descriptor) {
        return Errno::BADF;
    }
    ASSERT(addr.size() >= 16);

    auto addr_in = GetValue<SockAddrIn>(addr);
    auto host_addr = Translate(addr_in);
    if (LoopbackOnly(descriptor->is_connection_based) && !IsLoopback(host_addr)) {
        // The wildcard names every interface the console has, which is loopback alone.
        if (host_addr.ip != Network::IPv4Address{}) {
            return Errno::ADDRNOTAVAIL;
        }
        host_addr.ip = {127, 0, 0, 1};
    }

    return Translate(descriptor->socket->Bind(host_addr));
}

Errno BSD_USA::ConnectImpl(s32 fd, std::span<const u8> addr) {
    const auto descriptor = CopySocketDescriptor(fd);
    if (!descriptor) {
        return Errno::BADF;
    }
    ASSERT(addr.size() >= 16);

    auto addr_in = GetValue<SockAddrIn>(addr);
    const auto host_addr = Translate(addr_in);
    if (LoopbackOnly(descriptor->is_connection_based) && !IsLoopback(host_addr)) {
        if (const auto* const server = Network::ClosedNetwork::ServerAt(host_addr.ip);
            server != nullptr && Network::ClosedNetwork::Active()) {
            auto* const host = system.GetClosedNetworkHost();
            const bool answers = host != nullptr && host_addr.portno == Network::ClosedNetwork::Port;
            LOG_INFO(Service, "closed network: fd={} asks for {} port {}{}", fd, server->domain,
                     host_addr.portno, answers ? "" : ", nothing answers there");
            if (!answers) {
                return Errno::CONNREFUSED;
            }
            const Errno result = Translate(host->Connect(*descriptor->socket, *server, host_addr));
            // The calls that wait on the socket look at the one that is there now.
            descriptor->state->changes.fetch_add(1, std::memory_order_release);
            notifier->NotifyChange();
            return result == Errno::ISCONN ? Errno::SUCCESS : result;
        }
        return Errno::NETUNREACH;
    }

    const Errno result = Translate(descriptor->socket->Connect(host_addr));

    if (result == Errno::ISCONN) {
        LOG_DEBUG(Service, "returned ISCONN - socket already connected");
        return Errno::SUCCESS;
    }

    return result;
}

Errno BSD_USA::GetPeerNameImpl(s32 fd, std::vector<u8>& write_buffer) {
    const auto descriptor = CopySocketDescriptor(fd);
    if (!descriptor) {
        return Errno::BADF;
    }

    const auto [addr_in, bsd_errno] = descriptor->socket->GetPeerName();
    if (bsd_errno != Network::Errno::SUCCESS) {
        return Translate(bsd_errno);
    }
    const SockAddrIn guest_addrin = Translate(addr_in);

    ASSERT(write_buffer.size() >= sizeof(guest_addrin));
    write_buffer.resize(sizeof(guest_addrin));
    PutValue(write_buffer, guest_addrin);
    return Translate(bsd_errno);
}

Errno BSD_USA::GetSockNameImpl(s32 fd, std::vector<u8>& write_buffer) {
    const auto descriptor = CopySocketDescriptor(fd);
    if (!descriptor) {
        return Errno::BADF;
    }

    const auto [addr_in, bsd_errno] = descriptor->socket->GetSockName();
    if (bsd_errno != Network::Errno::SUCCESS) {
        return Translate(bsd_errno);
    }
    const SockAddrIn guest_addrin = Translate(addr_in);

    ASSERT(write_buffer.size() >= sizeof(guest_addrin));
    write_buffer.resize(sizeof(guest_addrin));
    PutValue(write_buffer, guest_addrin);
    return Translate(bsd_errno);
}

Errno BSD_USA::ListenImpl(s32 fd, s32 backlog) {
    const auto descriptor = CopySocketDescriptor(fd);
    if (!descriptor) {
        return Errno::BADF;
    }
    if (LoopbackOnly(descriptor->is_connection_based)) {
        // The host would bind an unbound listener to the wildcard address.
        const auto [name, name_errno] = descriptor->socket->GetSockName();
        if (name_errno != Network::Errno::SUCCESS || name.portno == 0) {
            const Network::SockAddrIn loopback{
                .family = Network::Domain::INET, .ip = {127, 0, 0, 1}, .portno = 0};
            if (const auto bind_errno = descriptor->socket->Bind(loopback);
                bind_errno != Network::Errno::SUCCESS) {
                return Translate(bind_errno);
            }
        }
    }
    return Translate(descriptor->socket->Listen(backlog));
}

std::pair<s32, Errno> BSD_USA::FcntlImpl(s32 fd, FcntlCmd cmd, s32 arg) {
    // An eventfd has the same flags as a socket.
    const auto descriptor = CopyDescriptor(fd);
    if (!descriptor) {
        return {-1, Errno::BADF};
    }

    switch (cmd) {
    case FcntlCmd::GETFL:
        ASSERT(arg == 0);
        return {descriptor->flags, Errno::SUCCESS};
    case FcntlCmd::SETFL: {
        const bool enable = (arg & Network::FLAG_O_NONBLOCK) != 0;
        if (descriptor->socket) {
            const Errno bsd_errno = Translate(descriptor->socket->SetNonBlock(enable));
            if (bsd_errno != Errno::SUCCESS) {
                return {-1, bsd_errno};
            }
        }
        std::scoped_lock lock{file_descriptors_mutex};
        if (FileDescriptor* const current = FindDescriptor(fd);
            current != nullptr && current->state == descriptor->state) {
            current->flags = arg;
        }
        return {0, Errno::SUCCESS};
    }
    default:
        UNIMPLEMENTED_MSG("Unimplemented cmd={}", cmd);
        return {-1, Errno::SUCCESS};
    }
}

Errno BSD_USA::GetSockOptImpl(s32 fd, u32 level, OptName optname, std::vector<u8>& optval) {
    const auto descriptor = CopySocketDescriptor(fd);
    if (!descriptor) {
        return Errno::BADF;
    }

    Network::SocketBase* const socket = descriptor->socket.get();

    if (level != static_cast<u32>(SocketLevel::SOCKET) || optname != OptName::ERROR_) {
        // gRPC sets TCP_NODELAY and SO_REUSEADDR on a new connection's socket, reads them back and gives the socket up
        // unless they are set (upstream found it too).
        DescriptorState& state = *descriptor->state;
        std::scoped_lock lock{state.options_mutex};
        const auto option = state.options.find({level, static_cast<u32>(optname)});
        if (option == state.options.end()) {
            LOG_WARNING(Service, "(STUBBED) getsockopt level={:#x} optname={:#x} was never set", level, optname);
            return Errno::SUCCESS;
        }
        optval.resize((std::min)(optval.size(), option->second.size()));
        std::copy_n(option->second.begin(), optval.size(), optval.begin());
        return Errno::SUCCESS;
    }

    auto [pending_err, getsockopt_err] = socket->GetPendingError();
    if (getsockopt_err == Network::Errno::SUCCESS) {
        Errno translated_pending_err = Translate(pending_err);
        ASSERT_OR_EXECUTE_MSG(
            optval.size() == sizeof(Errno), { return Errno::INVAL; },
            "Incorrect getsockopt option size");
        optval.resize(sizeof(Errno));
        PutValue(optval, translated_pending_err);
    }
    return Translate(getsockopt_err);
}

Errno BSD_USA::SetSockOptImpl(s32 fd, u32 level, OptName optname, std::span<const u8> optval) {
    const auto descriptor = CopySocketDescriptor(fd);
    if (!descriptor) {
        return Errno::BADF;
    }

    {
        std::scoped_lock lock{descriptor->state->options_mutex};
        descriptor->state->options[{level, static_cast<u32>(optname)}] = {optval.begin(), optval.end()};
    }

    if (level != static_cast<u32>(SocketLevel::SOCKET)) {
        LOG_WARNING(Service, "(STUBBED) setsockopt with level={}, optname={}", level, optname);
        return Errno::SUCCESS;
    }
    if (optname == OptName::NN_LINGER || optname == OptName::NN_SHUTDOWN_EXEMPT) {
        return Errno::SUCCESS; // what happens to the socket when the console sleeps or the program ends
    }

    Network::SocketBase* const socket = descriptor->socket.get();

    if (optname == OptName::LINGER) {
        ASSERT(optval.size() == sizeof(Linger));
        auto linger = GetValue<Linger>(optval);
        ASSERT(linger.onoff == 0 || linger.onoff == 1);

        return Translate(socket->SetLinger(linger.onoff != 0, linger.linger));
    }

    ASSERT(optval.size() == sizeof(u32));
    auto value = GetValue<u32>(optval);

    switch (optname) {
    case OptName::REUSEADDR:
        ASSERT(value == 0 || value == 1);
        return Translate(socket->SetReuseAddr(value != 0));
    case OptName::KEEPALIVE:
        ASSERT(value == 0 || value == 1);
        return Translate(socket->SetKeepAlive(value != 0));
    case OptName::BROADCAST:
        ASSERT(value == 0 || value == 1);
        return Translate(socket->SetBroadcast(value != 0));
    case OptName::SNDBUF:
        return Translate(socket->SetSndBuf(value));
    case OptName::RCVBUF:
        return Translate(socket->SetRcvBuf(value));
    case OptName::SNDTIMEO:
        return Translate(socket->SetSndTimeo(value));
    case OptName::RCVTIMEO:
        return Translate(socket->SetRcvTimeo(value));
    case OptName::NOSIGPIPE:
        LOG_WARNING(Service, "(STUBBED) setting NOSIGPIPE to {}", value);
        return Errno::SUCCESS;
    default:
        UNIMPLEMENTED_MSG("Unimplemented optname={}", optname);
        return Errno::SUCCESS;
    }
}

Errno BSD_USA::ShutdownImpl(s32 fd, s32 how) {
    const auto descriptor = CopySocketDescriptor(fd);
    if (!descriptor) {
        return Errno::BADF;
    }
    const Network::ShutdownHow host_how = Translate(static_cast<ShutdownHow>(how));
    return Translate(descriptor->socket->Shutdown(host_how));
}

std::pair<s32, Errno> BSD_USA::RecvFromImpl(const FileDescriptor& descriptor, u32 flags,
                                            std::vector<u8>& message, std::vector<u8>& addr) {
    Network::SockAddrIn addr_in{};
    Network::SockAddrIn* p_addr_in = nullptr;
    if (descriptor.is_connection_based) {
        // Connection based file descriptors (e.g. TCP) zero addr
        addr.clear();
    } else {
        p_addr_in = &addr_in;
    }

    const auto [ret, bsd_errno] =
        Translate(descriptor.socket->RecvFrom(flags, message, p_addr_in));

    if (p_addr_in) {
        if (ret < 0) {
            addr.clear();
        } else {
            ASSERT(addr.size() >= 16);
            const SockAddrIn result = Translate(addr_in);
            PutValue(addr, result);
        }
    }

    return {ret, bsd_errno};
}

std::pair<s32, Errno> BSD_USA::SendImpl(s32 fd, u32 flags, std::span<const u8> message) {
    const auto descriptor = CopySocketDescriptor(fd);
    if (!descriptor) {
        return {-1, Errno::BADF};
    }
    return Translate(descriptor->socket->Send(message, flags));
}

std::pair<s32, Errno> BSD_USA::SendToImpl(s32 fd, u32 flags, std::span<const u8> message,
                                      std::span<const u8> addr) {
    const auto descriptor = CopySocketDescriptor(fd);
    if (!descriptor) {
        return {-1, Errno::BADF};
    }

    Network::SockAddrIn addr_in;
    Network::SockAddrIn* p_addr_in = nullptr;
    if (!addr.empty()) {
        ASSERT(addr.size() >= 16);
        auto guest_addr_in = GetValue<SockAddrIn>(addr);
        addr_in = Translate(guest_addr_in);
        p_addr_in = &addr_in;
        if (LoopbackOnly(descriptor->is_connection_based) && !IsLoopback(addr_in)) {
            return {-1, Errno::NETUNREACH};
        }
    }

    return Translate(descriptor->socket->SendTo(flags, message, p_addr_in));
}

Errno BSD_USA::CloseImpl(s32 fd) {
    FileDescriptor descriptor;
    bool was_closed;
    {
        // The slot is freed first, so nothing new starts on the socket, and of two threads that
        // close it only one closes the host socket.
        std::scoped_lock lock{file_descriptors_mutex};
        if (fd < 0 || fd >= static_cast<s32>(MAX_FD) || !file_descriptors[fd]) {
            LOG_ERROR(Service, "File descriptor handle={} is not allocated", fd);
            return Errno::BADF;
        }
        descriptor = std::move(*file_descriptors[fd]);
        file_descriptors[fd].reset();
        was_closed = descriptor.state->closed.exchange(true);
        descriptor.state->changes.fetch_add(1, std::memory_order_release);
    }

    LOG_INFO(Service, "Close {} fd={}", descriptor.event_fd ? "eventfd" : "socket", fd);

    // The calls that wait on it are tried again, and the notifier's host poll lets go of it.
    notifier->NotifyChange(descriptor.socket.get());
    if (!descriptor.socket || was_closed) {
        return Errno::SUCCESS;
    }
    return Translate(descriptor.socket->Close());
}

std::variant<s32, Errno> BSD_USA::DuplicateSocketImpl(s32 fd) {
    auto descriptor = CopySocketDescriptor(fd);
    if (!descriptor) {
        return Errno::BADF;
    }
    const s32 new_fd = AddDescriptor(std::move(*descriptor));
    if (new_fd < 0) {
        return Errno::MFILE;
    }
    return new_fd;
}

std::optional<std::shared_ptr<Network::SocketBase>> BSD_USA::GetSocket(s32 fd) {
    auto descriptor = CopySocketDescriptor(fd);
    if (!descriptor) {
        return std::nullopt;
    }
    return std::move(descriptor->socket);
}

s32 BSD_USA::AddDescriptor(FileDescriptor&& descriptor) {
    std::scoped_lock lock{file_descriptors_mutex};
    for (s32 fd = 0; fd < static_cast<s32>(file_descriptors.size()); ++fd) {
        if (!file_descriptors[fd]) {
            file_descriptors[fd] = std::move(descriptor);
            return fd;
        }
    }
    LOG_ERROR(Service, "No more file descriptors available");
    return -1;
}

BSD_USA::FileDescriptor* BSD_USA::FindDescriptor(s32 fd) noexcept {
    if (fd < 0 || fd >= static_cast<s32>(MAX_FD) || !file_descriptors[fd] ||
        file_descriptors[fd]->state->closed) {
        return nullptr;
    }
    return &*file_descriptors[fd];
}

std::optional<BSD_USA::FileDescriptor> BSD_USA::CopyDescriptor(s32 fd) {
    std::scoped_lock lock{file_descriptors_mutex};
    const FileDescriptor* const descriptor = FindDescriptor(fd);
    if (descriptor == nullptr) {
        LOG_ERROR(Service, "File descriptor handle={} is not open", fd);
        return std::nullopt;
    }
    return *descriptor;
}

std::optional<BSD_USA::FileDescriptor> BSD_USA::CopySocketDescriptor(s32 fd) {
    auto descriptor = CopyDescriptor(fd);
    if (descriptor && !descriptor->socket) {
        LOG_WARNING(Service, "File descriptor handle={} has no socket", fd);
        return std::nullopt;
    }
    return descriptor;
}

void BSD_USA::BuildErrnoResponse(HLERequestContext& ctx, Errno bsd_errno) const noexcept {
    IPC::ResponseBuilder rb{ctx, 4};

    rb.Push(ResultSuccess);
    rb.Push<s32>(bsd_errno == Errno::SUCCESS ? 0 : -1);
    rb.PushEnum(bsd_errno);
}

void BSD_USA::OnProxyPacketReceived(const Network::ProxyPacket& packet) {
    std::scoped_lock lock{file_descriptors_mutex};
    for (auto& descriptor : file_descriptors) {
        if (descriptor && descriptor->socket) {
            descriptor->socket->HandleProxyPacket(packet);
        }
    }
}

BSD_USA::BSD_USA(Core::System& system_, const char* name, bool is_user_,
                 std::shared_ptr<PollNotifier> notifier_)
    : ServiceFramework{system_, name}
    , notifier{std::move(notifier_)}
    , is_user{is_user_} {
    // clang-format off
    static const FunctionInfo functions[] = {
        {0, &BSD_USA::RegisterClient, "RegisterClient"},
        {1, &BSD_USA::StartMonitoring, "StartMonitoring"},
        {2, &BSD_USA::Socket, "Socket"},
        {3, &BSD_USA::SocketExempt, "SocketExempt"},
        {4, nullptr, "Open"},
        {5, &BSD_USA::Select, "Select"},
        {6, &BSD_USA::Poll, "Poll"},
        {7, nullptr, "Sysctl"},
        {8, &BSD_USA::Recv, "Recv"},
        {9, &BSD_USA::RecvFrom, "RecvFrom"},
        {10, &BSD_USA::Send, "Send"},
        {11, &BSD_USA::SendTo, "SendTo"},
        {12, &BSD_USA::Accept, "Accept"},
        {13, &BSD_USA::Bind, "Bind"},
        {14, &BSD_USA::Connect, "Connect"},
        {15, &BSD_USA::GetPeerName, "GetPeerName"},
        {16, &BSD_USA::GetSockName, "GetSockName"},
        {17, &BSD_USA::GetSockOpt, "GetSockOpt"},
        {18, &BSD_USA::Listen, "Listen"},
        {19, nullptr, "Ioctl"},
        {20, &BSD_USA::Fcntl, "Fcntl"},
        {21, &BSD_USA::SetSockOpt, "SetSockOpt"},
        {22, &BSD_USA::Shutdown, "Shutdown"},
        {23, nullptr, "ShutdownAllSockets"},
        {24, &BSD_USA::Write, "Write"},
        {25, &BSD_USA::Read, "Read"},
        {26, &BSD_USA::Close, "Close"},
        {27, &BSD_USA::DuplicateSocket, "DuplicateSocket"},
        {28, nullptr, "GetResourceStatistics"},
        {29, &BSD_USA::RecvMMsg, "RecvMMsg"}, //3.0.0+
        {30, &BSD_USA::SendMMsg, "SendMMsg"}, //3.0.0+
        {31, &BSD_USA::CreateEventFd, "EventFd"}, //7.0.0+
        {32, nullptr, "RegisterResourceStatisticsName"}, //7.0.0+
        {33, nullptr, "RegisterClientShared"}, //10.0.0+
        {34, nullptr, "GetSocketStatistics"}, //15.0.0+
        {35, nullptr, "NifIoctl"}, //17.0.0+
        {36, &BSD_USA::Unknown36, "Unknown36"}, //18.0.0+
        {37, nullptr, "Unknown37"}, //18.0.0+
        {38, nullptr, "Unknown38"}, //18.0.0+
        {39, nullptr, "Unknown39"}, //20.0.0+
        {40, nullptr, "Unknown40"}, //20.0.0+
        {41, nullptr, "Unknown41"}, //21.0.0+
        {42, nullptr, "Unknown42"}, //21.0.0+
        {43, nullptr, "Unknown43"}, //21.0.0+
        {200, nullptr, "SetThreadCoreMask"}, //15.0.0+
        {201, nullptr, "GetThreadCoreMask"}, //15.0.0+
    };
    // clang-format on

    RegisterHandlers(functions);

    if (auto room_member = Network::GetRoomMember().lock()) {
        proxy_packet_received = room_member->BindOnProxyPacketReceived(
            [this](const Network::ProxyPacket& packet) { OnProxyPacketReceived(packet); });
    } else {
        LOG_ERROR(Service, "Network isn't initialized");
    }
}

BSD_USA::~BSD_USA() {
    if (auto room_member = Network::GetRoomMember().lock()) {
        room_member->Unbind(proxy_packet_received);
    }
    // What the game left open does not stay for the next one.
    std::scoped_lock lock{file_descriptors_mutex};
    file_descriptors.fill(std::nullopt);
}

std::unique_lock<std::mutex> BSD_USA::LockService() noexcept {
    return {};
}

BSDCFG::BSDCFG(Core::System& system_, const char *name)
    : ServiceFramework{system_, name} {
    // clang-format off
    static const FunctionInfo functions[] = {
        {0, nullptr, "SetIfUp"},
        {1, nullptr, "SetIfUpWithEvent"},
        {2, nullptr, "CancelIf"},
        {3, nullptr, "SetIfDown"},
        {4, nullptr, "GetIfState"},
        {5, nullptr, "DhcpRenew"},
        {6, nullptr, "AddStaticArpEntry"},
        {7, nullptr, "RemoveArpEntry"},
        {8, nullptr, "LookupArpEntry"},
        {9, nullptr, "LookupArpEntry2"},
        {10, nullptr, "ClearArpEntries"},
        {11, nullptr, "ClearArpEntries2"},
        {12, nullptr, "PrintArpEntries"},
        {13, nullptr, "Unknown13"},
        {14, nullptr, "Unknown14"},
        {15, nullptr, "Unknown15"},
    };
    // clang-format on

    RegisterHandlers(functions);
}

BSDCFG::~BSDCFG() = default;

BSD_NU::BSD_NU(Core::System& system_)
    : ServiceFramework{system_, "bsd:nu"} {
    // clang-format off
    static const FunctionInfo functions[] = {
        {0, nullptr, "CreateUserService"},
    };
    // clang-format on
    RegisterHandlers(functions);
}

BSD_NU::~BSD_NU() = default;

} // namespace Service::Sockets
