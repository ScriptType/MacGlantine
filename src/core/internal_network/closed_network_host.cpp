// SPDX-FileCopyrightText: Copyright 2026 MacGlantine Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <array>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <fcntl.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <nghttp2/nghttp2.h>
#include <openssl/err.h>
#include <openssl/ssl.h>

#include "common/logging.h"
#include "common/thread.h"
#include "core/internal_network/closed_network_answers.h"
#include "core/internal_network/closed_network_host.h"
#include "core/internal_network/closed_network_identity.h"
#include "core/internal_network/sockets.h"

namespace Network::ClosedNetwork {
namespace {

using Clock = std::chrono::steady_clock;

constexpr size_t MaxHead = 64 * 1024;       ///< Of an HTTP/1.1 request, up to its empty line
constexpr size_t MaxBody = 4 * 1024 * 1024; ///< Of a request
constexpr size_t MaxQueued = 256 * 1024;    ///< Output taken from HTTP/2 before TLS has sent it
constexpr int SocketBuffer = 256 * 1024;
constexpr auto Silence = std::chrono::seconds{5}; ///< After which a connection without a first byte is worth a warning

const Server& Npln = Servers[1];

template <auto Free>
struct Deleter {
    void operator()(auto* object) const {
        Free(object);
    }
};
using Tls = std::unique_ptr<SSL, Deleter<SSL_free>>;
using TlsContext = std::unique_ptr<SSL_CTX, Deleter<SSL_CTX_free>>;
using Http2 = std::unique_ptr<nghttp2_session, Deleter<nghttp2_session_del>>;

long long MsSince(Clock::time_point start) {
    return std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - start).count();
}

std::string_view NameOf(Outcome outcome) {
    switch (outcome) {
    case Outcome::Answered:
        return "answered";
    case Outcome::Empty:
        return "EMPTY";
    default:
        return "REFUSED";
    }
}

std::string Lower(std::string_view text) {
    std::string result{text};
    std::ranges::transform(result, result.begin(), [](char c) {
        return c >= 'A' && c <= 'Z' ? static_cast<char>(c - 'A' + 'a') : c;
    });
    return result;
}

std::string_view Trim(std::string_view text) {
    while (!text.empty() && (text.front() == ' ' || text.front() == '\t')) {
        text.remove_prefix(1);
    }
    while (!text.empty() && (text.back() == ' ' || text.back() == '\t')) {
        text.remove_suffix(1);
    }
    return text;
}

/// Fit for one line of the log.
std::string Printable(std::string_view text) {
    std::string result{text.substr(0, 160)};
    std::ranges::replace_if(result, [](char c) { return c < ' ' || c > '~'; }, '.');
    return result;
}

/// What was asked, by name.
class Ledger {
public:
    void Note(const Server& server, u64 connection, std::string_view text, std::string_view keys,
              size_t size, std::string_view outcome) {
        const std::string name = Printable(text);
        const auto now = Clock::now();
        auto& sum = sums[std::string{server.domain} + " " + name];
        if (sum.count != 0) {
            const auto gap = std::chrono::duration_cast<std::chrono::milliseconds>(now - sum.last).count();
            sum.shortest_ms = sum.count == 1 ? gap : (std::min)(sum.shortest_ms, gap);
            sum.longest_ms = (std::max)(sum.longest_ms, gap);
        }
        sum.last = now;
        ++sum.count;
        ++sum.outcomes[std::string{outcome}];
        LOG_INFO(Network, "closed network: #{} {} {} keys=[{}] {} bytes {}", connection,
                 server.domain, name, keys, size, outcome);
    }

    ~Ledger() {
        for (const auto& [name, sum] : sums) {
            std::string outcomes;
            for (const auto& [outcome, count] : sum.outcomes) {
                outcomes += fmt::format(" {}={}", outcome, count);
            }
            LOG_INFO(Network, "closed network: sum {}: {} times,{}, {} to {} ms apart", name,
                     sum.count, outcomes, sum.shortest_ms, sum.longest_ms);
        }
        if (sums.empty()) {
            LOG_INFO(Network, "closed network: sum: nothing was asked");
        }
    }

private:
    struct Sum {
        u64 count{};
        std::map<std::string, u64> outcomes;
        Clock::time_point last;
        long long shortest_ms{};
        long long longest_ms{};
    };
    std::map<std::string, Sum> sums;
};

/// A request of HTTP/2 and what is sent for it.
struct Stream {
    std::string path;
    std::string body;
    std::string answer; ///< Not yet sent
    bool stays_open{};
    bool noted{}; ///< It is in the ledger
    bool long_lived{}; ///< Its end is worth a line, too
    Clock::time_point opened = Clock::now();
};

struct Connection {
    u64 number{};
    const Server* server{};
    int fd = -1;
    Tls tls;
    Clock::time_point opened = Clock::now();
    bool spoke{};       ///< Its first byte came
    bool warned{};      ///< That it did not
    bool ready{};       ///< The TLS handshake is done
    bool wants_write{}; ///< TLS waits for room in the socket
    bool last_answer{}; ///< Closes once `output` is sent
    bool finished{};    ///< Our side is closed, the guest's end is awaited
    bool continued{};   ///< "100 Continue" was sent for the request being read
    std::string input; ///< HTTP/1.1 not yet read
    std::string output;
    Ledger* ledger{};
    std::map<s32, Stream> streams;
    Http2 http2;                    ///< Last: its end still calls back into the rest

    Connection() = default;
    Connection(Connection&&) = delete;
    ~Connection() {
        for (const auto& [id, stream] : streams) {
            NoteUnanswered(stream);
        }
        http2.reset();
        tls.reset();
        close(fd);
    }

    /// A question that never came to its end, as one kept open by the game does.
    void NoteUnanswered(const Stream& stream) {
        if (!stream.noted) {
            ledger->Note(*server, number, stream.path, "", stream.body.size(), "UNFINISHED");
        }
    }
};

// --- NPLN: gRPC over HTTP/2 -----------------------------------------------------------------------------------------------

nghttp2_nv Header(std::string_view name, std::string_view value) {
    return {reinterpret_cast<uint8_t*>(const_cast<char*>(name.data())),
            reinterpret_cast<uint8_t*>(const_cast<char*>(value.data())), name.size(), value.size(),
            NGHTTP2_NV_FLAG_NONE};
}

/// Hands the answer's bytes to HTTP/2. After the last one come the trailers with the status, or nothing yet.
nghttp2_ssize ReadAnswer(nghttp2_session* session, s32 id, uint8_t* out, size_t size, uint32_t* flags,
                         nghttp2_data_source* source, void*) {
    auto& stream = *static_cast<Stream*>(source->ptr);
    const size_t part = (std::min)(size, stream.answer.size());
    std::copy_n(stream.answer.data(), part, out);
    stream.answer.erase(0, part);
    if (stream.answer.empty()) {
        if (!stream.stays_open) {
            const std::array trailers{Header("grpc-status", "0")};
            *flags |= NGHTTP2_DATA_FLAG_EOF | NGHTTP2_DATA_FLAG_NO_END_STREAM;
            nghttp2_submit_trailer(session, id, trailers.data(), trailers.size());
        } else if (part == 0) {
            return NGHTTP2_ERR_DEFERRED; // until the client ends it
        }
    }
    return static_cast<nghttp2_ssize>(part);
}

void AnswerGrpc(Connection& connection, s32 id, Stream& stream) {
    // A message has five bytes before it: not compressed, and its size.
    constexpr size_t Prefix = 5;
    NplnAnswer answer{.grpc_status = 13, .outcome = Outcome::Refused}; // "internal": no whole message
    const std::string_view body = stream.body;
    const auto byte = [&](size_t i) { return static_cast<u32>(static_cast<u8>(body[i])); };
    if (body.size() >= Prefix && byte(0) == 0 &&
        (byte(1) << 24 | byte(2) << 16 | byte(3) << 8 | byte(4)) == body.size() - Prefix) {
        answer = AnswerNpln(stream.path, body.substr(Prefix));
    }
    connection.ledger->Note(*connection.server, connection.number, stream.path, "", stream.body.size(),
                            NameOf(answer.outcome));
    stream.noted = true;

    const std::string status = std::to_string(answer.grpc_status);
    const std::array headers{Header(":status", "200"), Header("content-type", "application/grpc"),
                             Header("grpc-status", status)};
    if (answer.grpc_status != 0) {
        // The whole answer is one block of headers.
        nghttp2_submit_response2(connection.http2.get(), id, headers.data(), headers.size(), nullptr);
        return;
    }
    if (answer.stays_open) {
        // One subscription of a kind is enough. The game makes a new one each minute; should it leave the old ones open,
        // they would fill the connection.
        for (auto& [other_id, other] : connection.streams) {
            if (other.stays_open && other.path == stream.path) {
                other.stays_open = false;
                nghttp2_session_resume_data(connection.http2.get(), other_id);
            }
        }
    }
    const size_t size = answer.message.size();
    stream.stays_open = stream.long_lived = answer.stays_open;
    stream.answer = {'\0', static_cast<char>(size >> 24), static_cast<char>(size >> 16),
                     static_cast<char>(size >> 8), static_cast<char>(size)};
    stream.answer += answer.message;
    const nghttp2_data_provider2 provider{{.ptr = &stream}, ReadAnswer};
    nghttp2_submit_response2(connection.http2.get(), id, headers.data(), headers.size() - 1, &provider);
}

Http2 MakeHttp2(Connection& connection) {
    nghttp2_session_callbacks* callbacks{};
    if (nghttp2_session_callbacks_new(&callbacks) != 0) {
        return nullptr;
    }
    const std::unique_ptr<nghttp2_session_callbacks, Deleter<nghttp2_session_callbacks_del>> owner{callbacks};
    nghttp2_session_callbacks_set_on_begin_headers_callback(
        callbacks, [](nghttp2_session*, const nghttp2_frame* frame, void* user) {
            if (frame->hd.type == NGHTTP2_HEADERS && frame->headers.cat == NGHTTP2_HCAT_REQUEST) {
                static_cast<Connection*>(user)->streams.try_emplace(frame->hd.stream_id);
            }
            return 0;
        });
    nghttp2_session_callbacks_set_on_header_callback(
        callbacks, [](nghttp2_session*, const nghttp2_frame* frame, const uint8_t* name,
                      size_t name_size, const uint8_t* value, size_t value_size, uint8_t, void* user) {
            auto& streams = static_cast<Connection*>(user)->streams;
            const auto stream = streams.find(frame->hd.stream_id);
            if (stream != streams.end() &&
                std::string_view{reinterpret_cast<const char*>(name), name_size} == ":path") {
                stream->second.path.assign(reinterpret_cast<const char*>(value), value_size);
            }
            return 0;
        });
    nghttp2_session_callbacks_set_on_data_chunk_recv_callback(
        callbacks, [](nghttp2_session* session, uint8_t, s32 id, const uint8_t* data, size_t size,
                      void* user) {
            auto& self = *static_cast<Connection*>(user);
            const auto stream = self.streams.find(id);
            if (stream == self.streams.end() || stream->second.noted) {
                return 0;
            }
            if (stream->second.body.size() + size > MaxBody) {
                stream->second.noted = true;
                self.ledger->Note(*self.server, self.number, stream->second.path, "",
                                  stream->second.body.size() + size, "REFUSED");
                nghttp2_submit_rst_stream(session, NGHTTP2_FLAG_NONE, id, NGHTTP2_ENHANCE_YOUR_CALM);
                return 0;
            }
            stream->second.body.append(reinterpret_cast<const char*>(data), size);
            return 0;
        });
    nghttp2_session_callbacks_set_on_frame_recv_callback(
        callbacks, [](nghttp2_session*, const nghttp2_frame* frame, void* user) {
            auto& self = *static_cast<Connection*>(user);
            if ((frame->hd.type != NGHTTP2_HEADERS && frame->hd.type != NGHTTP2_DATA) ||
                (frame->hd.flags & NGHTTP2_FLAG_END_STREAM) == 0) {
                return 0;
            }
            if (const auto stream = self.streams.find(frame->hd.stream_id);
                stream != self.streams.end() && !stream->second.noted) {
                AnswerGrpc(self, stream->first, stream->second);
            }
            return 0;
        });
    nghttp2_session_callbacks_set_on_stream_close_callback(
        callbacks, [](nghttp2_session*, s32 id, uint32_t error, void* user) {
            auto& self = *static_cast<Connection*>(user);
            if (const auto stream = self.streams.find(id); stream != self.streams.end()) {
                self.NoteUnanswered(stream->second);
                if (stream->second.long_lived) {
                    LOG_INFO(Network, "closed network: #{} {} {} ended after {} ms {}", self.number,
                             self.server->domain, Printable(stream->second.path), MsSince(stream->second.opened),
                             stream->second.stays_open
                                 ? fmt::format("by the game (HTTP/2 error {})", error)
                                 : "by us, for a newer one");
                }
                self.streams.erase(stream);
            }
            return 0;
        });

    nghttp2_session* session{};
    if (nghttp2_session_server_new(&session, callbacks, &connection) != 0) {
        return nullptr;
    }
    Http2 http2{session};
    constexpr std::array settings{
        nghttp2_settings_entry{NGHTTP2_SETTINGS_MAX_CONCURRENT_STREAMS, 100}};
    if (nghttp2_submit_settings(session, NGHTTP2_FLAG_NONE, settings.data(), settings.size()) != 0) {
        return nullptr;
    }
    return http2;
}

// --- The publisher: JSON over HTTP/1.1 ------------------------------------------------------------------------------------

std::string_view NameOfStatus(u32 status) {
    switch (status) {
    case 200:
        return "OK";
    case 401:
        return "Unauthorized";
    case 411:
        return "Length Required";
    case 413:
        return "Content Too Large";
    case 431:
        return "Request Header Fields Too Large";
    default:
        return "Bad Request";
    }
}

void QueueHttp(Connection& connection, u32 status, std::string_view cookie, std::string_view body, bool only_head) {
    connection.output += fmt::format("HTTP/1.1 {} {}\r\nContent-Type: application/json\r\n"
                                     "Content-Length: {}\r\nConnection: close\r\n",
                                     status, NameOfStatus(status), body.size());
    if (!cookie.empty()) {
        connection.output += fmt::format("Set-Cookie: {}\r\n", cookie);
    }
    connection.output += "\r\n";
    if (!only_head) {
        connection.output += body;
    }
    connection.last_answer = true;
}

/// Reads one request from the input once it is whole. Every answer closes its connection, so there is only one.
void ReadHttp(Connection& connection) {
    if (connection.last_answer) {
        connection.input.clear();
        return;
    }
    const std::string_view input = connection.input;
    const auto refuse = [&](u32 status, std::string_view why) {
        QueueHttp(connection, status, "", "\"INVALID\"", false);
        connection.ledger->Note(*connection.server, connection.number, why, "",
                                connection.input.size(), "REFUSED");
    };
    const size_t head = input.find("\r\n\r\n");
    if (head == std::string_view::npos ? input.size() > MaxHead : head > MaxHead) {
        return refuse(431, "(endless headers)");
    }
    if (head == std::string_view::npos) {
        return;
    }
    size_t line_end = input.find("\r\n");
    const std::string_view first = input.substr(0, line_end);
    const size_t space = first.find(' ');
    const size_t second_space = first.rfind(' ');
    if (space == std::string_view::npos || space == second_space ||
        !first.substr(second_space + 1).starts_with("HTTP/1.")) {
        return refuse(400, "(no HTTP request)");
    }
    PublisherRequest request{.method = std::string{first.substr(0, space)},
                             .path = std::string{first.substr(space + 1, second_space - space - 1)}};
    size_t length = 0;
    bool expects = false;
    while (line_end < head) {
        const size_t start = line_end + 2;
        line_end = input.find("\r\n", start);
        const std::string_view line = input.substr(start, line_end - start);
        const size_t colon = line.find(':');
        if (colon == std::string_view::npos) {
            return refuse(400, "(a header without a colon)");
        }
        const std::string name = Lower(line.substr(0, colon));
        const std::string_view value = Trim(line.substr(colon + 1));
        if (name == "content-length") {
            const auto [end, error] = std::from_chars(value.data(), value.data() + value.size(), length);
            if (error != std::errc{} || end != value.data() + value.size() || length > MaxBody) {
                return refuse(413, "(a body of no usable length)");
            }
        } else if (name == "transfer-encoding") {
            return refuse(411, "(a body in chunks)");
        } else if (name == "expect") {
            expects = Lower(value) == "100-continue";
        } else if (name == "host") {
            request.host = Lower(value);
        } else if (name == "cookie") {
            request.cookie = value;
        }
    }
    const size_t body = head + 4;
    if (input.size() - body < length) {
        if (expects && !connection.continued) {
            connection.continued = true;
            connection.output += "HTTP/1.1 100 Continue\r\n\r\n";
        }
        return;
    }
    request.body = input.substr(body, length);
    const PublisherAnswer answer = AnswerPublisher(request);
    QueueHttp(connection, answer.status, answer.cookie, answer.body, request.method == "HEAD");
    connection.ledger->Note(*connection.server, connection.number,
                            answer.name + (answer.has_session ? " (session)" : ""), answer.keys,
                            length, NameOf(answer.outcome));
    connection.input.clear();
}

} // Anonymous namespace

class Host::Impl {
public:
    Impl() {
        if (pipe(wake.data()) != 0) {
            LOG_ERROR(Network, "closed network: no pipe, its servers do not run");
            return;
        }
        for (const int end : wake) {
            fcntl(end, F_SETFL, O_NONBLOCK);
            fcntl(end, F_SETFD, FD_CLOEXEC);
        }
        thread = std::thread{[this] { Run(); }};
    }

    ~Impl() {
        if (!thread.joinable()) {
            return;
        }
        {
            std::scoped_lock lock{mutex};
            stop = true;
        }
        Wake();
        thread.join();
        close(wake[0]);
        close(wake[1]);
    }

    Errno Connect(SocketBase& socket, const Server& server, const SockAddrIn& address) {
        std::array<int, 2> ends;
        if (!thread.joinable() || socketpair(AF_UNIX, SOCK_STREAM, 0, ends.data()) != 0) {
            return Errno::CONNREFUSED;
        }
        for (const int end : ends) {
            constexpr int on = 1;
            // A write to an end whose other one is gone is an error, not a signal that ends the app.
            setsockopt(end, SOL_SOCKET, SO_NOSIGPIPE, &on, sizeof(on));
            setsockopt(end, SOL_SOCKET, SO_SNDBUF, &SocketBuffer, sizeof(SocketBuffer));
            setsockopt(end, SOL_SOCKET, SO_RCVBUF, &SocketBuffer, sizeof(SocketBuffer));
            fcntl(end, F_SETFD, FD_CLOEXEC);
        }
        fcntl(ends[1], F_SETFL, O_NONBLOCK);
        const SockAddrIn local{Domain::INET, ConsoleAddress, NextPort()};
        const Errno result = socket.Join(ends[0], local, address);
        close(ends[0]);
        if (result != Errno::SUCCESS) {
            close(ends[1]);
            return result;
        }
        {
            std::scoped_lock lock{mutex};
            arrivals.push_back({&server, ends[1]});
        }
        Wake();
        return Errno::SUCCESS;
    }

private:
    struct Arrival {
        const Server* server;
        int fd;
    };

    /// The console's side of a connection has a port of its own, as from a real network.
    u16 NextPort() {
        std::scoped_lock lock{mutex};
        return port = port == 65535 ? u16{49152} : static_cast<u16>(port + 1);
    }

    void Wake() {
        // A full pipe wakes as well as one more byte would.
        [[maybe_unused]] const auto written = write(wake[1], "", 1);
    }

    void Run() {
        Common::SetCurrentThreadName("ClosedNetwork");
        std::list<Connection> connections;
        while (true) {
            std::vector<pollfd> polled{{wake[0], POLLIN, 0}};
            for (const Connection& connection : connections) {
                const bool writes = connection.wants_write;
                polled.push_back({connection.fd, static_cast<short>(POLLIN | (writes ? POLLOUT : 0)), 0});
            }
            if (poll(polled.data(), static_cast<nfds_t>(polled.size()), WatchSilence(connections)) < 0 &&
                errno != EINTR) {
                LOG_ERROR(Network, "closed network: poll failed ({}), its servers stop", errno);
                break;
            }
            size_t place = 0;
            std::erase_if(connections, [&](Connection& connection) {
                return polled[++place].revents != 0 && !Serve(connection);
            });
            if (polled[0].revents != 0) {
                std::array<char, 64> bytes;
                while (read(wake[0], bytes.data(), bytes.size()) > 0) {
                }
            }
            std::vector<Arrival> arrived;
            {
                std::scoped_lock lock{mutex};
                if (stop) {
                    break;
                }
                arrived.swap(arrivals);
            }
            for (const Arrival& arrival : arrived) {
                Connection& connection = connections.emplace_back();
                connection.number = ++opened;
                connection.server = arrival.server;
                connection.fd = arrival.fd;
                connection.ledger = &ledger;
                if (!Prepare(connection)) {
                    connections.pop_back();
                }
            }
        }
        connections.clear();
        std::scoped_lock lock{mutex};
        for (const Arrival& arrival : arrivals) {
            close(arrival.fd);
        }
        arrivals.clear();
    }

    /// Names the connections that say nothing. Returns how long to sleep until the next could be named, or -1 for ever:
    /// the clock wakes this thread only while a connection has not spoken yet.
    static int WatchSilence(std::list<Connection>& connections) {
        const auto now = Clock::now();
        auto next = Clock::duration::max();
        for (Connection& connection : connections) {
            if (connection.spoke || connection.warned) {
                continue;
            }
            const auto left = connection.opened + Silence - now;
            if (left > Clock::duration::zero()) {
                next = (std::min)(next, left);
                continue;
            }
            connection.warned = true;
            LOG_WARNING(Network, "closed network: #{} {} is open but the game has sent NOTHING for {} ms",
                        connection.number, connection.server->domain, MsSince(connection.opened));
        }
        return next == Clock::duration::max()
                   ? -1
                   : static_cast<int>(std::chrono::ceil<std::chrono::milliseconds>(next).count());
    }

    bool Prepare(Connection& connection) {
        LOG_INFO(Network, "closed network: #{} {} accepted", connection.number, connection.server->domain);
        if (!context && !MakeContext()) {
            LOG_ERROR(Network, "closed network: no TLS, #{} is closed", connection.number);
            return false;
        }
        connection.tls.reset(SSL_new(context.get()));
        SSL* const tls = connection.tls.get();
        if (tls == nullptr || SSL_set_fd(tls, connection.fd) != 1) {
            return false;
        }
        SSL_set_app_data(tls, &connection);
        SSL_set_accept_state(tls);
        return Serve(connection);
    }

    bool MakeContext() {
        const auto& identity = GetIdentity();
        TlsContext made{SSL_CTX_new(TLS_server_method())};
        if (!identity || !made ||
            SSL_CTX_set_min_proto_version(made.get(), TLS1_2_VERSION) != 1 ||
            SSL_CTX_use_certificate_ASN1(made.get(), static_cast<int>(identity->certificate.size()),
                                         identity->certificate.data()) != 1 ||
            SSL_CTX_use_PrivateKey_ASN1(EVP_PKEY_RSA, made.get(), identity->key.data(),
                                        static_cast<long>(identity->key.size())) != 1 ||
            SSL_CTX_check_private_key(made.get()) != 1) {
            return false;
        }
        SSL_CTX_set_mode(made.get(), SSL_MODE_ENABLE_PARTIAL_WRITE | SSL_MODE_ACCEPT_MOVING_WRITE_BUFFER);
        SSL_CTX_set_session_cache_mode(made.get(), SSL_SESS_CACHE_OFF);
        SSL_CTX_set_num_tickets(made.get(), 0);
        SSL_CTX_set_alpn_select_cb(
            made.get(),
            [](SSL* tls, const unsigned char** out, unsigned char* out_size, const unsigned char* offered,
               unsigned int offered_size, void*) -> int {
                const auto& connection = *static_cast<const Connection*>(SSL_get_app_data(tls));
                static constexpr std::string_view http2{"\x02h2", 3};
                static constexpr std::string_view http1{"\x08http/1.1", 9};
                const std::string_view ours = connection.server == &Npln ? http2 : http1;
                unsigned char* chosen{};
                if (SSL_select_next_proto(&chosen, out_size,
                                          reinterpret_cast<const unsigned char*>(ours.data()),
                                          static_cast<unsigned int>(ours.size()), offered,
                                          offered_size) != OPENSSL_NPN_NEGOTIATED) {
                    return SSL_TLSEXT_ERR_NOACK;
                }
                *out = chosen;
                return SSL_TLSEXT_ERR_OK;
            },
            nullptr);
        context = std::move(made);
        return true;
    }

    /// Whether TLS only waits for the socket. Anything else ends the connection.
    static bool Waits(Connection& connection, int result) {
        const int error = SSL_get_error(connection.tls.get(), result);
        connection.wants_write |= error == SSL_ERROR_WANT_WRITE;
        return error == SSL_ERROR_WANT_READ || error == SSL_ERROR_WANT_WRITE;
    }

    /// Does what can be done now. Returns false when the connection is over.
    bool Serve(Connection& connection) {
        SSL* const tls = connection.tls.get();
        connection.wants_write = false;
        ERR_clear_error();
        if (!connection.ready) {
            const int result = SSL_do_handshake(tls);
            if (!connection.spoke && BIO_number_read(SSL_get_rbio(tls)) != 0) {
                connection.spoke = true;
                LOG_INFO(Network, "closed network: #{} {} first bytes after {} ms", connection.number,
                         connection.server->domain, MsSince(connection.opened));
            }
            if (result != 1) {
                if (Waits(connection, result)) {
                    return true;
                }
                const unsigned long error = ERR_peek_last_error();
                const char* const reason = error != 0 ? ERR_reason_error_string(error) : nullptr;
                LOG_WARNING(Network, "closed network: #{} {} TLS REFUSED after {} ms: {}",
                            connection.number, connection.server->domain, MsSince(connection.opened),
                            reason != nullptr ? reason : "closed by the game");
                return false;
            }
            if (!Greet(connection)) {
                return false;
            }
        }
        if (!Receive(connection)) {
            LOG_INFO(Network, "closed network: #{} {} closed after {} ms", connection.number,
                     connection.server->domain, MsSince(connection.opened));
            return false;
        }
        return Send(connection);
    }

    bool Greet(Connection& connection) {
        SSL* const tls = connection.tls.get();
        connection.ready = true;
        const unsigned char* protocol{};
        unsigned int size{};
        SSL_get0_alpn_selected(tls, &protocol, &size);
        const std::string alpn{reinterpret_cast<const char*>(protocol), size};
        const char* const host = SSL_get_servername(tls, TLSEXT_NAMETYPE_host_name);
        LOG_INFO(Network, "closed network: #{} {} TLS ok in {} ms, {}, ALPN {}, host {}",
                 connection.number, connection.server->domain, MsSince(connection.opened),
                 SSL_get_version(tls), alpn.empty() ? "none" : alpn,
                 host != nullptr ? Printable(host) : "not named");
        if (connection.server != &Npln) {
            return true;
        }
        if (alpn == "h2") {
            connection.http2 = MakeHttp2(connection);
        }
        return connection.http2 != nullptr;
    }

    static bool Receive(Connection& connection) {
        std::array<char, 16 * 1024> bytes;
        while (true) {
            ERR_clear_error();
            const int size = SSL_read(connection.tls.get(), bytes.data(), static_cast<int>(bytes.size()));
            if (size <= 0) {
                return Waits(connection, size);
            }
            if (connection.http2) {
                if (nghttp2_session_mem_recv2(connection.http2.get(),
                                              reinterpret_cast<const uint8_t*>(bytes.data()),
                                              static_cast<size_t>(size)) < 0) {
                    return false;
                }
            } else {
                connection.input.append(bytes.data(), static_cast<size_t>(size));
                ReadHttp(connection);
            }
        }
    }

    static bool Send(Connection& connection) {
        while (true) {
            while (connection.http2 && connection.output.size() < MaxQueued) {
                const uint8_t* data{};
                const auto size = nghttp2_session_mem_send2(connection.http2.get(), &data);
                if (size < 0) {
                    return false;
                }
                if (size == 0) {
                    break;
                }
                connection.output.append(reinterpret_cast<const char*>(data), static_cast<size_t>(size));
            }
            if (connection.output.empty()) {
                break;
            }
            ERR_clear_error();
            const int sent = SSL_write(connection.tls.get(), connection.output.data(),
                                       static_cast<int>(connection.output.size()));
            if (sent <= 0) {
                return Waits(connection, sent);
            }
            connection.output.erase(0, static_cast<size_t>(sent));
        }
        if (connection.http2 && nghttp2_session_want_read(connection.http2.get()) == 0 &&
            nghttp2_session_want_write(connection.http2.get()) == 0) {
            return false;
        }
        if (connection.last_answer && !connection.finished) {
            connection.finished = true;
            SSL_shutdown(connection.tls.get());
            shutdown(connection.fd, SHUT_WR);
        }
        return true;
    }

    std::array<int, 2> wake{-1, -1};
    std::mutex mutex;
    // Under the mutex.
    std::vector<Arrival> arrivals;
    u16 port = 49151;
    bool stop{};
    // The thread's own.
    u64 opened{};
    TlsContext context;
    Ledger ledger;
    std::thread thread;
};

Host::Host() : impl{std::make_unique<Impl>()} {}
Host::~Host() = default;

Errno Host::Connect(SocketBase& socket, const Server& server, const SockAddrIn& address) {
    return impl->Connect(socket, server, address);
}

} // namespace Network::ClosedNetwork
