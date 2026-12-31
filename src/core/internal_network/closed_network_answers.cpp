// SPDX-FileCopyrightText: Copyright 2026 MacGlantine Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <charconv>
#include <chrono>
#include <optional>
#include <utility>
#include <vector>

#include <fmt/format.h>
#include <nlohmann/json.hpp>
#include <openssl/evp.h>

#include "core/internal_network/closed_network_answers.h"

namespace Network::ClosedNetwork {
namespace {

using nlohmann::json;

constexpr std::string_view PingHost = "phx-ping-nt.fromsoftware-game.net";
constexpr std::string_view SessionCookie = "session-id=";
constexpr s64 AccessTokenSeconds = 60 * 60;
constexpr s64 SessionSeconds = 24 * 60 * 60;
constexpr int PingRegions = 4;

std::string Base64(std::string_view bytes) {
    std::string text((bytes.size() + 2) / 3 * 4 + 1, '\0');
    text.resize(static_cast<size_t>(EVP_EncodeBlock(reinterpret_cast<unsigned char*>(text.data()),
                                                    reinterpret_cast<const unsigned char*>(bytes.data()),
                                                    static_cast<int>(bytes.size()))));
    return text;
}

/// The form of base64 a JWT has.
std::string Base64Url(std::string_view bytes) {
    std::string text = Base64(bytes);
    std::ranges::replace(text, '+', '-');
    std::ranges::replace(text, '/', '_');
    text.erase((std::min)(text.find('='), text.size()));
    return text;
}

std::optional<std::string> FromBase64Url(std::string text) {
    std::ranges::replace(text, '-', '+');
    std::ranges::replace(text, '_', '/');
    const size_t padding = (4 - text.size() % 4) % 4;
    text.append(padding, '=');
    std::string bytes(text.size() / 4 * 3, '\0');
    const int size = EVP_DecodeBlock(reinterpret_cast<unsigned char*>(bytes.data()),
                                     reinterpret_cast<const unsigned char*>(text.data()),
                                     static_cast<int>(text.size()));
    if (size < 0 || static_cast<size_t>(size) < padding) {
        return std::nullopt;
    }
    bytes.resize(static_cast<size_t>(size) - padding); // it counts the padding as zero bytes
    return bytes;
}

template <typename T>
std::optional<T> Number(std::string_view text, int base) {
    T value{};
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value, base);
    if (text.empty() || error != std::errc{} || end != text.data() + text.size()) {
        return std::nullopt;
    }
    return value;
}

/// The account an ID token names, if it is one of ours.
std::optional<u64> AccountOf(std::string_view token) {
    const size_t first = token.find('.');
    const size_t second = first == std::string_view::npos ? first : token.find('.', first + 1);
    if (second == std::string_view::npos) {
        return std::nullopt;
    }
    const auto payload = FromBase64Url(std::string{token.substr(first + 1, second - first - 1)});
    const auto claims = payload ? json::parse(*payload, nullptr, false) : json{};
    if (!claims.is_object() || !claims.contains("sub") || !claims["sub"].is_string()) {
        return std::nullopt;
    }
    return Number<u64>(claims["sub"].get_ref<const std::string&>(), 16);
}

/// The same, for a token somewhere in `value`.
std::optional<u64> AccountIn(const json& value) {
    if (value.is_string()) {
        return AccountOf(value.get_ref<const std::string&>());
    }
    if (value.is_structured()) {
        for (const json& part : value) {
            if (const auto account = AccountIn(part)) {
                return account;
            }
        }
    }
    return std::nullopt;
}

/// The player's number: positive, in 31 bits.
s32 PlayerOf(u64 account) {
    return (std::max)(static_cast<s32>((account ^ (account >> 32)) & 0x7FFFFFFF), 1);
}

// --- Protobuf -------------------------------------------------------------------------------------------------------------

void PutVarint(std::string& out, u64 value) {
    for (; value >= 0x80; value >>= 7) {
        out.push_back(static_cast<char>(value | 0x80));
    }
    out.push_back(static_cast<char>(value));
}

void PutBytes(std::string& out, u32 field, std::string_view bytes) {
    PutVarint(out, field << 3 | 2);
    PutVarint(out, bytes.size());
    out.append(bytes);
}

/// A Timestamp or a Duration.
void PutSeconds(std::string& out, u32 field, s64 seconds) {
    std::string message;
    PutVarint(message, 1 << 3);
    PutVarint(message, static_cast<u64>(seconds));
    PutBytes(out, field, message);
}

std::optional<u64> TakeVarint(std::string_view& in) {
    u64 value = 0;
    for (u32 shift = 0; shift < 64 && !in.empty(); shift += 7) {
        const u8 byte = static_cast<u8>(in.front());
        in.remove_prefix(1);
        value |= static_cast<u64>(byte & 0x7F) << shift;
        if (byte < 0x80) {
            return value;
        }
    }
    return std::nullopt;
}

/// The first `wanted` field of `message` that has bytes (a text or a message), or empty.
std::string_view BytesOf(std::string_view message, u32 wanted) {
    while (!message.empty()) {
        const auto tag = TakeVarint(message);
        if (!tag) {
            return {};
        }
        u64 size = 0;
        switch (*tag & 7) {
        case 0:
            if (!TakeVarint(message)) {
                return {};
            }
            break;
        case 1:
            size = 8;
            break;
        case 2: {
            const auto length = TakeVarint(message);
            if (!length || *length > message.size()) {
                return {};
            }
            if (*tag >> 3 == wanted) {
                return message.substr(0, *length);
            }
            size = *length;
            break;
        }
        case 5:
            size = 4;
            break;
        default:
            return {};
        }
        if (size > message.size()) {
            return {};
        }
        message.remove_prefix(size);
    }
    return {};
}

constexpr u32 InvalidArgument = 3; ///< Of gRPC, as is the next
constexpr u32 Unauthenticated = 16;
constexpr std::string_view Parent = "tenants/";
constexpr std::string_view Users = "/users/";

/// A UserToken: the game reads the user's name in it, at the sign-in and at each renewal, and ends itself if that has not
/// the form tenants/T/users/U. The token for the renewal is this name: all the renewal needs.
std::string UserToken(std::string_view name, u64 account) {
    std::string token;
    PutBytes(token, 1, name);
    PutBytes(token, 2, MakeIdToken(account));
    PutBytes(token, 3, name);
    PutSeconds(token, 4, AccessTokenSeconds);
    return token;
}

/// The game asks some minutes before the token's end. The answer is the token alone, not the user as at the sign-in.
NplnAnswer Renew(std::string_view message) {
    const std::string_view name = BytesOf(message, 2);
    const size_t users = name.find(Users);
    const auto account = name.starts_with(Parent) && users != std::string_view::npos && users > Parent.size()
                             ? Number<u64>(name.substr(users + Users.size()), 16)
                             : std::nullopt;
    if (!account) {
        return {.grpc_status = Unauthenticated, .outcome = Outcome::Refused};
    }
    NplnAnswer answer;
    PutBytes(answer.message, 1, UserToken(name, *account));
    return answer;
}

NplnAnswer SignIn(std::string_view message) {
    const std::string_view tenant = BytesOf(message, 1);
    if (!tenant.starts_with(Parent) || tenant.size() == Parent.size() ||
        tenant.find('/', Parent.size()) != std::string_view::npos) {
        return {.grpc_status = InvalidArgument, .outcome = Outcome::Refused};
    }
    const auto account = AccountOf(BytesOf(BytesOf(message, 3), 1));
    if (!account) {
        return {.grpc_status = Unauthenticated, .outcome = Outcome::Refused};
    }
    const std::string name = fmt::format("{}{}{:016x}", tenant, Users, *account);
    const s64 now = std::chrono::duration_cast<std::chrono::seconds>(
                        std::chrono::system_clock::now().time_since_epoch()).count();
    std::string user;
    PutBytes(user, 1, name);
    PutBytes(user, 2, "player");
    PutSeconds(user, 3, now);
    PutSeconds(user, 4, now);
    NplnAnswer answer;
    PutBytes(answer.message, 1, user);
    PutBytes(answer.message, 2, UserToken(name, *account));
    return answer;
}

// --- The publisher's front end --------------------------------------------------------------------------------------------

/// What stands in every answer of a kind. A key that is missing, at any depth, makes the game refuse the whole answer.
json FixedAnswer(std::string_view question) {
    static const json answers = json::parse(R"({
        "DeleteSession": {}, "Polling": {}, "CheckAlive": {}, "GlobalEventLog": {}, "SystemOptionLog": {},
        "UploadFamilySharingInfo": {}, "UploadGuardITCode": {}, "NotifyCreateSession": {}, "RegisterOfferingRanking": {},
        "RegisterPlayerInfo": {}, "UploadPlaylog": {}, "CancelMatchingTicket": {},
        "GetLoginPlayerState": {"login_player_states": []},
        "GetAnnounceMessageList": {"to_all_msg": [], "to_player_msg": []},
        "GetIngameNotifications": {"notifications": []},
        "UpdateLoginPlayerCharacter": {"new_character_id": 0},
        "GetPlayerRank": {"rank": 0, "point": 0, "lower_limit_point": 0, "upper_limit_point": 0, "promotion_chance_count": 0},
        "GetPlayerRankList": {"verify_multiple_login_result": "OK", "rank_infos": [], "login_player_states": []},
        "GetRankRuleMaster": {"rank_rule_master": []},
        "GetNeighborMatchingRegionMaster": {"matching_region_groups": []},
        "GetRankingByRank": {"ranking_list": []},
        "GetRanking": {"ranking": {"player_id": 0, "score": 0, "display_data": "", "display_rank": 0, "index_rank": 0}},
        "GetRankingPlayerInfo": {"player_detail_data": "", "display_user_id": ""},
        "GetGrantedRewards": {"server_reward_ids": []},
        "GetBotPlayerInfo": {"player_detail_data": ""},
        "RegisterReport": {"report_id": 0}
    })");
    const auto answer = answers.find(question);
    return answer != answers.end() ? *answer : json{};
}

json SignedPlayer(s32 player) {
    return {{"player_id_document", Base64(json{{"player_id", player}}.dump())},
            {"signature_base64", Base64(std::string(64, '\0'))}};
}

/// The content of the answer to `question`, null if we do not know it.
json AnswerContent(std::string_view question, s32 player) {
    if (question == "CreateSession") {
        const std::string id = fmt::format("{:010}", player);
        return {{"player_id", player},
                {"player_id_with_signature", SignedPlayer(player)},
                {"display_user_id", id},
                {"user_id", id},
                {"client_ip", "127.0.0.1"},
                {"redirect_addr", ""},
                {"required_relogin_sec", SessionSeconds},
                {"environment_name", "local"},
                {"show_environment_name_in_lobby", false}};
    }
    if (question == "GetPingServerUrls") {
        json servers = json::array();
        for (int region = 0; region < PingRegions; ++region) {
            servers.push_back({{"matching_region_id", region},
                               {"ping_server_url", fmt::format("https://{}/", PingHost)}});
        }
        return {{"ping_servers", servers}};
    }
    if (question == "ServerPing") {
        return {{"millisecond", std::chrono::duration_cast<std::chrono::milliseconds>(
                                    std::chrono::system_clock::now().time_since_epoch()).count()}};
    }
    if (question == "GetSignedPlayerID") {
        return {{"player_id_with_signature", SignedPlayer(player)}};
    }
    if (question == "HasPlayerGrantedRewards") {
        return {{"player_id", player}, {"reward_infos", json::array()}};
    }
    return FixedAnswer(question);
}

/// A name as it may stand in the log: printable, not endless, without what follows a '?'.
std::string LogName(std::string_view name) {
    std::string result{name.substr(0, (std::min<size_t>)(name.find('?'), 120))};
    std::ranges::replace_if(result, [](char c) { return c < ' ' || c > '~'; }, '.');
    return result;
}

/// The keys of an object, with those inside it in braces.
std::string KeysOf(const json& value, int depth = 3) {
    std::string keys;
    if (value.is_object() && depth > 0) {
        for (const auto& item : value.items()) {
            keys += (keys.empty() ? "" : ",") + LogName(item.key());
            if (const std::string inner = KeysOf(item.value(), depth - 1); !inner.empty()) {
                keys += "{" + inner + "}";
            }
            if (keys.size() > 600) {
                return keys + ",...";
            }
        }
    }
    return keys;
}

PublisherAnswer Refuse(PublisherAnswer answer, u32 status, std::string_view error) {
    // Any status but 200 comes with an error's name as a bare JSON text.
    answer.status = status;
    answer.body = json(error).dump();
    answer.outcome = Outcome::Refused;
    return answer;
}

std::optional<s32> PlayerOfSession(std::string_view cookie) {
    const size_t start = cookie.find(SessionCookie);
    if (start == std::string_view::npos) {
        return std::nullopt;
    }
    cookie.remove_prefix(start + SessionCookie.size());
    return Number<s32>(cookie.substr(0, cookie.find(';')), 10);
}

} // Anonymous namespace

std::string MakeIdToken(u64 account_id) {
    return fmt::format("{}.{}.", Base64Url(R"({"alg":"none"})"),
                       Base64Url(fmt::format(R"({{"sub":"{:016x}"}})", account_id)));
}

NplnAnswer AnswerNpln(std::string_view path, std::string_view message) {
    if (path == "/nn.npln.auth.v1.Auth/IssuePrearrangedUserToken") {
        return SignIn(message);
    }
    if (path == "/nn.npln.auth.v1.Auth/RefreshToken") {
        return Renew(message);
    }
    if (path == "/nn.npln.friends.v1.Friends/SubscribeFriendUsers") {
        return {.stays_open = true}; // one empty message: no friends
    }
    return {.outcome = Outcome::Empty};
}

PublisherAnswer AnswerPublisher(const PublisherRequest& request) {
    PublisherAnswer answer;
    answer.name = LogName(request.method) + " " + LogName(request.path);
    const auto session = PlayerOfSession(request.cookie);
    answer.has_session = session.has_value();
    if (request.host.starts_with(PingHost)) {
        answer.name = "ping " + answer.name;
        answer.body = "{}";
        return answer;
    }

    const json body = json::parse(request.body, nullptr, false);
    answer.keys = KeysOf(body);
    if (!body.is_object()) {
        return Refuse(std::move(answer), 400, "INVALID");
    }
    if (request.path == "/redirect") {
        answer.body = R"({"response":{"redirect":"nochange"}})"; // everything stays on this host
        return answer;
    }

    // Every other question comes to /frontend/ and has its name in it.
    constexpr std::string_view Prefix = "Request";
    constexpr std::string_view Suffix = "Params";
    const auto type = body.find("type");
    const auto value = body.find("value");
    if (type == body.end() || !type->is_string() || value == body.end()) {
        return Refuse(std::move(answer), 400, "INVALID");
    }
    const std::string_view name = type->get_ref<const std::string&>();
    answer.name = LogName(name);
    answer.keys = KeysOf(*value);
    if (!name.starts_with(Prefix) || !name.ends_with(Suffix) || name.size() <= Prefix.size() + Suffix.size()) {
        return Refuse(std::move(answer), 400, "INVALID");
    }
    const std::string_view question = name.substr(Prefix.size(), name.size() - Prefix.size() - Suffix.size());

    s32 player = session.value_or(1);
    if (question == "CreateSession") {
        const auto account = AccountIn(*value);
        if (!account) {
            return Refuse(std::move(answer), 401, "LOGIN_REQUIRED");
        }
        player = PlayerOf(*account);
        answer.cookie = fmt::format("{}{}; Path=/", SessionCookie, player);
    }
    const json content = AnswerContent(question, player);
    if (content.is_null()) {
        return Refuse(std::move(answer), 400, "INVALID");
    }
    answer.body = json{{"type", fmt::format("Response{}{}", question, Suffix)}, {"value", content}}.dump();
    return answer;
}

} // namespace Network::ClosedNetwork
