// SPDX-FileCopyrightText: Copyright 2026 MacGlantine contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#include "common/start_request.h"

#include <array>
#include <bit>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string_view>
#include <tuple>
#include <type_traits>

#ifndef _WIN32
#include <fcntl.h>
#include <pwd.h>
#include <unistd.h>
#endif
#ifdef __APPLE__
#include <climits>
#include <mach-o/dyld.h>
#include <sys/proc.h>
#include <sys/sysctl.h>
#endif

namespace Common {

namespace {

/// Holds the number, then the record, as hexadecimal text.
constexpr const char* Variable = "GLANTINE_START_REQUEST";
constexpr u32 Magic = 0x51525447; // "GTRQ"
/// Another layout of the record needs another number: an update can have replaced the program.
constexpr u32 Version = 2;
/// macOS starts a program with at most 1 MiB of arguments and environment.
constexpr size_t MaxRecord = size_t{256} << 10;

u32 Checksum(std::span<const u8> data) {
    u32 sum = 2166136261u; // FNV-1a
    for (const u8 byte : data) {
        sum = (sum ^ byte) * 16777619u;
    }
    return sum;
}

class Writer {
public:
    template <typename T>
        requires std::is_arithmetic_v<T>
    void Value(T value) {
        const auto bytes = std::bit_cast<std::array<u8, sizeof(T)>>(value);
        data.insert(data.end(), bytes.begin(), bytes.end());
    }
    void Bytes(std::span<const u8> bytes) {
        Value(static_cast<u64>(bytes.size()));
        data.insert(data.end(), bytes.begin(), bytes.end());
    }
    void Text(std::string_view text) {
        Bytes({reinterpret_cast<const u8*>(text.data()), text.size()});
    }
    std::vector<u8> data;
};

class Reader {
public:
    explicit Reader(std::span<const u8> data_) : data{data_} {}

    template <typename T>
        requires std::is_arithmetic_v<T>
    void Value(T& value) {
        if (!good || data.size() < sizeof(T)) {
            good = false;
            return;
        }
        std::memcpy(&value, data.data(), sizeof(T));
        data = data.subspan(sizeof(T));
    }
    std::span<const u8> Bytes() {
        u64 size{};
        Value(size);
        if (!good || size > data.size()) {
            good = false;
            return {};
        }
        const auto bytes = data.first(static_cast<size_t>(size));
        data = data.subspan(static_cast<size_t>(size));
        return bytes;
    }
    void Text(std::string& text) {
        const auto bytes = Bytes();
        text.assign(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    }
    std::span<const u8> data;
    bool good{true};
};

/// When the process began, in microseconds; 0: there is none, or only what its last thread left. From
/// the kernel's list, which still has a process whose threads are ending: proc_pidinfo does not
/// find it any more while they still write (host case "stuck").
/// `why`, when it is 0: the error, ESRCH when the kernel does not list it, 0 for what is left of an
/// ended one.
u64 ProcessBegan(s32 process, int* why = nullptr) {
    int reason = 0;
#ifdef __APPLE__
    int name[] = {CTL_KERN, KERN_PROC, KERN_PROC_PID, process};
    kinfo_proc info{};
    size_t size = sizeof(info);
    if (process <= 0) {
        reason = EINVAL;
    } else if (sysctl(name, 4, &info, &size, nullptr, 0) != 0) {
        reason = errno;
    } else if (size != sizeof(info)) {
        reason = ESRCH;
    } else if (info.kp_proc.p_stat != SZOMB) {
        const timeval& began = info.kp_proc.p_starttime;
        return static_cast<u64>(began.tv_sec) * 1'000'000 + static_cast<u64>(began.tv_usec);
    }
#endif
    if (why != nullptr) {
        *why = reason;
    }
    return 0;
}

std::string ToHex(std::span<const u8> data) {
    constexpr std::string_view digits = "0123456789abcdef";
    std::string text;
    text.reserve(data.size() * 2);
    for (const u8 byte : data) {
        text += digits[byte >> 4];
        text += digits[byte & 15];
    }
    return text;
}

std::string Digits(u64 number) {
    return ToHex(std::bit_cast<std::array<u8, 8>>(number));
}

std::optional<std::vector<u8>> FromHex(std::string_view text) {
    if (text.size() % 2 != 0 || text.size() / 2 > MaxRecord) {
        return std::nullopt;
    }
    std::vector<u8> data;
    data.reserve(text.size() / 2);
    int high = -1;
    for (const char c : text) {
        const int digit = c >= '0' && c <= '9' ? c - '0' : c >= 'a' && c <= 'f' ? c - 'a' + 10 : -1;
        if (digit < 0) {
            return std::nullopt;
        }
        if (high < 0) {
            high = digit;
        } else {
            data.push_back(static_cast<u8>(high << 4 | digit));
            high = -1;
        }
    }
    return data;
}

} // namespace

std::vector<u8> EncodeStartRequest(const StartRequest& request) {
    Writer body;
    body.Text(request.path);
    body.Value(request.start_type);
    body.Value(request.program_id);
    body.Value(request.applet_id);
    body.Value(request.applet_type);
    body.Value(request.launch_type);
    body.Value(request.program_index);
    body.Value(request.previous_program_index);
    body.Value(request.cabinet_mode);
    body.Value(static_cast<u64>(request.user_channel.size()));
    for (const auto& entry : request.user_channel) {
        body.Bytes(entry);
    }
    body.Value(request.full_screen);
    body.Text(request.notice);
    body.Value(request.graphics_fault);
    body.Value(request.key_live_offset);
    body.Value(request.key_script_next);
    body.Value(request.ui_script_next);
    body.Value(request.starter);
    body.Value(request.starter_began);
    body.Value(request.number);

    Writer record;
    record.Value(Magic);
    record.Value(Version);
    record.Value(Checksum(body.data));
    record.Bytes(body.data);
    return std::move(record.data);
}

std::optional<StartRequest> DecodeStartRequest(std::span<const u8> record) {
    Reader head{record};
    u32 magic{};
    u32 version{};
    u32 checksum{};
    head.Value(magic);
    head.Value(version);
    head.Value(checksum);
    const auto content = head.Bytes();
    if (!head.good || !head.data.empty() || magic != Magic || version != Version ||
        checksum != Checksum(content)) {
        return std::nullopt;
    }
    Reader body{content};
    StartRequest request;
    body.Text(request.path);
    body.Value(request.start_type);
    body.Value(request.program_id);
    body.Value(request.applet_id);
    body.Value(request.applet_type);
    body.Value(request.launch_type);
    body.Value(request.program_index);
    body.Value(request.previous_program_index);
    body.Value(request.cabinet_mode);
    u64 entries{};
    body.Value(entries);
    for (u64 i = 0; i < entries && body.good; ++i) {
        const auto entry = body.Bytes();
        request.user_channel.emplace_back(entry.begin(), entry.end());
    }
    body.Value(request.full_screen);
    body.Text(request.notice);
    body.Value(request.graphics_fault);
    body.Value(request.key_live_offset);
    body.Value(request.key_script_next);
    body.Value(request.ui_script_next);
    body.Value(request.starter);
    body.Value(request.starter_began);
    body.Value(request.number);
    if (!body.good || !body.data.empty()) {
        return std::nullopt;
    }
    return request;
}

std::vector<std::pair<std::string, std::string>> StartEnvironment(
    const std::vector<std::string>& own, StartRequest request) {
#ifndef _WIN32
    request.starter = getpid();
    request.starter_began = ProcessBegan(request.starter);
#endif
    const std::vector<u8> record = EncodeStartRequest(request);
    if (record.size() > MaxRecord) {
        return {};
    }
    std::vector<std::pair<std::string, std::string>> environment;
    for (const std::string_view entry : own) {
        const auto equals = entry.find('=');
        const std::string_view name = entry.substr(0, equals);
        // What launchd and AppKit gave this process for itself.
        if (equals == std::string_view::npos || name.empty() || name.starts_with("XPC_") ||
            name.starts_with("__") || name == Variable) {
            continue;
        }
        environment.emplace_back(name, entry.substr(equals + 1));
    }
    environment.emplace_back(Variable, Digits(request.number) + ToHex(record));
    return environment;
}

bool StartRequestPresent() {
    return std::getenv(Variable) != nullptr;
}

TakenRequest TakeStartRequest() {
#ifdef _WIN32
    return {};
#else
    const char* const text = std::getenv(Variable);
    if (text == nullptr) {
        return {};
    }
    const std::string_view whole{text};
    const auto number = whole.size() > 16 ? FromHex(whole.substr(0, 16)) : std::nullopt;
    const auto record = number ? FromHex(whole.substr(16)) : std::nullopt;
    unsetenv(Variable);
    auto request = record ? DecodeStartRequest(*record) : std::nullopt;
    TakenRequest taken{.request = std::move(request)};
    if (number) {
        std::memcpy(&taken.number, number->data(), sizeof(taken.number));
    }
    taken.refused = !taken.request || taken.request->number != taken.number;
    if (taken.refused) {
        taken.request.reset();
    }
    return taken;
#endif
}

bool StarterIsGone(const StartRequest& request) {
    // Two looks: a single one that fails must not let two processes at the saves.
    return !ProcessRuns(request.starter, request.starter_began) &&
           !ProcessRuns(request.starter, request.starter_began);
}

namespace {
constexpr const char* NumberFile = "next-start";
constexpr off_t RecordAt = 17; ///< After the number's sixteen hexadecimal digits and a line end
using RecordFields = std::array<u64, 5>; ///< Number, process, begin, word and reason, checksum

RecordFields Fields(const StartRecord& record) {
    RecordFields fields{record.number, static_cast<u64>(record.process), record.began,
                        static_cast<u64>(record.word) | u64{record.reason} << 8};
    const auto bytes = std::bit_cast<std::array<u8, sizeof(RecordFields)>>(fields);
    fields.back() = Checksum(std::span{bytes}.first(sizeof(u64) * 4));
    return fields;
}

std::string Text(const RecordFields& fields) {
    return ToHex(std::bit_cast<std::array<u8, sizeof(RecordFields)>>(fields)) + "\n";
}

bool WriteAt(const std::filesystem::path& folder, off_t at, const std::string& text) {
#ifndef _WIN32
    // In place and of one size: no room is needed for it on a full volume.
    const int fd = open((folder / NumberFile).c_str(), O_WRONLY | O_CREAT | O_CLOEXEC | O_NOFOLLOW,
                        0600);
    if (fd < 0) {
        return false;
    }
    const bool written = pwrite(fd, text.data(), text.size(), at) == static_cast<ssize_t>(text.size());
    return close(fd) == 0 && written;
#else
    return false;
#endif
}

template <std::size_t N>
std::optional<std::array<u64, N>> ReadAt(const std::filesystem::path& folder, off_t at) {
#ifndef _WIN32
    const int fd = open((folder / NumberFile).c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
    if (fd < 0) {
        return std::nullopt;
    }
    char text[16 * N];
    const bool whole = pread(fd, text, sizeof(text), at) == static_cast<ssize_t>(sizeof(text));
    close(fd);
    if (const auto bytes = whole ? FromHex({text, sizeof(text)}) : std::nullopt) {
        std::array<u64, N> numbers;
        std::memcpy(numbers.data(), bytes->data(), sizeof(numbers));
        return numbers;
    }
#endif
    return std::nullopt;
}
} // namespace

const char* RefusalText(u8 reason) {
    return reason == RefusedVersion
               ? "MacGlantine was updated while open. Quit and reopen it to continue."
               : "Could not launch the new MacGlantine session. Quit and reopen MacGlantine.";
}

bool AskStart(const std::filesystem::path& folder, u64 number) {
    return WriteAt(folder, 0, Digits(number) + "\n" + Text(Fields({})));
}

bool WriteStartNumber(const std::filesystem::path& folder, u64 number) {
    return WriteAt(folder, 0, Digits(number));
}

bool WriteStartRecord(const std::filesystem::path& folder, u64 number, StartWord word, u8 reason) {
#ifndef _WIN32
    return WriteAt(folder, RecordAt, Text(Fields({.number = number, .process = getpid(),
                                                  .began = ProcessBegan(getpid()),
                                                  .word = word, .reason = reason})));
#else
    return false;
#endif
}

bool ClearStartNumber(const std::filesystem::path& folder) {
    std::error_code error;
    return WriteStartNumber(folder, 0) || ReadStartNumber(folder) == 0 ||
           (!std::filesystem::exists(folder / NumberFile, error) && !error);
}

std::optional<u64> ReadStartNumber(const std::filesystem::path& folder) {
    const auto number = ReadAt<1>(folder, 0);
    return number ? std::optional{number->front()} : std::nullopt;
}

std::optional<StartRecord> ReadStartRecord(const std::filesystem::path& folder) {
    const auto fields = ReadAt<std::tuple_size_v<RecordFields>>(folder, RecordAt);
    if (!fields) {
        return std::nullopt;
    }
    const auto& [number, process, began, word, checksum] = *fields;
    const StartRecord record{.number = number, .process = static_cast<s32>(process), .began = began,
                             .word = static_cast<StartWord>(word & 0xFF),
                             .reason = static_cast<u8>(word >> 8)};
    return Fields(record) == *fields ? std::optional{record} : std::nullopt;
}

bool ProcessRuns(s32 process, u64 began, int* why) {
    return began != 0 && ProcessBegan(process, why) == began;
}

StartLook LookAtStart(const std::filesystem::path& folder, u64 number) {
#ifndef _WIN32
    const auto current = ReadStartNumber(folder);
    if (!current) {
        return StartLook::Unreadable;
    }
    if (number == 0 || *current != number) {
        return StartLook::Void;
    }
    auto record = ReadStartRecord(folder);
    for (int again = 0; !record && again < 10; ++again) { // Being written
        usleep(1000);
        record = ReadStartRecord(folder);
    }
    if (record && record->number == number && record->word != StartWord::None &&
        record->process != getpid() && ProcessRuns(record->process, record->began)) {
        return StartLook::Taken;
    }
#endif
    return StartLook::Go;
}

NextStep DecideNext(const NextFacts& facts) {
    const StartWord word = facts.record.word;
    if (word == StartWord::Stands && facts.runs) {
        return NextStep::End;
    }
    if (facts.stop) {
        return NextStep::Stopped;
    }
    if (word == StartWord::Refused) {
        return NextStep::Refused;
    }
    if (word != StartWord::None && facts.gone) {
        return NextStep::Ended;
    }
    if (facts.system_error) {
        return NextStep::SystemError;
    }
    return facts.waited_long ? NextStep::Ask : NextStep::Wait;
}

void KeepRecord(StartRecord& kept, const std::optional<StartRecord>& read, u64 number) {
    if (read && number != 0 && read->number == number && read->word != StartWord::None) {
        kept = *read;
    }
}

u64 MakeStartNumber() {
    std::random_device random;
    u64 number{};
    while (number == 0) {
        number = u64{random()} << 32 | random();
    }
    return number;
}

bool TestOnLiveInstallation(const std::vector<std::string>& own, bool bound) {
#ifdef __APPLE__
    const passwd* const user = getpwuid(getuid());
    const std::string_view real = user != nullptr ? user->pw_dir : "";
    std::string_view home;
    bool test = bound;
    for (const std::string_view entry : own) {
        test |= entry.starts_with("EDEN_NX2_QUIT_TRIGGER=") ||
                entry.starts_with("EDEN_NX2_KEY_LIVE=") ||
                entry.starts_with("EDEN_NX2_UI_SCRIPT=") || entry.starts_with("CFFIXED_USER_HOME=");
        if (entry.starts_with("HOME=")) {
            home = entry.substr(5);
            test |= home != real;
        }
    }
    if (!test) {
        return false;
    }
    char path[PATH_MAX];
    u32 size = sizeof(path);
    char resolved[PATH_MAX];
    return !bound || home.empty() || real.empty() || home == real ||
           _NSGetExecutablePath(path, &size) != 0 || realpath(path, resolved) == nullptr ||
           std::string_view{resolved}.starts_with("/Applications/");
#else
    return false;
#endif
}

} // namespace Common
