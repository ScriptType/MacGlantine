// SPDX-FileCopyrightText: Copyright 2026 MacGlantine contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// One game per process: a game that is started after another one runs in a new instance of the app
// and has memory, statics and libraries as after a fresh start. macOS opens it (native_host/
// open_instance.h); it is told what to start by one record, StartRequest, and by nothing else.
//
// The program never replaces its own image when it was opened with a request, nor once a game has run in it (execve, posix_spawn with
// SETEXEC): a thread that still owns a virtual CPU then takes the whole Mac down (kernel panic of
// 2026-12-22, plans/arch-nextgame2-20261222). Only Nx2Switches::LoadAtStartup does it, first thing
// in main and only without a request: the switch values come with the request's environment.

#pragma once

#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "common/common_types.h"

namespace Common {

/// What the new instance starts. State that is not in here does not reach it: that is the point.
struct StartRequest {
    std::string path;                ///< The game; empty: none (the Library)
    u32 start_type{};                ///< The window app's StartGameType
    // Service::AM::FrontendAppletParameters
    u64 program_id{};
    u32 applet_id{};
    u32 applet_type{};
    u32 launch_type{};
    s32 program_index{};
    s32 previous_program_index{-1};
    u32 cabinet_mode{};
    std::vector<std::vector<u8>> user_channel;
    s32 full_screen{-1};             ///< -1: as configured, 0, 1
    std::string notice;              ///< Shown once by the new instance
    u32 graphics_fault{};            ///< Why the last game was stopped (NativeShell::GraphicsFault)
    // The test harness's position (frontend_common/harness_hooks.h, UIScript.swift)
    u64 key_live_offset{};
    u64 key_script_next{};
    u64 ui_script_next{};
    // The process that asked for the new instance: its id and when it started
    s32 starter{};
    u64 starter_began{};
    /// Which request it is: only the one whose number stands in the data folder starts a game.
    u64 number{};

    bool operator==(const StartRequest&) const = default;
};

[[nodiscard]] std::vector<u8> EncodeStartRequest(const StartRequest& request);
/// Nothing for a record that is damaged, cut short or of another version.
[[nodiscard]] std::optional<StartRequest> DecodeStartRequest(std::span<const u8> record);

/// The environment of a new instance: `own` (that of this program's first start, without what
/// belongs to its process alone) and the request, with this process as the starter. Empty when the
/// request is too large for an environment.
[[nodiscard]] std::vector<std::pair<std::string, std::string>> StartEnvironment(
    const std::vector<std::string>& own, StartRequest request);

struct TakenRequest {
    std::optional<StartRequest> request;
    /// There is one, but it cannot be used (damaged, or another version's after an update). The
    /// player is told; nothing is started.
    bool refused{};
    /// Its number (0: none). It stands before the record, so that every version can read it.
    u64 number{};
    /// Whether it still counts could not be read (LookAtStart): the Library and no game.
    bool unreadable{};
};

/// A request is in the environment (Nx2Switches::LoadAtStartup never replaces the image then).
[[nodiscard]] bool StartRequestPresent();

/// The request this instance was opened with, once: it is taken out of the environment, so a child
/// process or a later call gets nothing. Before the first thread, and after
/// Nx2Switches::LoadAtStartup.
[[nodiscard]] TakenRequest TakeStartRequest();

/// The process that opened this instance is gone, its last thread too. By process id and start
/// time: an id alone can belong to a new process by then.
[[nodiscard]] bool StarterIsGone(const StartRequest& request);

// The hand-over (model: formal-v3/f5-hand). One file in the data folder has two fields:
// - The number: the request that may still start its game; 0: none. The old instance writes that of
//   its request, with an empty record, before it asks macOS. Whoever starts a game, also by hand,
//   writes 0 before it loads, and so does the old one when it gives up.
// - The record: what the new instance says about itself. Only this decides whether the hand-over
//   has worked: macOS reports process -1 for an instance that replaced its image at start, and a
//   clock cannot tell a slow one from a dead one.

enum class StartWord : u8 {
    None,
    Arrived, ///< It has read its request
    Stands,  ///< Its Library is up and its main loop runs
    Refused, ///< It cannot use the request (RefusalText)
};

struct StartRecord {
    u64 number{};
    s32 process{};
    u64 began{}; ///< With the process id: the id alone can belong to another one by then
    StartWord word{};
    u8 reason{};

    bool operator==(const StartRecord&) const = default;
};

constexpr u8 RefusedVersion = 1; ///< The program was replaced by another version
/// For the player.
[[nodiscard]] const char* RefusalText(u8 reason);

/// All of them: false when the file could not be written.
bool AskStart(const std::filesystem::path& folder, u64 number);
bool WriteStartNumber(const std::filesystem::path& folder, u64 number);
/// This process says `word` about the request `number`. In one piece.
bool WriteStartRecord(const std::filesystem::path& folder, u64 number, StartWord word,
                      u8 reason = 0);
/// Before a game loads: no request starts one any more. Also true when none could: the number is 0
/// already, or there has never been a file.
[[nodiscard]] bool ClearStartNumber(const std::filesystem::path& folder);
/// Nothing: it cannot be read. That is not the same as 0.
[[nodiscard]] std::optional<u64> ReadStartNumber(const std::filesystem::path& folder);
/// Nothing: it cannot be read, or not whole just now. To be read again.
[[nodiscard]] std::optional<StartRecord> ReadStartRecord(const std::filesystem::path& folder);

/// By the kernel's process list, so also while the last threads of an ending process still run.
/// `why`, when it does not: the error, ESRCH when the list has no such process; 0 for an ended one
/// that nobody has collected, or another one with this id.
[[nodiscard]] bool ProcessRuns(s32 process, u64 began, int* why = nullptr);

/// What the new instance does with its request at the start, and again before its Library shows.
enum class StartLook {
    Go,
    Void,       ///< Given up, or another game was started since: this instance ends itself
    Taken,      ///< Another running instance has the same request (it came twice): the same
    Unreadable, ///< The file cannot be read: the Library, a message, and no game
};
[[nodiscard]] StartLook LookAtStart(const std::filesystem::path& folder, u64 number);

/// What the old instance knows about the one it asked for.
struct NextFacts {
    StartRecord record;     ///< The last one with the number asked for (KeepRecord)
    bool runs{};            ///< record's process runs, by the look just now
    bool gone{};            ///< It did not at two looks in a row
    bool system_error{};    ///< macOS has refused
    bool stop{};            ///< The player pressed "Stop Waiting"
    bool waited_long{};     ///< Time to ask the player; decides nothing else
};
enum class NextStep {
    Wait,
    Ask,     ///< Ask the player whether to go on waiting; keep watching
    End,     ///< The new one stands: this process ends
    Stopped, ///< From here on: this one stays, and says why
    Ended,
    Refused,
    SystemError,
};
/// The one place that decides about a hand-over. Host table: lane test "decide".
[[nodiscard]] NextStep DecideNext(const NextFacts& facts);
/// A record once seen is kept: a late write of an older instance can cover it in the file.
void KeepRecord(StartRecord& kept, const std::optional<StartRecord>& read, u64 number);

/// A new one, never 0.
[[nodiscard]] u64 MakeStartNumber();

/// A test may only open an instance that cannot reach the live saves, also when macOS drops the
/// environment: its bundle is bound to its sandbox (`bound`: GlantineTestHome, native_host/
/// main.mm), it has a home of its own and does not run from /Applications. A test is every program
/// with a test's variables or with another home than the user's.
[[nodiscard]] bool TestOnLiveInstallation(const std::vector<std::string>& own, bool bound);

} // namespace Common
