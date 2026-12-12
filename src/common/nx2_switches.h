// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <filesystem>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "common/common_types.h"

namespace Settings {
class BasicSetting;
class Linkage;
} // namespace Settings

/// The switch registry and its plumbing: every environment switch the app reads and every
/// Settings/UISettings value the Settings UI shows, with where its effective value came from,
/// the user switch file (~/Library/Application Support/Glantine/nx2_switches.txt) and the queue
/// for settings that apply at the next game start.
///
/// Precedence of an environment switch: the real environment (shown locked) > the user file >
/// the bundle default file (Contents/MacOS/nx2_switches.txt) > the bundle template
/// (Contents/Resources/nx2_switches.txt) > the code default. The files become environment
/// variables at process start (LoadAtStartup), so a change to the user file applies after a
/// relaunch (RequestRelaunch). setenv is never called once the app runs.
namespace Common::Nx2Switches {

enum class SwitchKind : u8 { Env, Setting, UiSetting };
/// Setting: the type and range come from the Settings::BasicSetting (FindSetting).
/// Presence: on when merely set (any value, even 0); off removes the line.
/// Flags: a comma-separated subset of the choices.
enum class SwitchType : u8 { Bool, Presence, Int, Float, Enum, Flags, String, Path, Setting };
enum class SwitchTier : u8 { User, Advanced, Developer, Test };
/// The panes of the Settings window; Developer is the hidden Developer group (its Switches
/// table lists every developer and test row).
enum class SwitchPane : u8 {
    General,
    System,
    Graphics,
    Input,
    Audio,
    Firmware,
    Profiles,
    Library,
    Shortcuts,
    Advanced,
    Developer,
    Overlays,
};
enum class ApplyClass : u8 { Immediately, NextGameStart, AfterRelaunch };
enum class SwitchRisk : u8 { None, Perf, Visual, Correctness, Crash };

/// One registry row (src/common/nx2_switch_registry.jsonl, see tools/nx2/switch_registry.py).
struct SwitchInfo {
    std::string_view id;          ///< Env name, Settings member name or "ui.<member>"
    SwitchKind kind;
    std::string_view name;        ///< Env var name or ini key
    std::string_view label;       ///< Short English label
    std::string_view description; ///< One English line
    SwitchType type;
    std::string_view choices;     ///< '|'-separated (Enum, Flags)
    std::string_view min;
    std::string_view max;
    std::string_view on;          ///< User-file value for on (Bool, Presence)
    std::string_view off;         ///< User-file value for off (Bool); Presence: line removed
    std::string_view default_value; ///< Code default as a value, "" when unset or derived
    std::string_view default_text;  ///< Code default in words
    std::string_view shipped;     ///< Bundle default when the registry was generated
    SwitchTier tier;
    SwitchPane pane;
    std::string_view section;     ///< Group heading inside the pane ("" = none)
    u16 order;                    ///< Position inside the pane (then by label); 0 = unordered
    std::string_view subsystem;   ///< cpu, kernel, memory, services, gpu, shader, driver, ...
    ApplyClass apply;
    std::string_view read;        ///< When the code reads it (process-start, boot, per-call, ...)
    SwitchRisk risk;
    bool per_game;                ///< Per-game capable (switchable Setting)
    bool quick;                   ///< Shown in Quick Settings
    /// Setting that System::ApplySettings pushes to a running game (docked mode, time zone,
    /// custom clock, aspect ratio): the caller runs it after a change while a game runs.
    bool system_apply;
};

[[nodiscard]] std::span<const SwitchInfo> Registry();
[[nodiscard]] const SwitchInfo* Find(std::string_view id);
[[nodiscard]] const SwitchInfo* FindEnv(std::string_view env_name);
[[nodiscard]] std::vector<std::string_view> Choices(const SwitchInfo& info);

// ---- Process start and provenance ------------------------------------------------------------

/// Where an effective value comes from, lowest precedence first.
enum class Source : u8 {
    CodeDefault,
    BundleTemplate, ///< Contents/Resources/nx2_switches.txt
    BundleDefault,  ///< Contents/MacOS/nx2_switches.txt (the shipped defaults)
    UserFile,       ///< ~/Library/Application Support/Glantine/nx2_switches.txt
    Environment,    ///< The real process environment: wins and is shown locked
    UserSetting,    ///< qt-config.ini differs from the default
    GameOverride,   ///< Per-game value of the running game (custom/<title id>.ini)
};

/// The GUI's first statement in main(): records the real environment, sets the switch files'
/// variables that the environment does not set and, on macOS, re-executes once so static
/// initialisers see them (same pid; the provenance travels in an internal variable that the new
/// image removes before anything else reads the environment). Keeps argv for RelaunchNow.
void LoadAtStartup(char* argv[]);

/// Parses a NAME=VALUE switch file the way LoadAtStartup does (trims " \t\r\"", '#' comments in
/// the first column, NAME= sets an empty value). A missing file gives an empty map.
[[nodiscard]] std::map<std::string, std::string, std::less<>> ParseSwitchFile(
    const std::filesystem::path& path);

[[nodiscard]] std::filesystem::path UserFilePath();
/// Contents/MacOS/nx2_switches.txt (the directory of the executable).
[[nodiscard]] std::filesystem::path BundleDefaultFilePath();
/// Contents/Resources/nx2_switches.txt; empty off macOS.
[[nodiscard]] std::filesystem::path BundleTemplateFilePath();

struct Effective {
    std::string value;          ///< What this process runs with ("" when unset)
    bool set{};                 ///< Env rows: the variable is set. Settings: always true
    Source source{Source::CodeDefault};
    bool locked{};              ///< Set by the real environment: shown read-only
    std::string default_value;  ///< Shipped default: bundle file, else the code default
    /// Env rows: the value after a relaunch when the files changed since the start (nullopt:
    /// unchanged; "" with next_set false: unset). Settings: the queued value.
    std::optional<std::string> next;
    bool next_set{};
};

/// Effective value and source of a registry row; nullopt for an unknown id (or a UiSetting row
/// before RegisterUiLinkage). Env rows report the environment as of process start.
[[nodiscard]] std::optional<Effective> Query(std::string_view id);

/// Env names that were set from a switch file at process start (in this image or before the
/// re-exec), with the file they came from.
[[nodiscard]] std::vector<std::pair<std::string, Source>> FileOriginated();

// ---- User switch file ------------------------------------------------------------------------

/// Writes NAME=value for an env row into the user file only (never the bundle files); replaces
/// the active line(s) of NAME, keeps comments and other lines, creates the file if needed.
/// Values with a line break, or leading/trailing blanks or quotes (the parser would trim them),
/// are rejected. Applies after a relaunch.
bool WriteUserValue(std::string_view id, std::string_view value, std::string* error = nullptr);
/// Removes NAME's active lines from the user file (the row falls back to the bundle/code default).
bool RemoveUserValue(std::string_view id, std::string* error = nullptr);
/// Bool rows write their on/off value; presence rows write their on value or remove the line
/// (never 0: a presence switch reads 0 as on).
bool SetUserFlag(std::string_view id, bool on, std::string* error = nullptr);
/// Some env row would start with a different value after a relaunch.
[[nodiscard]] bool RelaunchPending();

// ---- Relaunch --------------------------------------------------------------------------------

/// Marks that the app should start again once it has shut down normally; main() takes the
/// request after the event loop (ConsumeRelaunchRequest, one-shot) and calls RelaunchNow.
void RequestRelaunch(bool relaunch = true);
/// The in-app updater starts the new version itself once this process has ended: from now on
/// ConsumeRelaunchRequest returns false (a pending settings relaunch would start the old image
/// again and keep the installer waiting).
void SuppressRelaunch();
/// The update was not installed after all (Sparkle's session aborted): relaunch requests count again.
void AllowRelaunch();
[[nodiscard]] bool ConsumeRelaunchRequest();
/// Re-executes the app (same pid) with the real environment of the first start only: the
/// variables the switch files set, the re-exec marker and variables the app set itself while
/// running are dropped, so the new image reads the (edited) files again. Restores the start
/// working directory and passes only argv[0] (as a Finder launch: back to the library, a game
/// from the command line is not booted again). Flushes the log first. Does not return when it
/// worked; if the in-place exec fails it starts a separate instance and returns true (the
/// caller exits), false when that failed too.
bool RelaunchNow();

// ---- Settings values -------------------------------------------------------------------------

/// UISettings::values lives in the Qt frontend; it registers its linkage for the ui.* rows.
void RegisterUiLinkage(Settings::Linkage& linkage);
[[nodiscard]] Settings::BasicSetting* FindSetting(const SwitchInfo& info);

enum class ChangeResult : u8 { Applied, Queued, Rejected };
/// Changes the global value of a Setting row. `value` must be the setting's canonical ini form
/// (BasicSetting::ToString: "true"/"false", enum index, decimal) and in range, else Rejected.
/// While a game runs a row that does not apply immediately is queued and applied by
/// ApplyPendingSettings at game stop; otherwise it is set now. Only the global value is written:
/// a running game's per-game override stays in effect and its selector is never touched.
/// Env rows: Rejected (use the user-file functions). The caller saves the config; rows with
/// SwitchInfo::system_apply also need system.ApplySettings() to take effect while a game runs.
/// An empty value is accepted only where the default is empty (the ini reader takes "" as the
/// default); use ResetSetting to go back to the default. String-typed Settings rows are always
/// queued while a game runs (a reader could still use the old buffer).
ChangeResult ChangeSetting(std::string_view id, const std::string& value, bool game_running);
/// ChangeSetting with the setting's default value.
ChangeResult ResetSetting(std::string_view id, bool game_running);
[[nodiscard]] std::vector<std::pair<std::string, std::string>> PendingSettings();
/// Applies the queued values as global values; call after RestoreGlobalState at game stop.
/// Returns whether anything changed (the caller saves the config).
bool ApplyPendingSettings();
void DiscardPendingSettings();

} // namespace Common::Nx2Switches
