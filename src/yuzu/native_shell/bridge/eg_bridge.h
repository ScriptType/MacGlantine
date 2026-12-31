// SPDX-FileCopyrightText: Copyright 2026 MacGlantine contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// The native shell's view of the emulator: the only C++ the Swift code (native_shell/Sources)
// reaches. Swift imports this header as the clang module GlantineBridge (module.modulemap);
// the functions are implemented in bridge_*.{cpp,mm}, which talk to the host app through
// NativeShell::Host (native_shell.h). The opposite direction (C++ -> Swift) is eg_shell.h.
//
// Conventions (all functions):
// - Called on the main thread only.
// - Strings are UTF-8. A returned `char*` is malloc'd and owned by the caller: free it with
//   eg_free. String results are never NULL (empty string instead) unless stated.
// - Lists and records are JSON (one object or array per call); the schema is documented at each
//   function. New fields may be added; readers ignore unknown fields.
// - "Queued" functions return at once. The work runs from the run loop after the current
//   AppKit action has returned, because it may ask a question (nested event loop) or tear the
//   app down. Outcomes arrive as eg_shell_* events (eg_shell.h); state is pulled again
//   with the query functions.
// - Queries never block on the emulation thread.

#pragma once

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

void eg_free(void* pointer);

// ---- App lifecycle --------------------------------------------------------------------------

/// The one termination path (menu Quit, Dock Quit, logout all end here). Queued. Runs the host
/// app's quit logic (confirmations, settings save, game shutdown); a quit the user declines
/// keeps the app running.
void eg_app_quit(void);
/// Quits like eg_app_quit and starts the app again with the edited switch files (env rows apply
/// after a relaunch). Queued; refused while a modal dialog runs or a boot or stop is under way.
void eg_app_relaunch(void);
/// The answer to eg_shell_next_question: stop waiting for the next game, or go on.
void eg_app_next_answer(bool stop);
/// The in-app updater (Sparkle) unpacks an update, or relaunches the app after installing it: no
/// other instance is opened any more. Not queued (also called right before quit).
void eg_app_update_relaunch(void);
/// The updater's session aborted (no install): settings relaunches work again.
void eg_app_update_relaunch_cancelled(void);
/// A modal question of the host app runs (nested event loop): native actions must stay
/// disabled meanwhile.
bool eg_app_modal_active(void);
/// The graphics chip stands still (Common::HostFault::Standstill). Any thread.
bool eg_app_chip_stands(void);
/// EDEN_NX2_NATIVE_SHELL_GLASS=1: show the Quick Settings glass panel at every game start
/// (scripted frame-time A/B runs of the glass cost).
bool eg_app_glass_at_start(void);
/// EDEN_NX2_NATIVE_SHELL_BAR=1: the game bar is shown from every game start and never hides
/// (scripted frame-time A/B runs of the bar's cost).
bool eg_app_bar_forced(void);
/// The emulator log: {"dir": str, "file": current log, "previous": the log of the session before
/// (rotated at start; the one a crash left behind)}.
char* eg_app_log_json(void);
/// Crash reports of the app (~/Library/Logs/DiagnosticReports of the real user, glantine-*),
/// newest first, at most `limit`: JSON array of {"path": str, "time": unix seconds}.
char* eg_app_crash_reports_json(int32_t limit);
/// How the previous run of the native shell ended, checked once at start:
/// {"crashed": bool (it did not quit normally, or a crash report was written since it started),
///  "report": newest crash report path or ""}.
char* eg_app_previous_run_json(void);
/// About window data, JSON object:
/// {"name": "MacGlantine", "variant": "<Tag>" of a "MacGlantine <Tag>.app" | "", "version": str, "build": short hash,
///  "build_full": full hash, "branch": str, "description": str, "build_date": str,
///  "compiler": str, "driver": "KosmicKrisp <patched head>" | "", "driver_detail": str,
///  "renderer": GPU/driver of the running game | "", "os": "macOS 26.1 (25B78)",
///  "machine": "Apple M5 Max", "copy_text": all of it as plain lines}
char* eg_app_about_json(void);

// ---- Commands -------------------------------------------------------------------------------
// Menu items without a dedicated function below are commands with a stable string id
// ("develop.applet.album", ...). The table lives in the host app (src/native_host/host.mm,
// NativeShell::Host::Commands); eg_command_list_json lists it.

enum {
    EG_COMMAND_KNOWN = 1u << 0,   ///< The id exists
    EG_COMMAND_ENABLED = 1u << 1, ///< Can run now
    EG_COMMAND_CHECKED = 1u << 2, ///< Shown with a check mark
};
/// EG_COMMAND_* bits; 0 for an unknown id.
uint32_t eg_command_state(const char* id);
/// Runs a command; `argument` may be NULL or "" (commands document their own argument, e.g. a
/// game path or a program id in hex). Queued. Unknown or disabled ids are ignored (logged).
void eg_command_perform(const char* id, const char* argument);
/// [{"id": str, "title": str}] in table order.
char* eg_command_list_json(void);

// ---- Session (the running game) ---------------------------------------------------------------

typedef enum EgSessionPhase {
    EG_SESSION_IDLE = 0,     ///< No game
    EG_SESSION_RUNNING = 1,  ///< Game loaded and running (includes the loading screen)
    EG_SESSION_PAUSED = 2,
    EG_SESSION_STOPPING = 3, ///< Shutdown requested, not yet torn down
} EgSessionPhase;

/// Why the game is paused (EgSessionState.pause_reason).
typedef enum EgPauseReason {
    EG_PAUSE_USER = 0,       ///< The player
    EG_PAUSE_BACKGROUND = 1, ///< The app went to the background (resumes when it comes back)
    EG_PAUSE_SLEEP = 2,      ///< The Mac or its displays slept
    EG_PAUSE_CONTROLLER = 3, ///< A controller holding a seat went away
    EG_PAUSE_AWAY = 4,       ///< Screen lock, screen saver or a switch to another user
} EgPauseReason;

typedef struct EgSessionState {
    int32_t phase;        ///< EgSessionPhase
    uint64_t program_id;  ///< Running program (taken at boot / program change), 0 when idle
    bool docked;          ///< Console mode (also meaningful when idle)
    bool uncapped;        ///< Frame rate "Uncapped" (speed limit off); false = "Original"
    bool muted;
    int32_t volume;       ///< 0-200 (%)
    bool perf_overlay;    ///< Performance overlay window shown
    bool game_window;     ///< The game window is shown (eg_shell_game_window was called)
    bool first_boot;      ///< The running game had no shader cache when it was started
    bool orphaned;        ///< A stop had to terminate emulation: no game starts until a relaunch
    int32_t pause_reason; ///< EgPauseReason while paused (EG_PAUSE_USER otherwise)
} EgSessionState;

/// eg_shell_confirm actions and reasons.
enum {
    EG_CONFIRM_STOP = 0,
    EG_CONFIRM_RESTART = 1,
    EG_CONFIRM_QUIT = 2,
    EG_CONFIRM_RELAUNCH = 3,
};
enum {
    EG_CONFIRM_ASK = 1,         ///< "Confirm before stopping" says to ask
    EG_CONFIRM_EXIT_LOCKED = 2, ///< The game asked not to be closed now
    EG_CONFIRM_BY_PAD = 4,      ///< Flag: a controller hotkey asked (the controller answers)
};

EgSessionState eg_session_state(void);
/// Title of the running game ("" when idle), without platform/bitness suffix.
char* eg_session_title(void);
/// Path the running game was booted from ("" when idle).
char* eg_session_path(void);

/// Boots a game file (loose dumps: their exefs/main). Queued. `global_config`: ignore the game's
/// own settings ("Play with Global Settings"). Fails with eg_shell_message (level 2) and the
/// session staying idle; succeeds with eg_shell_game_window + eg_shell_session_changed.
/// Ignored while a game runs.
void eg_session_boot(const char* path, bool global_config);
void eg_session_set_paused(bool paused);   ///< Queued
/// The app's normal stop path (asks first when "Confirm before stopping" says so; the game may
/// refuse to be stopped without confirmation). Queued.
void eg_session_stop(void);
/// Queued; asks like eg_session_stop. Refused while a modal dialog runs or a boot or stop is
/// under way.
void eg_session_restart(void);
void eg_session_screenshot(void);          ///< Queued; into the screenshots folder
/// Queued: a 720p picture of the running game for its cover (game bar "Use as Cover"); it
/// arrives through eg_shell_cover_captured.
void eg_session_capture_cover(void);
/// The first-start shader step (eg_shell_loading stage 3) ends after the builds in flight; the
/// game then starts, and the next start of the game goes on with the rest. Not queued; nothing
/// happens when no such step runs.
void eg_session_skip_precache(void);
/// Command-line boot: its full-screen launch parameter, taken once by the hand-off: 1 enter,
/// 0 stay windowed, -1 follow "Launch games in full screen".
int32_t eg_session_take_launch_full_screen(void);
/// Where the game window will appear at the next start: its frame in Cocoa screen coordinates
/// as x, y, width, height, and as a fifth value the height of its title bar. The hidden window
/// is given the size the boot gives it (docked or handheld) for that. False: not known (games
/// have a window of their own, or one is on screen). Not queued (GUI thread).
bool eg_session_game_window_frame(double* frame);
/// The user agreed to an eg_shell_confirm request: runs EG_CONFIRM_* without asking. Queued.
void eg_session_confirmed(int32_t action);
/// Closing sheet "Force Stop" (offered when a stop takes long): stops the emulation thread now;
/// if it has to be terminated the session is orphaned and eg_shell_relaunch_needed follows.
/// Queued.
void eg_session_force_stop(void);
/// Pauses a running game (or keeps a background pause) for a reason only the player ends:
/// EG_PAUSE_SLEEP / EG_PAUSE_AWAY when ui.pause_on_sleep is on (what the Mac's sleep, lock,
/// screen saver and user switch notifications do; for UI scripts), EG_PAUSE_CONTROLLER when
/// ui.pause_on_controller_loss is on (GameController.pauseForLostSeat). True when the game is now
/// held for that reason (false: off, no running game, a stop under way, or paused already).
/// Not queued: main thread, outside modal loops.
bool eg_session_auto_pause(int32_t reason);

// Quick toggles. They write the global value (Quick Settings apply to all games) and save
// the config; a running game with its own value for the row keeps its value. All queued; ignored
// while an orphaned session waits for a relaunch.
void eg_session_set_docked(bool docked);
/// false = "Original" frame rate (the default, always available); true = "Uncapped" for this
/// game session, also when the game has its own speed-limit value (back to Original when the
/// game stops; never saved).
void eg_session_set_uncapped(bool uncapped);
void eg_session_set_muted(bool muted);
void eg_session_set_volume(int32_t volume); ///< Clamped to 0-200
/// The same, heard at once but not saved and not announced: a value on its way (a held
/// direction on the controller). The value it ends on goes through eg_session_set_volume. Not
/// queued (GUI thread).
void eg_session_try_volume(int32_t volume);
void eg_session_set_perf_overlay(bool shown);
/// The game bar takes the controllers (true) or gives them back to the game (false). While
/// taken the game reads neutral pads, and the direction pad, the left stick and the two face
/// buttons arrive as eg_shell_pad_step. Giving back takes effect once every button is up. Not
/// queued. False: the pads are not free (a controller dialog or the controller applet is open).
bool eg_session_take_pads(bool taken);
/// The bar asked a question: accept and back count again only after both were up once (the
/// press that asked is never the answer). Not queued.
void eg_session_rearm_pads(void);

// ---- Library ----------------------------------------------------------------------------------
// The game library (frontend_common/game_library.h) as the library service holds it: rows
// appear and change while a scan runs; eg_shell_library_changed fires (coalesced) for every
// change. Program ids are 16 hex digits ("0400C3F00006E000"); "" or "0000000000000000" when
// the game has none. Mutating calls are queued, save the config where needed and rescan; while
// a game runs the rescan waits until it has stopped (boot fence).

/// JSON array, one object per game (GameLibrary::ToJson plus the shell's fields):
/// {"path": boot file (loose dumps: <game>/exefs/main), "other_paths": [str] (further files of
///  the title), "program_id": str, "title": best title from the game files (never empty),
///  "title_source": "embedded"|"package_name"|"file_name"|"folder_name", "user_title": name the
///  user gave it ("" if none), "publisher", "display_version" (as stored, may be ""),
///  "platform": "unknown"|"switch"|"switch2", "format": "NSP"|"NUP"|"Loose dump"|...,
///  "size": bytes, "icon": key (changes with the picture), "icon_path": the picture to show
///  (JPEG/PNG; "" = the generated cover): the user's cover, else the game's own icon, else the
///  automatic cover, "icon_source": "user"|"game"|"auto"|"", "cover_auto_allowed": the game may
///  still get its automatic cover (no custom cover yet, none removed),
///  "status": "ok"|"needs_keys"|"unreadable"|"missing", "status_reason": English,
///  "addons": [{"kind": "update"|"dlc"|"mod"|"cheats", "name", "version", "enabled",
///              "included"}], "play_time": seconds, "last_played": unix seconds (0: never),
///  "launch_count", "group": game folder it was found in ("" for added games),
///  "favorite": bool, "removable": added individually (eg_library_remove applies),
///  "last_session": end of the newest kept session copy (unix seconds, 0: none),
///  "last_session_played": its play time in seconds, "last_picture": the newest picture of
///  where the player stopped (JPEG path|""; "Save history")}
char* eg_library_games_json(void);
/// A scan runs (one deferred while a game runs does not count).
bool eg_library_scanning(void);
/// Rescans the game folders and added games. Queued.
void eg_library_refresh(void);
/// Recently booted files, newest first: JSON array of paths.
char* eg_library_recent_json(void);
/// Adds games (`paths_json`: JSON array): game files, loose dumps (any of their folders or
/// their main file) and folders of games (scanned with subfolders). Files that are updates or
/// DLC attach to their game. Saves the config and rescans. Queued.
void eg_library_add(const char* paths_json);
/// Removes an individually added game (the file stays). Queued.
void eg_library_remove(const char* path);
void eg_library_set_favorite(const char* program_id, bool favorite); ///< Queued
/// The name shown for the game; "" goes back to the name from the game file. Queued; a failed
/// save comes back as eg_shell_message (level 1) and the old name.
void eg_library_set_user_title(const char* path, const char* program_id, const char* title);
/// Covers by title ID (<data dir>/game_library/covers): `path` is a square image the shell made
/// (Covers.swift), read before this returns; false when it cannot be read or the game has no
/// title ID. automatic: the first-session cover (a user cover wins over it). An empty path
/// removes the user cover (automatic=false) or the automatic one (automatic=true; none follows).
bool eg_library_set_cover(const char* program_id, const char* path, bool automatic);
/// Add-on on/off by its entry in "addons" (name, version). Not while a game runs. Queued.
void eg_library_set_addon_enabled(const char* program_id, const char* name, const char* version,
                                  bool enabled);
/// Opens the game's save data / mod folder in Finder (created when missing). Queued.
void eg_library_open_save_data(const char* program_id, const char* path);
void eg_library_open_mod_folder(const char* program_id, const char* path);
/// The game's own shader cache folder (may not exist yet); "" without a program id. Shared
/// shader files of all games live next to it and are not part of it.
char* eg_library_shader_cache_path(const char* program_id);

// ---- Settings ---------------------------------------------------------------------------------
// Common::Nx2Switches (common/nx2_switches.h): the registry of every env switch and every
// Settings/UISettings value, their effective values with provenance, the user switch file, the
// queue for values that apply at the next game start, and the relaunch.

enum {
    EG_CHANGE_APPLIED = 0,  ///< Set now (and saved)
    EG_CHANGE_QUEUED = 1,   ///< A game runs: applies when it stops (eg_settings_pending_json)
    EG_CHANGE_REJECTED = 2, ///< Unknown id, env row, or not the canonical form / out of range
    EG_CHANGE_BUSY = 3,     ///< Refused: a game is starting or stopping (rows that apply at
                            ///< once), or the last game had to be terminated (relaunch first)
};

/// Every active registry row, JSON array of
/// {"id", "kind": "env"|"setting"|"ui_setting", "name", "label", "description",
///  "type": "bool"|"presence"|"int"|"float"|"enum"|"flags"|"string"|"path"|"setting",
///  "choices": [str], "min", "max", "on", "off", "default", "default_text", "shipped",
///  "tier": "user"|"advanced"|"developer"|"test",
///  "pane": "general"|"system"|"graphics"|"input"|"audio"|"firmware"|"profiles"|"library"|
///          "shortcuts"|"advanced"|"developer",
///  "section": str ("" = none), "order": int (0 = unordered),
///  "subsystem", "apply": "immediately"|"next_game_start"|"after_relaunch", "read",
///  "risk": "none"|"perf"|"visual"|"correctness"|"crash", "per_game": bool, "quick": bool,
///  "system_apply": bool,
///  "options": [{"value": str, "label": str}] (enum rows: the values a picker offers, in order;
///             also the audio devices and the users; [] = free value),
///  "setting": null | {"type_id": "bool"|"string"|"other", "is_enum": bool, "ranged": bool,
///                     "integral": bool, "floating": bool, "min": str, "max": str,
///                     "default": str, "switchable": bool}}
/// ("setting" is filled for setting/ui_setting rows from the Settings::BasicSetting.)
char* eg_settings_registry_json(void);
/// Effective value of one row, JSON object or "null" (unknown id):
/// {"value": str, "set": bool, "source": "code_default"|"bundle_template"|"bundle_default"|
///  "user_file"|"environment"|"user_setting"|"game_override", "locked": bool,
///  "default": str, "next": str | null, "next_set": bool,
///  "global": str (setting rows: the value for all games, which eg_settings_change writes;
///                 differs from "value" while the running game has its own)}
char* eg_settings_query_json(const char* id);
/// The same for several rows in one call: `ids_json` is a JSON array of ids; the result maps
/// id -> object (unknown ids are left out).
char* eg_settings_query_many_json(const char* ids_json);
/// Convenience for bool Setting/UiSetting rows: effective value == "true".
bool eg_settings_bool(const char* id);

/// Setting/UiSetting rows: sets the global value (canonical ini form: "true"/"false", enum
/// index, decimal), saves the config, pushes it to a running game where the row says so
/// ("system_apply": System::ApplySettings). EG_CHANGE_*. Fires eg_shell_settings_changed unless
/// rejected. Rows that do not apply immediately are queued unless the app is idle (no boot, no
/// game, no stop under way, core off); rows that apply at once are refused while a boot or stop
/// is under way, and an orphaned session refuses every change (EG_CHANGE_BUSY).
/// Docked mode goes through the session's docked switch (controllers, guest notification).
int32_t eg_settings_change(const char* id, const char* value);
/// Back to the default (same result codes).
int32_t eg_settings_reset(const char* id);
/// Resets several Setting rows (`ids_json`: JSON array; env and unknown ids are skipped) with one
/// config save and one eg_shell_settings_changed.
int32_t eg_settings_reset_many(const char* ids_json);
/// Queued Setting rows: [{"id": str, "value": str}].
char* eg_settings_pending_json(void);
void eg_settings_discard_pending(void);

/// Env rows: edit the user switch file (~/Library/Application Support/Glantine/nx2_switches.txt);
/// they apply after a relaunch (eg_app_relaunch). On failure `*error` (if not NULL) gets a
/// malloc'd message.
bool eg_settings_write_user_value(const char* id, const char* value, char** error);
bool eg_settings_remove_user_value(const char* id, char** error);
/// Bool rows write their on/off value, presence rows write on or remove the line.
bool eg_settings_set_user_flag(const char* id, bool on, char** error);
/// Some env row would start with a different value after a relaunch.
bool eg_settings_relaunch_pending(void);

// Per-game values ("Settings for this game" in the Library's inspector). A game's own values
// live in its per-game config (custom/<title id>.ini); a row without one follows the value for
// all games. Reading and writing loads that config into the live settings and takes it out
// again within the call, so both are only possible while the
// app is idle: no boot, no game, no stop under way.

/// Rows with "per_game" for one game: {id: {"custom": bool, "value": str (the game's own value,
/// or the value for all games when not custom), "global": str}}; "null" while a game runs,
/// starts or stops, or while the library is being read (the scan reads the live settings).
char* eg_game_settings_json(const char* path, const char* program_id);
/// Gives the game its own value for a row (canonical ini form), or with `value` NULL takes it
/// away again ("same as all games"). Saves the game's config. EG_CHANGE_APPLIED,
/// EG_CHANGE_REJECTED (unknown row, not per-game, not a valid value, or the file could not be
/// written) or EG_CHANGE_BUSY (as for "null" above).
int32_t eg_game_settings_change(const char* path, const char* program_id, const char* id,
                                const char* value);

/// Game folders the library scans (Settings > Library & Data), JSON array of
/// {"path": str, "deep_scan": bool}. Adding goes through eg_library_add_folders.
char* eg_settings_game_folders_json(void);
/// Removes a game folder, saves the config and rescans. Queued.
void eg_settings_remove_game_folder(const char* path);
/// Scan the folder's subfolders too. Saves the config and rescans. Queued.
void eg_settings_set_game_folder_deep(const char* path, bool deep_scan);

/// Controller slots (Settings > Input, read-only summary), JSON array of
/// {"index": int, "name": "Player 1"|...|"Handheld", "connected": bool,
///  "type": "Pro Controller"|..., "devices": [str] (mapped input devices, e.g. "Keyboard")}.
char* eg_settings_players_json(void);
/// Controller hotkeys (gamepad chords; the keyboard shortcuts are the native menu's), JSON array
/// of {"group": str, "name": str, "controller": str ("" = none)}.
char* eg_settings_hotkeys_json(void);
/// Sets one hotkey's controller chord (button names joined by "+", "" = none); applied at once
/// and saved. `name` as in eg_settings_hotkeys_json (group "Main Window").
void eg_settings_set_controller_hotkey(const char* name, const char* buttons);
/// EDEN_NX2_UI_SCRIPT: path of a UI script the shell runs at start ("" = none); see
/// Sources/Settings/UIScript.swift for the steps.
char* eg_settings_ui_script(void);
/// The script's next step (0: from the start), kept across the new instance a further game gets.
uint64_t eg_settings_ui_script_next(void);
void eg_settings_set_ui_script_next(uint64_t step);
/// Build constants for the Developer group's Build Info, JSON array of
/// {"group": str, "name": str, "value": str}.
char* eg_settings_build_info_json(void);

// ---- Setup --------------------------------------------------------------------------------------

/// {"keys": bool (prod.keys present), "firmware": bool, "firmware_version": str ("" if none)}
char* eg_setup_status_json(void);
/// Installs prod.keys (`path`: the file, or the folder holding it; title.keys next to it is
/// copied too) and rereads the library. Not queued (no dialog). Returns "" on success, else the
/// reason (English); free with eg_free.
char* eg_setup_install_keys(const char* path);
/// Installs firmware from a folder of .nca files or a .zip of one. Queued. Progress and the
/// outcome arrive as eg_shell_task events (kind "firmware"); a refusal before it starts comes
/// back as one "failed" event.
void eg_setup_install_firmware(const char* path);
/// Asks the running task (eg_shell_task) to stop at its next step. Not queued.
void eg_task_cancel(void);

// ---- Tools ------------------------------------------------------------------------------------
// File and Develop menu tools (bridge_tools.cpp).

/// The emulator's folders: {"data", "nand", "sdmc", "mods", "logs", "screenshots", "saves" (every
/// user's save data), "shaders" (the shader caches of all games)} (paths; a folder may not exist
/// yet).
char* eg_app_folders_json(void);
/// Integrity check of everything installed in the NAND, or of one game file. Queued; progress
/// and the outcome arrive as eg_shell_task events (kind "verify"). Only while the app is idle.
void eg_tools_verify_installed(void);
void eg_tools_verify_game(const char* path);

enum {
    EG_AMIIBO_NONE = 0,    ///< No game runs, or the game is not looking for an amiibo
    EG_AMIIBO_WANTED = 1,  ///< The running game waits for an amiibo
    EG_AMIIBO_PRESENT = 2, ///< An amiibo is on the reader
};
int32_t eg_amiibo_state(void);
/// Puts an amiibo file (.bin) on the reader. "" on success, else the reason (English); free with
/// eg_free. Not queued.
char* eg_amiibo_load(const char* path);
void eg_amiibo_remove(void);

// ---- Controllers ------------------------------------------------------------------------------
// The players' controllers and their mapping (bridge_input.cpp). An editing turn
// (eg_input_begin .. eg_input_end) puts the emulated controllers into configuration mode: a
// running game reads neutral pads, and changes act on the live controllers at once. The edit
// functions do nothing outside a turn. All main thread, not queued.

/// Begins the turn. False: not now (a boot or stop is under way, the last game was terminated,
/// or the game bar or the controller applet has the pads).
bool eg_input_begin(void);
/// Ends the turn. `keep`: the mapping is stored in the settings and the config saved; else the
/// mapping the turn began with comes back.
void eg_input_end(bool keep);
/// Gives back the mapping the turn began with; the turn goes on.
void eg_input_revert(void);
/// {"editing": bool,
///  "devices": [{"index": int, "token": str (the device's name for eg_input_use_device; "" for
///    any), "name": str, "kind": "any"|"keyboard"|"controller"}] (0 = any),
///  "players": [{"index": 0-7, "name": "Player 1", "connected": bool, "type": str,
///    "types": [{"value", "label"}], "device": the token of its device ("": none or several),
///    "vibration": bool, "vibration_strength": percent,
///    "buttons": [{"id": int, "name": str, "group": str, "binding": str ("" = not set),
///                 "element": where the bound input sits on the player's controller ("south",
///                 "east", "west", "north", "l1", "r1", "l2", "r2", "l3", "r3", "menu",
///                 "options", "home", "up", "down", "left", "right"; "" = not known)}],
///    "sticks": [{"id": int, "name": str, "axis": bool (a real stick is mapped), "up", "down",
///                "left", "right", "press", "press_element", "modifier": str, "deadzone",
///                "range", "modifier_scale": percent}],
///    "motions": [{"id": int, "name": str, "binding": str}]}]}
char* eg_input_state_json(void);
void eg_input_set_connected(int32_t player, bool connected);
/// `value` as in "types".
void eg_input_set_type(int32_t player, const char* value);
/// Maps every input of the player to the device (its driver's default mapping; the keyboard's
/// default keys). `token` as in "devices" (an index would race a device coming or going).
void eg_input_use_device(int32_t player, const char* token);
/// The controller whose lower face button went down `milliseconds_ago` (the press the shell saw,
/// within 0.25 s) becomes the player's device, and the player is connected. False: no
/// controller's lower face button was pressed then.
bool eg_input_use_pressed(int32_t player, int32_t milliseconds_ago);
/// The welcome flow's controller step: the controller whose button went down a moment ago
/// becomes player 1's (saved; a player that had it takes player 1's controller instead). Its
/// name, or "" when no controller button was pressed. Free with eg_free. Not during an editing
/// turn.
char* eg_input_claim_player_one(void);
/// Targets: "button:<id>", "stick:<id>:<up|down|left|right|modifier>", "motion:<id>".
void eg_input_clear(int32_t player, const char* target);
/// `name`: "deadzone", "range" or "modifier_scale".
void eg_input_set_stick_value(int32_t player, int32_t stick, const char* name, int32_t percent);
void eg_input_invert_stick(int32_t player, int32_t stick, bool vertical);
void eg_input_set_vibration(int32_t player, bool enabled, int32_t strength);

enum {
    EG_CAPTURE_WAITING = 0,
    EG_CAPTURE_MAPPED = 1, ///< An input arrived and is the target's mapping now
    EG_CAPTURE_ENDED = 2,  ///< Timed out, cancelled, or no capture runs
};
/// The next input (of the player's device) becomes the target's mapping. Poll every few
/// milliseconds with eg_input_capture_poll until it is no longer EG_CAPTURE_WAITING.
bool eg_input_capture_begin(int32_t player, const char* target);
int32_t eg_input_capture_poll(void);
/// A key press while a capture waits: NSEvent.keyCode and the first UTF-16 unit of
/// charactersIgnoringModifiers (0 for modifier keys).
void eg_input_capture_key(uint16_t virtual_key, uint16_t character);
void eg_input_capture_cancel(void);
/// The buttons held right now on player 1's controller, as a controller hotkey is stored
/// ("Home+Plus"; "" = none).
char* eg_input_held_chord(void);
/// While a chord is recorded (true) no controller hotkey fires. Not queued.
void eg_input_hotkeys_suspend(bool suspended);

// ---- Users ------------------------------------------------------------------------------------
// The console's user profiles (bridge_users.cpp). Changed only while the app is idle; every
// change is saved at once. The functions that return a string return "" on success, else the
// reason (English); free with eg_free. Not queued.

/// {"current": index of the user who plays, "max": 8, "locked": str (why users cannot be
///  changed now; "" = they can), "users": [{"index", "uuid", "name", "image": JPEG path|""}]}
char* eg_users_json(void);
/// `image_path`: a JPEG to copy as the picture ("" = none). `uuid`: "" for a new user; the id of
/// a removed user puts that user back (its save data was kept).
char* eg_users_add(const char* name, const char* image_path, const char* uuid);
char* eg_users_rename(const char* uuid, const char* name);
char* eg_users_set_image(const char* uuid, const char* image_path);
/// Removes the profile; the user's save data stays.
char* eg_users_remove(const char* uuid);
void eg_users_select(int32_t index);

// ---- Save history ------------------------------------------------------------------------------
// Kept copies of a game's save (bridge_history.cpp, frontend_common/save_history.h): one at each
// clean stop when the game saved (ui.save_history), and one at a game start when the save
// differs from every kept copy (a crash ended the last session). A restore swaps the save
// folders atomically and keeps the save it replaces as a "before_restore" copy (the undo).
// Program ids as in "Library". The functions that return a string return "" on success, else
// the reason (English); free with eg_free. Not queued; restore and undo only while idle.
// eg_shell_library_changed fires after a change.

/// {"sessions": [{"id", "kind": "session"|"before_restore"|"before_move_in", "started",
///  "ended": unix seconds, "played_seconds", "user_name", "picture": path|"", "bytes",
///  "unclean": taken at a game start, "restorable": its user is still on this Mac}] newest
///  first, "undo": id of the newest before_restore copy|"", "bytes": all copies, "pending": an
///  interrupted restore of this game could not be undone (the game does not start; see
///  eg_history_keep_as_is)}
char* eg_history_json(const char* program_id);
char* eg_history_restore(const char* program_id, const char* id);
/// Restores the newest before_restore copy (which keeps its own: undo again = redo).
char* eg_history_undo(const char* program_id);
/// Deletes every kept copy of the game; its save is not touched.
char* eg_history_clear(const char* program_id);
/// After "pending": the save stays as it is on disk; the restore's journal and staged folders
/// are moved aside (never deleted) and games start again.
char* eg_history_keep_as_is(void);

// ---- Applets ----------------------------------------------------------------------------------
// Answers to what a game's applets asked the shell to show (eg_shell_applet). Not queued.

/// The software keyboard's answer. `confirmed`: the user agreed to the game's question about
/// this text (the "check" event with "confirm").
void eg_applet_keyboard_submit(bool ok, const char* text, bool confirmed);
enum {
    EG_KEYBOARD_TEXT = 0,   ///< The text changed
    EG_KEYBOARD_CURSOR = 1, ///< Only the cursor moved
    EG_KEYBOARD_ENTER = 2,
    EG_KEYBOARD_CANCEL = 3,
};
/// The inline keyboard (the game draws the text itself): every change and the final decision.
void eg_applet_keyboard_inline(int32_t reply, const char* text, int32_t cursor);
/// The error display was read.
void eg_applet_error_finished(void);

// ---- Move-in ----------------------------------------------------------------------------------
// Other emulators' data on this Mac (bridge_movein.cpp, frontend_common/move_in). Their folders
// are only read. Sources are looked for under EDEN_NX2_MOVEIN_ROOT (tests) or the home folder.

/// Every source with something to bring over, JSON array of
/// {"source": "ryujinx"|"yuzu"|"citron"|"sudachi"|"suyu"|"eden", "name", "root",
///  "running": bool (its app is open: ask to quit it first), "keys": bool, "firmware": bool,
///  "firmware_files": n, "firmware_version": str ("" unknown), "users": [{"id", "name"}],
///  "last_user": id the source used last ("" unknown),
///  "saves": [{"program_id", "title", "source_user": id ("" for a device save),
///             "source_user_name", "device": bool, "bytes", "conflict": bool (this Mac's current
///             user has a save of the game already)}],
///  "play_time": [{"program_id", "title", "seconds", "last_played": unix (0 unknown)}],
///  "game_folders": [path]}
char* eg_movein_scan_json(void);
/// Copies from one source: `choice_json` {"source": id, "user": source user id ("" = the one it
/// used last), "keys", "firmware", "saves", "play_time", "game_folders": bool (default true)}.
/// Only what is new here: keys and firmware only when none are installed; play time is added
/// once per source; a save that exists here is replaced atomically (the save that was here is
/// kept for Undo, and in the save history once that exists). Queued, idle only. Progress and the outcome arrive as eg_shell_task events (kind
/// "movein"; cancel stops after the current item, what was copied stays and can be undone).
void eg_movein_run(const char* choice_json);
/// Undoes the newest move-in that is not undone yet (queued, idle only; eg_shell_task "movein").
/// A save played since the move-in stays (with the earlier one kept); undo can run again after
/// a failure or a crash.
void eg_movein_undo(void);
/// The move-in Undo takes (the newest not undone yet; else the newest): {"id", "source", "name", "root", "state": "running"|"done"|"cancelled"|
/// "interrupted"|"undoing"|"undone", "started", "ended", "undoable": bool (eg_movein_undo has
/// something to undo), "notes": [str], "actions": [{"kind": "keys"|"firmware"|"save"|"play_time"|
/// "last_played"|"game_folder", "state": "intent"|"done"|"failed"|"undone"|"rolled_back"|"kept",
/// ...}]};
/// "{}" when there was none.
char* eg_movein_state_json(void);

#ifdef __cplusplus
} // extern "C"
#endif
