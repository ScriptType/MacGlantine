// SPDX-FileCopyrightText: Copyright 2026 MacGlantine contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// C++ -> Swift: entry points the Swift shell implements with @_cdecl
// (Sources/App/EntryPoints.swift). Only the bridge (bridge_app.mm) calls them, on the main
// thread. Events carry no state: Swift pulls it again through eg_bridge.h.

#pragma once

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/// Builds the menu bar and shows the Library window (or hands over to the game window when a
/// game was booted from the command line before the shell started).
void eg_shell_start(void);
/// The game window is shown: `ns_view` is the content view of the game window (the NSWindow
/// is its window). NULL: the game window was hidden (the game stopped).
void eg_shell_game_window(void* ns_view);
void eg_shell_session_changed(void);
void eg_shell_library_changed(void);
void eg_shell_settings_changed(void);
void eg_shell_modal_changed(bool active);
/// Dock icon clicked / app activated: show the Library window if no window is visible.
void eg_shell_reopen(void);
/// A game file was opened in Finder (it is in the library's list already): play it, unless a game
/// is active.
void eg_shell_open_game(const char* path);
/// level: 0 info, 1 warning, 2 error.
void eg_shell_message(int32_t level, const char* text);

/// Stop, restart or quit needs the user's confirmation (action
/// EG_CONFIRM_STOP/RESTART/QUIT/RELAUNCH, reason EG_CONFIRM_ASK or EG_CONFIRM_EXIT_LOCKED,
/// eg_bridge.h). Agreeing calls
/// eg_session_confirmed(action); declining does nothing.
void eg_shell_confirm(int32_t action, int32_t reason);
/// Loading progress of the starting game: stage 0 preparing, 1 loading shaders (value of total),
/// 3 the first start of a game builds its compute shaders once (value of total;
/// eg_session_skip_precache ends it early), 2 launching; -1 the first frame is shown.
void eg_shell_loading(int32_t stage, uint64_t value, uint64_t total);
/// Number of shaders being built (sent when it changes while a game runs).
void eg_shell_shaders_building(int32_t count);
/// Frame rate, frame time (ms) and emulation speed (%; negative = not measured, as with multicore)
/// of the last stats interval. Sent with the app's 500 ms stats tick, only while the game runs
/// and the performance HUD is on (ui.hud_performance). frame_ms may be NaN after a stall.
void eg_shell_stats(double fps, double frame_ms, double speed);
/// path: "" if the screenshot could not be saved.
void eg_shell_screenshot_saved(const char* path);
/// eg_session_capture_cover: the picture (a temporary JPEG the shell deletes; "" = none).
void eg_shell_cover_captured(const char* path);
/// A boot failed: {"title", "path", "reason": plain English, "code": str, "detail": str,
/// "kind": "keys"|"file"|"addon"|"format"|"driver"|"relaunch"|"busy"|"later"|"" (which help to offer)}.
void eg_shell_load_failed(const char* json);
/// Fatal guest error while the game runs (it may keep running).
void eg_shell_guest_error(const char* text);
/// The host stops the game after a graphics fault (Common::HostFault::Kind: 1 device lost, 2 out
/// of graphics memory): the shell says so once the game is gone and offers Low memory mode.
/// 3: the graphics chip stands still; no offer, the Mac has to be restarted.
void eg_shell_graphics_fault(int32_t kind);
/// The emulation thread had to be terminated: offer a relaunch.
void eg_shell_relaunch_needed(const char* text);
/// "MacGlantine is still opening" (1 for a game, 2 for the Library, 0 takes it away); the answer is
/// eg_app_next_answer.
void eg_shell_next_question(int what);
/// Full screen on/off requested by the host app (controller hotkey).
void eg_shell_toggle_full_screen(void);
/// The game window is about to be hidden: leave full screen if it is in it (once).
void eg_shell_leave_full_screen(void);
/// The "Game Bar" controller hotkey fired while a game runs: the shell shows the bar for the
/// controller and asks for the pads with eg_session_take_pads. (It cannot fire while the bar
/// has the pads: hotkeys read what the game reads.)
void eg_shell_game_bar_pad(void);
/// The "Load or Remove amiibo" controller hotkey fired while a game waits for an amiibo: the
/// shell shows its file chooser (as Game > Load amiibo does).
void eg_shell_choose_amiibo(void);
/// A long task of the emulator: {"kind": "firmware", "state": "running"|"done"|"failed",
/// "fraction": 0-1 (negative: not measurable), "title": str, "detail": str}. "running" events
/// repeat as it goes on; one "done" or "failed" event ends it.
void eg_shell_task(const char* json);
/// A request or update from one of a game's applets, JSON with "applet" and "event":
/// keyboard/show {"inline", "ok", "header", "sub", "guide", "initial", "max", "min", "password",
///   "multiline", "denied": characters the game refuses, "allowed": if not "", the only
///   characters it takes, "can_cancel"}; keyboard/check {"confirm": bool, "message"} (the game's
///   answer to a submitted text: a refusal, or a question to confirm); keyboard/text {"text",
///   "cursor"} (inline: the game changed the text); keyboard/hide;
/// error/show {"code", "text"}; error/hide.
void eg_shell_applet(const char* json);
/// One step from the controller while the bar has the pads: 0 up, 1 down, 2 left, 3 right,
/// 4 accept (the lower face button), 5 back (the right one), 6 the direction was let go,
/// 7 the pads were taken away (the bar gives them up). Presses only, never repeats.
void eg_shell_pad_step(int32_t step);
/// A controller that held a seat of the running game was removed; its buttons and sticks were
/// let go first. Once per removal. `player` 0-7 = Player 1-8, 8 = the handheld seat; `name` is
/// the controller's name. (A reconnected pad takes its seat again without an event.)
void eg_shell_seat_lost(int32_t player, const char* name);

// ---- Dock menu and Spotlight ----
/// The Dock icon's menu (applicationDockMenu:): an NSMenu*, kept alive by the shell until the next
/// call; NULL: no menu of the app's own. Built on every call (AppKit asks at each right-click).
void* eg_shell_dock_menu(void);
/// A Spotlight result of the app was chosen (CSSearchableItemActionType): `id` is the item's
/// unique identifier (the game's program ID in hex).
void eg_shell_continue_activity(const char* id);

#ifdef __cplusplus
} // extern "C"
#endif
