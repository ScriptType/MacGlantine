// SPDX-FileCopyrightText: Copyright 2026 MacGlantine contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Helpers shared by the bridge_*.{cpp,mm} files (not part of the C API).

#pragma once

#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <string_view>

#include <nlohmann/json.hpp>

namespace NativeShell::Bridge {

/// malloc'd copy for a `char*` result (freed by the caller with eg_free).
inline char* Dup(std::string_view text) {
    char* out = static_cast<char*>(std::malloc(text.size() + 1));
    std::memcpy(out, text.data(), text.size());
    out[text.size()] = '\0';
    return out;
}

inline char* DupJson(const nlohmann::json& value) {
    return Dup(value.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace));
}

inline std::string Str(const char* text) {
    return text != nullptr ? std::string{text} : std::string{};
}

/// Runs `work` from the host's event loop after the current AppKit action has returned. While
/// it runs the shell is told a modal dialog may be up (work that opens one blocks here until it
/// closes), and the dialog it opens is made key.
void Queue(std::function<void()> work);

// ---- The host's event loop (defined once per host app) -----------------------------------------

/// Runs `work` on the main thread in a later pass of the event loop, in the order of the calls.
void Invoke(std::function<void()> work);
/// The same for work that only notifies (coalesced events): after what Invoke has queued.
void Soon(std::function<void()> work);
/// Runs `work` on the main thread once `milliseconds` have passed.
void After(int milliseconds, std::function<void()> work);
/// A modal dialog of the host app is up (its nested event loop runs).
bool ModalActive();
/// Queued work is about to run: when it opens a modal dialog of the host app, that dialog
/// becomes key (`activate`: the app was active when the user asked for the work).
void RaiseDialogOpenedByWork(bool activate);

/// Lets the app's windows draw and take input once, from inside long work on the main thread
/// (a task reporting progress). Anything the user starts meanwhile is queued or refused by the
/// modal state the queued work runs under.
void PumpEvents();

/// Ends a controllers editing turn without keeping it (the session or the app goes away).
void EndInputEditing();

/// Rolls back a move-in a crash interrupted (bridge_movein.cpp); before the shell starts.
void MoveInRecover();

} // namespace NativeShell::Bridge
