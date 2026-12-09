// SPDX-FileCopyrightText: Copyright 2026 MacGlantine contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Save history (eg_bridge.h, "Save history"): the kept copies of a game's save.

#include <charconv>
#include <system_error>

#include "yuzu/native_shell/bridge/bridge_internal.h"
#include "yuzu/native_shell/bridge/eg_bridge.h"
#include "yuzu/native_shell/native_shell.h"

using NativeShell::GetHost;
using NativeShell::Bridge::Dup;
using NativeShell::Bridge::Str;

namespace {

/// "0400C3F00006E000" -> id; 0 for anything else.
u64 ProgramId(const char* hex) {
    const std::string text = Str(hex);
    u64 id = 0;
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), id, 16);
    return error == std::errc{} && end == text.data() + text.size() ? id : 0;
}

constexpr const char* no_game = "This game has no title ID, so no save history is kept for it.";

} // namespace

extern "C" {

char* eg_history_json(const char* program_id) {
    const u64 id = ProgramId(program_id);
    if (id == 0) {
        return Dup(R"({"sessions":[],"undo":"","bytes":0})");
    }
    return Dup(GetHost().HistoryJson(id));
}

char* eg_history_restore(const char* program_id, const char* id) {
    const u64 title = ProgramId(program_id);
    return Dup(title == 0 ? no_game : GetHost().HistoryRestore(title, Str(id)));
}

char* eg_history_undo(const char* program_id) {
    const u64 title = ProgramId(program_id);
    return Dup(title == 0 ? no_game : GetHost().HistoryUndo(title));
}

char* eg_history_clear(const char* program_id) {
    const u64 title = ProgramId(program_id);
    return Dup(title == 0 ? no_game : GetHost().HistoryClear(title));
}

char* eg_history_keep_as_is(void) {
    return Dup(GetHost().HistoryKeepAsIs());
}

} // extern "C"
