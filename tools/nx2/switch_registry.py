#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
# SPDX-License-Identifier: GPL-3.0-or-later
"""Switch registry: the table of every environment switch and setting the Settings UI shows.

Source of truth: src/common/nx2_switch_registry.jsonl (one JSON object per line, hand-edited
after the first import). The app compiles src/common/nx2_switch_registry.inc, generated from it.

  switch_registry.py import --catalogue settings-all.jsonl --bundle-switches <app>/Contents/MacOS/nx2_switches.txt
        one-time bootstrap from the settings catalogue; verifies every name
        against the code, writes the jsonl and prints the excluded names (--excluded-out FILE).
  switch_registry.py gen        regenerate the .inc from the jsonl
  switch_registry.py check      every EDEN_*/MESA_KK_* name the code (src, .swift included) or the
        KosmicKrisp tree (getenv/debug_get_*_option) reads is in the registry,
        every active row has a reader (MESA_* rows: in the KosmicKrisp tree, --mesa DIR), every
        setting row names a Setting<> ini key, and the .inc matches the jsonl. Exit 1 on failure.

Row fields (jsonl):
  id            stable id: the env name, the Settings member name, or "ui.<member>" (UISettings)
  kind          env | setting | ui_setting
  name          env var name or ini key
  label         short English label
  description   one English line
  type          bool | presence | int | float | enum | flags | string | path
                presence: on when merely set (any value, even 0): off removes the line
                flags: comma-separated subset of choices
  choices       list (enum/flags)
  min, max      range (int/float), strings, may be empty
  on, off       values the user file gets for bool rows ("1"/"0"); presence: on only
  default       machine default ("" when it is derived or unknown; settings: the Setting's own)
  default_text  human-readable code default
  shipped       Contents/MacOS/nx2_switches.txt value at import time ("" = not in the file)
  tier          user | advanced | developer | test
  pane          general | system | graphics | input | audio | firmware | profiles | library |
                shortcuts | advanced | developer   (the panes of the Settings window; developer =
                the hidden Developer group's Switches table, all developer/test rows)
  section       group heading inside the pane ("" = none)
  order         position inside the pane (rows sort by order, then label); 0 = unordered
  subsystem     cpu | kernel | memory | services | gpu | shader | driver | audio | input | frontend
  apply         immediately | next_game_start | after_relaunch  (env rows: after_relaunch, the
                user file becomes the environment only at process start)
  read          when the code reads it (process-start, boot, per-call, ...): what a live
                conversion would have to change
  risk          none | perf | visual | correctness | crash
  per_game      Setting is switchable (per-game capable); env rows: false
  quick         shown in Quick Settings (only apply=immediately rows)
  system_apply  setting rows that System::ApplySettings pushes to a running game (the Settings
                window calls it after a change while a game runs)
  reader        file:line of one verified reader
  status        active | excluded
  reason        why an excluded row is excluded (excluded rows are not compiled in; they exist
                so the check knows the name is deliberately not shown)
"""

import argparse
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
JSONL = ROOT / 'src/common/nx2_switch_registry.jsonl'
INC = ROOT / 'src/common/nx2_switch_registry.inc'
GENERATED = 'src/common/nx2_switch_registry.inc'  # holds every name: not a reader
# The KosmicKrisp (Mesa) source tree, for the MESA_* rows: --mesa DIR or KK_MESA_DIR.
DEFAULT_MESA = Path(os.environ['KK_MESA_DIR']) if os.environ.get('KK_MESA_DIR') else None

CODE_EXT = {'.cpp', '.h', '.hpp', '.c', '.cc', '.mm', '.m', '.inc', '.swift'}
SKIP_DIRS = ('src/android/', 'src/tests/', 'src/dedicated_room/', 'src/yuzu_room_standalone/')
# Names checked in src: the switch prefixes, any literal. Others (HOME, XDG_*) are system
# variables. Driver/loader prefixes are checked only on lines that touch the environment (their
# literals are also Vulkan extension and enum names).
SWITCH_RE = re.compile(r'^(EDEN_|MESA_KK_)')
DRIVER_RE = re.compile(r'^(KK_|MTL_|VK_|MESA_)')
ENV_LINE_RE = re.compile(r'getenv|setenv|unsetenv|putenv|qgetenv|qputenv|environ|'
                         r'debug_get_\w*option|os_get_option|DEBUG_GET_ONCE_', re.I)
# A literal inside the arguments of a log or error call is a message, not a reader (a heuristic:
# the call's parentheses are followed across lines), unless it is the argument of an
# environment read in there (getenv, an *Env*/*Flag* helper, ...).
LOG_CALL_RE = re.compile(r'\b(?:LOG_[A-Z]+|f?printf|report_failure|ASSERT\w*|UNREACHABLE_MSG|'
                         r'throw\s+[\w:]+)\s*\(')
ENV_CALL_BEFORE_RE = re.compile(r'(?:getenv|setenv|unsetenv|putenv|qgetenv|\w*[Ee]nv\w*|'
                                r'\w*Flag\w*|\bset|not_zero)\s*\(\s*L?$')
LIT_RE = re.compile(r'L?"([A-Z][A-Z0-9_]{2,})"')

FIELDS = ['id', 'kind', 'name', 'label', 'description', 'type', 'choices', 'min', 'max', 'on',
          'off', 'default', 'default_text', 'shipped', 'tier', 'pane', 'section', 'order',
          'subsystem', 'apply', 'read', 'risk', 'per_game', 'quick', 'system_apply', 'reader',
          'status', 'reason']
TYPES = ['bool', 'presence', 'int', 'float', 'enum', 'flags', 'string', 'path']
TIERS = ['user', 'advanced', 'developer', 'test']
PANES = ['general', 'system', 'graphics', 'input', 'audio', 'firmware', 'profiles', 'library',
         'shortcuts', 'advanced', 'developer', 'overlays']
APPLY = ['immediately', 'next_game_start', 'after_relaunch']
RISKS = ['none', 'perf', 'visual', 'correctness', 'crash']
KINDS = ['env', 'setting', 'ui_setting']


# --------------------------------------------------------------------------------------------
# Code index
# --------------------------------------------------------------------------------------------

def strip_comment(line, in_block):
    """Returns (code part of the line, still in a block comment)."""
    out = ''
    i = 0
    while i < len(line):
        if in_block:
            end = line.find('*/', i)
            if end < 0:
                return out, True
            i = end + 2
            in_block = False
            continue
        # string literals may contain // or /*: walk them
        c = line[i]
        if c == '"':
            j = i + 1
            while j < len(line) and line[j] != '"':
                j += 2 if line[j] == '\\' else 1
            out += line[i:j + 1]
            i = j + 1
            continue
        if line.startswith('//', i):
            return out, False
        if line.startswith('/*', i):
            in_block = True
            i += 2
            continue
        out += c
        i += 1
    return out, in_block


def log_mask(code, state):
    """Which characters of a code line are message text inside a log/error call's parentheses.
    `state` = (paren depth inside the log call, depth at which an environment read opened inside
    it or None) carries an unclosed call over from the previous line. Literals in an environment
    read's arguments (getenv(...) inside LOG_INFO(...)) are not masked. Returns (mask, state)."""
    depth, env_depth = state
    mask = [False] * len(code)
    starts = {m.end() - 1 for m in LOG_CALL_RE.finditer(code)}
    i = 0
    while i < len(code):
        c = code[i]
        if depth == 0 and i in starts:
            depth = 1
            i += 1
            continue
        if c == '"':
            j = i + 1
            while j < len(code) and code[j] != '"':
                j += 2 if code[j] == '\\' else 1
            if depth > 0 and env_depth is None:
                mask[i:j + 1] = [True] * (min(j + 1, len(code)) - i)
            i = j + 1
            continue
        if depth > 0:
            if c == '(':
                if env_depth is None and ENV_CALL_BEFORE_RE.search(code[:i + 1]):
                    env_depth = depth
                depth += 1
            elif c == ')':
                depth -= 1
                if env_depth is not None and depth == env_depth:
                    env_depth = None
        i += 1
    return mask, (depth, env_depth)


def index_literals(base, rel_root, name_filter):
    """{NAME: [rel/path:line, ...]} for string literals in code (comments and log/error message
    lines skipped). Entries on lines that touch the environment are marked with a trailing '*'."""
    found = {}
    for path in sorted(base.rglob('*')):
        if path.suffix not in CODE_EXT or not path.is_file():
            continue
        rel = path.relative_to(rel_root).as_posix()
        if rel.startswith(SKIP_DIRS) or '/.omc/' in rel or rel == GENERATED:
            continue
        try:
            text = path.read_text(errors='replace')
        except OSError:
            continue
        in_block = False
        state = (0, None)
        previous = ''
        for number, line in enumerate(text.splitlines(), 1):
            code, in_block = strip_comment(line, in_block)
            # Inside or opening a log call (the opening line may hold no literal at all).
            if state[0] > 0 or LOG_CALL_RE.search(code):
                mask, state = log_mask(code, state)
            else:
                mask = None
            # An environment read split over lines ("getenv(" + next line "NAME") is still one.
            env_line = bool(ENV_LINE_RE.search(code) or ENV_LINE_RE.search(previous[-40:]))
            previous = code
            if '"' not in code:
                continue
            for m in LIT_RE.finditer(code):
                if mask is not None and mask[m.start()]:
                    continue
                name = m.group(1)
                if name_filter(name):
                    found.setdefault(name, []).append(f'{rel}:{number}' + ('*' if env_line else ''))
    return {name: sites for name, sites in found.items()}


def site(entry):
    return entry.rstrip('*')


def src_index():
    return index_literals(ROOT / 'src', ROOT, lambda n: True)


def mesa_index(mesa):
    if mesa is None or not (mesa / 'src').is_dir():
        return None
    return index_literals(mesa / 'src', mesa,
                          lambda n: n.startswith(('MESA_', 'NIR_', 'GALLIUM_', 'VK_', 'KK_')))


def parse_settings():
    """[(member, ini_key, category, switchable, struct)] for Settings::values and ShellSettings."""
    out = []
    for struct, rel in (('setting', 'src/common/settings.h'),
                        ('ui_setting', 'src/frontend_common/shell_settings.h')):
        text = (ROOT / rel).read_text()
        for m in re.finditer(r'(Switchable)?Setting<([^;{]*?)>\s+(\w+)\s*\{\s*linkage\s*,(.*?)\};',
                             text, re.S):
            key = re.search(r'"([A-Za-z0-9_]+)"\s*,\s*Category::(\w+)', m.group(4))
            if key:
                out.append((m.group(3), key.group(1), key.group(2), bool(m.group(1)), struct))
    return out


# Settings members read through a macro that pastes the name (no literal member access).
INDIRECT_CONSUMERS = {
    f'{name}_applet_mode': 'src/core/hle/service/am/service/library_applet_creator.cpp:30'
    for name in ('cabinet', 'controller', 'data_erase', 'error', 'net_connect', 'player_select',
                 'swkbd', 'mii_edit', 'web', 'shop', 'photo_viewer', 'offline_web', 'login_share',
                 'wifi_web_auth', 'my_page')
}
# The Swift native shell reads these through the settings bridge (eg_settings_bool by id); Swift
# sources are not scanned.
INDIRECT_CONSUMERS.update({
    'keep_library_open': 'src/yuzu/native_shell/Sources/Game/GameController.swift',
    'spotlight': 'src/yuzu/native_shell/Sources/App/Spotlight.swift',
    'select_user_on_boot': 'src/yuzu/native_shell/Sources/App/Shell.swift',
    'fullscreen': 'src/yuzu/native_shell/Sources/Settings/Preferences.swift',
    'show_developer_features': 'src/yuzu/native_shell/Sources/App/MainMenu.swift',
    'show_game_bar': 'src/yuzu/native_shell/Sources/Game/GameController.swift',
    'auto_hide_interface': 'src/yuzu/native_shell/Sources/Game/GameController.swift',
    'game_bar_position': 'src/yuzu/native_shell/Sources/Game/HUD.swift',
    'hud_performance': 'src/yuzu/native_shell/Sources/Game/HUD.swift',
    'hud_performance_position': 'src/yuzu/native_shell/Sources/Game/HUD.swift',
    'hud_shaders': 'src/yuzu/native_shell/Sources/Game/HUD.swift',
    'hud_shaders_position': 'src/yuzu/native_shell/Sources/Game/HUD.swift',
    'hud_notices': 'src/yuzu/native_shell/Sources/Game/HUD.swift',
    'hud_notices_position': 'src/yuzu/native_shell/Sources/Game/HUD.swift',
    'hud_size': 'src/yuzu/native_shell/Sources/Game/HUD.swift',
})
# Rows added ahead of their reader (registry ids): the comfort features
# (plans/comfort-features-plan-2026-12-08.md) land every row in one commit so the lanes do not
# conflict on the generated .inc. The check accepts them without a reader; it names an entry that
# has one, so the entries can be removed once all lanes have merged.
PENDING_READERS = {}
# Where a Setting is only declared, written to or from the ini, or shown in a dialog: not a reader.
NOT_CONSUMERS = ('src/common/settings.h', 'src/frontend_common/shell_settings.h',
                 'src/frontend_common/shell_config.cpp', 'src/frontend_common/config.cpp', 'src/tests/')


def setting_consumers():
    """{member: [rel/path:line]} of reads of a Settings/UISettings member outside its declaration,
    the ini code and the configuration dialogs."""
    found = {}
    for path in sorted((ROOT / 'src').rglob('*')):
        if path.suffix not in CODE_EXT or not path.is_file():
            continue
        rel = path.relative_to(ROOT).as_posix()
        if rel.startswith(NOT_CONSUMERS) or rel == GENERATED:
            continue
        in_block = False
        for number, line in enumerate(path.read_text(errors='replace').splitlines(), 1):
            code, in_block = strip_comment(line, in_block)
            for m in re.finditer(r'\b(?:values|settings)\s*(?:\.|->)\s*(\w+)', code):
                found.setdefault(m.group(1), []).append(f'{rel}:{number}')
    for member, where in INDIRECT_CONSUMERS.items():
        found.setdefault(member, []).append(where)
    return found


def string_settings():
    """Settings::values members of type std::string."""
    text = (ROOT / 'src/common/settings.h').read_text()
    return set(re.findall(r'Setting<std::string>\s+(\w+)\s*\{', text))


def parse_translations():
    """{(struct, member): label} from the Qt translation table (labels only). The table went with
    the Qt app; `import` (the bootstrap from the catalogue) then takes its labels from the rows."""
    table = ROOT / 'src/qt_common/config/shared_translation.cpp'
    if not table.is_file():
        return {}
    text = table.read_text()
    out = {}
    for m in re.finditer(r'INSERT\(\s*(Settings|UISettings)\s*,\s*(\w+)\s*,\s*tr\(\s*"((?:[^"\\]|\\.)*)"',
                         text):
        struct = 'setting' if m.group(1) == 'Settings' else 'ui_setting'
        label = m.group(3).replace('&&', '&').replace('&', '').strip().rstrip(':').strip()
        if label:
            out.setdefault((struct, m.group(2)), label)
    return out


# --------------------------------------------------------------------------------------------
# Import (bootstrap from the catalogue)
# --------------------------------------------------------------------------------------------

AUDIENCE_TIER = {'user': 'user', 'advanced': 'advanced', 'dev-diagnostic': 'developer',
                 'test-only': 'test'}

# Names that the code reads but that are not switches for the user: internal markers, values
# the app sets itself, system variables. (Mac-irrelevant names are listed separately.)
INTERNAL = {
    'EDEN_NX2_SWITCHES_APPLIED': 'internal marker of the switch-file re-exec',
    'MESA_KK_PSO_NAMESPACE': 'set by the emulator itself at every game boot (core.cpp)',
    'VK_DRIVER_FILES': 'set to the bundled KosmicKrisp ICD by the app; only a development bundle without one reads it',
    'VK_ICD_FILENAMES': 'always unset by the app (SelectDriver)',
    'VK_ADD_DRIVER_FILES': 'always unset by the app (SelectDriver)',
    'VK_LOADER_DRIVERS_SELECT': 'always unset by the app (SelectDriver)',
    'VK_LOADER_DRIVERS_DISABLE': 'always unset by the app (SelectDriver)',
    'VK_LOADER_LAYERS_DISABLE': 'set to ~implicit~ by the app unless already set (SelectDriver)',
    'YUZU_DO_STARTUP_CHECKS': 'internal marker of the Vulkan startup-check child process',
    'DISTPACK_SWITCHES': 'packaging-time input of tools/distpack.py, not read by the app',
    'HOME': 'system variable, not an emulator switch',
    'XDG_DATA_HOME': 'system variable, not an emulator switch',
    'XDG_CONFIG_HOME': 'system variable, not an emulator switch',
    'XDG_CACHE_HOME': 'system variable, not an emulator switch',
    'LOGNAME': 'system variable, not an emulator switch',
    'USERNAME': 'system variable, not an emulator switch',
    'USER': 'system variable, not an emulator switch',
}
MAC_IRRELEVANT_ENV = {
    'APPDATA': 'Windows only',
    'APPIMAGE': 'Linux AppImage only',
    'DISPLAY': 'X11 only (#ifdef __unix__, not compiled on macOS)',
    'QT_QPA_PLATFORM': 'X11/Wayland only (#ifdef __unix__, not compiled on macOS)',
    'NSIGHT_LAUNCHED': 'OpenGL/NVIDIA only',
    'NVTX_INJECTION64_PATH': 'OpenGL/NVIDIA only',
    'PERF_BUILDID_DIR': 'Dynarmic x64 backend only, not compiled on Apple Silicon',
    'FD_MESA_DEBUG': 'Freedreno/Turnip (Android) only',
    'FD_RD_DUMP': 'Freedreno/Turnip (Android) only',
    'IR3_SHADER_DEBUG': 'Freedreno/Turnip (Android) only',
    'TU_BREADCRUMBS': 'Freedreno/Turnip (Android) only',
    'TU_DEBUG': 'Freedreno/Turnip (Android) only',
}
# Compiled out of the shipped (release, NDEBUG) KosmicKrisp build although the literal exists.
COMPILED_OUT = {
    'NIR_DEBUG': 'compiled out of the release KosmicKrisp build (NDEBUG)',
    'NIR_SKIP': 'compiled out of the release KosmicKrisp build (NDEBUG)',
    'NIR_SHADER_BISECT_LO': 'compiled out of the release KosmicKrisp build (NDEBUG)',
    'NIR_SHADER_BISECT_HI': 'compiled out of the release KosmicKrisp build (NDEBUG)',
}
DEAD_FLAGS = {('MESA_KK_DEBUG', 'nir'): 'KK_DEBUG_NIR has no reader in the driver'}

# Settings that are not shown (mac-irrelevant, removed features, dead, internal state).
SETTING_EXCLUDE = {
    'renderer_backend': 'not saved: Vulkan through the bundled KosmicKrisp is the only renderer',
    'dyna_state': 'ignored on KosmicKrisp (always EDS3)',
    'enable_compute_pipelines': 'Intel-only',
    'enable_nsight_aftermath': 'NVIDIA-only',
    'disable_wgi_xinput': 'Windows-only',
    'enable_raw_input': 'Windows-only',
    'emulate_bgr565': 'Android-only',
    'use_optimized_vertex_buffers': 'not in the macOS build',
    'patch_old_qcom_drivers': 'not in the macOS build',
    'web_api_url': 'web service is off in the macOS build',
    'eden_username': 'web service is off in the macOS build',
    'eden_token': 'web service is off in the macOS build',
    'ui.check_for_updates': 'update checker is off in the macOS build',
    'ui.enable_discord_presence': 'Discord presence is off in the macOS build',
    'ui.enable_gamemode': 'Linux-only feature',
    'ui.gui_force_x11': 'not in the macOS build',
    'ui.gui_hide_backend_warning': 'not in the macOS build',
    'ui.language': 'UI language picker removed (English-only UI, owner)',
    'sound_index': 'dead: nothing reads it',
    'debug_knobs': 'dead: GetDebugKnobAt has no callers',
    'pause_tas_on_load': 'dead: no consumer outside the TAS dialog',
    'use_virtual_sd': 'dead: no consumer',
    'current_speed_mode': 'runtime state (turbo/slow hotkeys), not a setting',
    'custom_rtc': 'date-picker helper of custom_rtc_offset (save=false); nothing reads it',
    'first_launch': 'internal state, not a setting',
    'ui.first_start': 'internal state, not a setting',
    'ui.callout_flags': 'internal state, not a setting',
    'ui.favorites_expanded': 'game-list view state, not a setting',
    'ui.show_fw_warning': 'internal state (dismissed warning), not a setting',
}
SETTING_EXCLUDE_CATEGORY = {
    'Multiplayer': 'multiplayer rooms removed',
    'WebService': 'web service is off in the macOS build',
}

# Corrections after checking the readers (the catalogue's free text does not parse cleanly).
ROW_FIX = {
    'EDEN_NX2_SPARSE_IMAGES': {'type': 'string', 'choices': []},
    'EDEN_NX2_PROV_CRD': {'choices': ['observe', 'gpumod', 'flush'], 'default': 'observe'},
    'EDEN_NX2_PREP': {'default': 'worker'},
    'EDEN_NX2_PACE_SLEEP': {'default': 'host'},
    'EDEN_NX2_IDLE_POLL_WAIT': {'default': 'wfe'},
    'EDEN_NX2_INVARIANT_POSITION': {'default': '1'},
}

# Apply-class corrections from settings-system-notes.md ("flag false, but read per call"):
# applet modes are read at each applet launch, time_zone_index is pushed by
# System::ApplySettings, barrier_feedback_loops is read per draw.
APPLET_MODES = ('cabinet', 'controller', 'data_erase', 'error', 'net_connect', 'player_select',
                'swkbd', 'mii_edit', 'web', 'shop', 'photo_viewer', 'offline_web', 'login_share',
                'wifi_web_auth', 'my_page')
SETTING_APPLY = {f'{name}_applet_mode': 'immediately' for name in APPLET_MODES}
SETTING_APPLY.update({'time_zone_index': 'immediately', 'barrier_feedback_loops': 'immediately'})
# Review 2026-11-13: the clock settings scale the absolute counters (core_timing.cpp:235-243,
# gpu.cpp:181-183), so a live change makes guest time jump or run backwards; the macro HLE
# program is chosen at macro upload (macro.cpp:2162); log_filter is applied only in the
# MainWindow constructor and the Debug tab's apply.
SETTING_APPLY.update({'cpu_clock': 'next_game_start', 'gpu_clock': 'next_game_start',
                      'sync_core_speed': 'next_game_start', 'disable_macro_hle': 'next_game_start',
                      'log_filter': 'after_relaunch'})

QUICK = {'use_speed_limit', 'vsync_mode', 'scaling_filter', 'use_docked_mode', 'volume',
         'audio_muted', 'anti_aliasing'}

CATEGORY_PANE = {
    'UiGeneral': 'general', 'Ui': 'general', 'UiGameList': 'library', 'Screenshots': 'general',
    'UiAudio': 'general', 'Miscellaneous': 'general', 'Paths': 'library',
    'Renderer': 'graphics', 'RendererAdvanced': 'graphics', 'RendererHacks': 'graphics',
    'RendererExtensions': 'graphics', 'RendererDebug': 'developer',
    'DebuggingGraphics': 'developer', 'Debugging': 'developer', 'Cpu': 'system',
    'CpuUnsafe': 'system', 'CpuDebug': 'system', 'Core': 'system', 'System': 'system',
    'LibraryApplet': 'system', 'Audio': 'audio', 'SystemAudio': 'audio', 'Controls': 'input',
    'DataStorage': 'library', 'Network': 'system', 'Services': 'system',
}
SETTING_PANE = {
    'speed_limit': 'graphics', 'use_speed_limit': 'graphics', 'turbo_speed_limit': 'graphics',
    'slow_speed_limit': 'graphics', 'cpu_clock': 'system', 'gpu_clock': 'system',
    'ui.mute_when_in_background': 'general', 'log_flush_line': 'developer',
    'censor_username': 'advanced', 'ui.show_console': 'developer', 'log_filter': 'developer',
    'gpu_hot_waits': 'system',
}
CATEGORY_SUBSYSTEM = {
    'Cpu': 'cpu', 'CpuUnsafe': 'cpu', 'CpuDebug': 'cpu', 'Core': 'cpu', 'Audio': 'audio',
    'SystemAudio': 'audio', 'UiAudio': 'audio', 'Controls': 'input',
    'Renderer': 'gpu', 'RendererAdvanced': 'gpu', 'RendererHacks': 'gpu',
    'RendererExtensions': 'gpu', 'RendererDebug': 'gpu', 'DebuggingGraphics': 'gpu',
    'LibraryApplet': 'services', 'System': 'services', 'Network': 'services',
    'DataStorage': 'services', 'Debugging': 'services',
}

# Env rows of user/advanced tier that belong in Graphics (the rest goes to System).
DISPLAY_ENV = {
    'EDEN_NX2_VRAM_LIMIT_MIB', 'EDEN_NS2_FULL_TEXTURES', 'EDEN_NX2_INVARIANT_POSITION',
    'EDEN_NX2_SWAP_INTERVAL', 'EDEN_NX2_PACE_SLEEP', 'EDEN_NX2_VSYNC_PACING',
    'MESA_KK_COMPILE_SLOTS', 'MESA_KK_BINCACHE', 'MESA_KK_PSO_ARCHIVE', 'MESA_KK_COMPACT',
    'MESA_KK_COMPACT_EXIT_MS', 'MESA_KK_PSO_ARCHIVE_INTERVAL',
    'MESA_SHADER_CACHE_DIR', 'MESA_SHADER_CACHE_DISABLE',
    'EDEN_NX2_CROP_WIDTH',
    'MESA_SHADER_CACHE_MAX_SIZE', 'MESA_VK_WSI_PRESENT_MODE',
    'EDEN_NX2_TC_EXPECTED_MIB', 'EDEN_NX2_TC_CRITICAL_MIB',
    'EDEN_NX2_CROP_HEIGHT', 'EDEN_NX2_VSYNC_HZ',
}
LOGGING_TOKENS = ('LOG', 'TRACE', 'DUMP', 'STATS', 'CENSUS', 'CAPTURE', 'PROF', 'TIMELINE',
                  'SAMPLE', 'AUDIT', 'HISTORY', 'PROV', 'STAMPS', 'METER', 'LEVEL', 'SUMMARY',
                  'RECORD', 'DIAG')

ENV_LABELS = {
    'EDEN_NX2_READBACK_PREFETCH_KIB': 'Readback prefetch size (KiB)',
    'EDEN_NX2_VRAM_LIMIT_MIB': 'Graphics memory limit (MiB)',
    'EDEN_NX2_INVARIANT_POSITION': 'Invariant vertex positions',
    'EDEN_NX2_PREP': 'Draw preparation',
    'EDEN_NX2_GPU_HOT_WAIT': 'GPU thread hot wait',
    'EDEN_NX2_BACK_HOT_WAIT': 'GPU back thread hot wait',
    'EDEN_NX2_AUTO_STUB': 'Auto-stub unimplemented services',
    'EDEN_NX2_SWAP_INTERVAL': 'Forced swap interval',
    'EDEN_NX2_PACE_SLEEP': 'Frame pacing wait',
    'EDEN_NX2_VSYNC_PACING': 'Display-clock V-Sync pacing',
    'EDEN_NS2_FULL_TEXTURES': 'Full-resolution Switch 2 textures',
    'EDEN_NX2_AB_PERIOD': 'A/B period',
    'EDEN_NX2_DIAG': 'Diagnostics',
    'EDEN_NX2_PERF_TRIGGER': 'Performance counters trigger',
    'EDEN_NX2_PERF_WINDOW': 'Performance counter window',
    'EDEN_NX2_FPS_LOG': 'Frame rate log',
    'EDEN_NX2_FRAME_TIMELINE': 'Frame timeline',
    'EDEN_NX2_FRAME_TIMELINE_OUT': 'Frame timeline output file',
    'MESA_KK_COMPILE_SLOTS': 'Concurrent pipeline compiles',
    'MESA_KK_BINCACHE': 'Metal shader binary cache',
    'MESA_KK_PSO_ARCHIVE': 'Pipeline state archives',
    'MESA_KK_COMPACT': 'Pipeline archive compaction',
    'MESA_KK_STATS': 'Driver performance counters',
    'MESA_KK_PIPELINE_LOG': 'Driver pipeline log',
    'MESA_KK_DEBUG': 'Driver debug flags',
    'MESA_KK_EXPERIMENTAL': 'Driver experimental features',
    'MESA_SHADER_CACHE_DIR': 'Driver cache folder',
    'MESA_SHADER_CACHE_DISABLE': 'Disable driver shader caches',
    'MESA_SHADER_CACHE_MAX_SIZE': 'Driver shader cache size',
    'MESA_VK_WSI_PRESENT_MODE': 'Forced present mode',
    'EDEN_NX2_CNTPCT_PAUSE': 'Counter poll yield (Dynarmic)',
    'EDEN_NX2_ASTC_ARRAY_MIB': 'ASTC array trim limit (MiB)',
    'EDEN_NX2_HV_READ_LOCK_RETRY_US': 'Hypervisor read lock retry (us)',
    'EDEN_NX2_PREP_LAG': 'Draw preparation lead',
    'EDEN_NX2_TC_CRITICAL_MIB': 'Texture cache critical threshold (MiB)',
    'EDEN_NX2_TC_EXPECTED_MIB': 'Texture cache expected threshold (MiB)',
    'EDEN_NX2_RO_SHADOW_BUDGET_KIB': 'Read-only shadow budget (KiB)',
    'EDEN_NX2_RO_SHADOW_CAP_KIB': 'Read-only shadow size cap (KiB)',
    'EDEN_NX2_RO_SHADOW_CMP_KIB': 'Read-only shadow compare budget (KiB)',
    'EDEN_NX2_RO_SHADOW_COUNT': 'Read-only shadow count',
    'EDEN_NX2_TABLE_PTR_REACH_MIB': 'Table pointer reach (MiB)',
    'EDEN_NX2_VSYNC_LEAD_US': 'V-Sync present lead (us)',
    'MESA_KK_PSO_ARCHIVE_INTERVAL': 'Pipeline archive interval',
    'MESA_KK_COMPACT_EXIT_MS': 'Compaction time at quit (ms)',
}
ACRONYMS = {'HV', 'GPU', 'CPU', 'SSBO', 'TIC', 'TSC', 'IPC', 'SVC', 'LRU', 'VRAM', 'PSO', 'MSL',
            'FB', 'KK', 'MME', 'ASTC', 'TLB', 'DMA', 'ID', 'ID', 'RT', 'WFE', 'QOS', 'VI', 'EDS',
            'FADD', 'SPIRV', 'NIR', 'WSI', 'VK', 'BO', 'PB', 'GPFIFO', 'AB', 'UBO', 'CRD', 'PC',
            'MMU', 'JIT', 'HLE', 'TC', 'NVDEC', 'VDEC', 'IO', 'FPS', 'HMMA', 'GCM', 'BC', 'CB',
            'DS', 'ISB', 'MTL', 'VA', 'PA', 'RO', 'RW', 'FOZ', 'API', 'SM', 'OS', 'T3', 'IR',
            '3D', '2D', 'MIB', 'KIB', 'MB', 'US', 'MS', 'HZ'}
UNITS = {'US': 'us', 'MS': 'ms', 'MIB': 'MiB', 'KIB': 'KiB', 'MB': 'MB', 'HZ': 'Hz'}


def humanize(name):
    for prefix in ('EDEN_NX2_', 'EDEN_NATIVE_', 'EDEN_NS2_', 'EDEN_METAL_', 'MESA_KK_', 'MESA_'):
        if name.startswith(prefix):
            name = name[len(prefix):]
            break
    words = name.split('_')
    unit = ''
    if len(words) > 1 and words[-1] in UNITS:
        unit = f' ({UNITS[words[-1]]})'
        words = words[:-1]
    out = []
    for word in words:
        if word == 'AB':
            out.append('A/B')
        elif word in ACRONYMS:
            out.append(word)
        else:
            out.append(word.lower())
    text = ' '.join(out)
    return (text[:1].upper() + text[1:] + unit) if text else name


def one_line(text):
    text = ' '.join(str(text or '').split())
    return text


def subsystem_of(reader):
    path = reader.split(':')[0]
    if path.startswith('mesa:'):
        return 'driver'
    rules = [('src/core/arm/', 'cpu'), ('src/dynarmic/', 'cpu'), ('src/core/hle/kernel/', 'kernel'),
             ('src/core/memory', 'memory'), ('src/core/hle/service/', 'services'),
             ('src/core/', 'cpu'), ('src/shader_recompiler/', 'shader'),
             ('src/video_core/', 'gpu'), ('src/audio_core/', 'audio'),
             ('src/input_common/', 'input'), ('src/hid_core/', 'input')]
    for prefix, sub in rules:
        if path.startswith(prefix):
            return sub
    return 'frontend'


def env_type(row, name):
    t = row['type']
    values = row.get('values', '') or ''
    if t == 'presence' or values.strip() in ('set = on', 'set', 'flag') or values.startswith('set ('):
        return 'presence'
    if t in ('bool', '0|1', 'marker'):
        return 'bool'
    if t in ('int', 'integer', 'u32', 'u8'):
        return 'int'
    if t.startswith('float'):
        return 'float'
    if t == 'enum':
        return 'enum'
    if t == 'path':
        return 'path'
    if t == 'flags':
        return 'flags'
    if t == 'flag':
        return 'presence'
    return 'string'


def enum_choices(values):
    out = []
    for part in re.split(r'\|', values or ''):
        token = part.strip().split(' ')[0].strip('()\'"`,;')
        if not token or token.lower() == 'unset' or '=' in token:
            continue
        if token not in out:
            out.append(token)
    return out


def bool_default(text):
    t = (text or '').strip().lower()
    if t.startswith(('on', '1', 'true', 'yes')):
        return '1'
    if t.startswith(('off', '0', 'unset', 'false', 'no')) or t == '':
        return '0'
    return ''


def plain_default(text):
    t = (text or '').strip()
    m = re.fullmatch(r'(-?[0-9][0-9A-Za-z_.,x]*)(\s*\(.*\))?', t)
    if m:
        return m.group(1)
    return ''


def apply_of_setting(read, live):
    if live == 'yes':
        return 'immediately'
    if read in ('process-start', 'first-use-static', 'static-init'):
        return 'after_relaunch'
    return 'next_game_start'


def read_shipped(path):
    out = {}
    if not path:
        return out
    for line in Path(path).read_text().splitlines():
        line = line.strip(' \t\r"')
        if not line or line.startswith('#') or '=' not in line:
            continue
        name, value = line.split('=', 1)
        out[name.rstrip(' \t')] = value.lstrip(' \t"')
    return out


def expand_env_rows(rows):
    """Splits 'A / B' rows and merges MESA_KK_DEBUG=x rows into one flags row."""
    out = []
    flags = {}
    for r in rows:
        name = r['name']
        m = re.fullmatch(r'(MESA_KK_DEBUG|MESA_KK_EXPERIMENTAL)=(\w+)', name)
        if m:
            flags.setdefault(m.group(1), []).append((m.group(2), r))
            continue
        if ' / ' in name:
            parts = [p.strip() for p in name.split(' / ')]
            names = []
            for p in parts:
                if p.endswith('/HI') and p.startswith('NIR_SHADER_BISECT_LO'):
                    names += ['NIR_SHADER_BISECT_LO', 'NIR_SHADER_BISECT_HI']
                else:
                    names.append(p)
            for n in names:
                out.append(dict(r, name=n))
            continue
        out.append(r)
    for var, items in flags.items():
        first = items[0][1]
        best = min((i[1] for i in items), key=lambda x: ['user', 'advanced', 'dev-diagnostic',
                                                          'test-only'].index(x['audience']))
        desc = ('Comma-separated driver flags: ' +
                '; '.join(f"{flag}: {one_line(r['what'])}" for flag, r in items
                          if (var, flag) not in DEAD_FLAGS))
        merged = dict(first, name=var, type='flags', what=desc, audience=best['audience'],
                      values='|'.join(f for f, _ in items if (var, f) not in DEAD_FLAGS),
                      default='unset', risk=first.get('risk') or 'none')
        merged['_dead_flags'] = [f for f, _ in items if (var, f) in DEAD_FLAGS]
        out.append(merged)
    return out


def base_row(**kw):
    row = {f: '' for f in FIELDS}
    row.update(choices=[], order=0, per_game=False, quick=False, system_apply=False,
               status='active')
    row.update(kw)
    return row


def import_catalogue(args):
    if JSONL.exists() and not args.force:
        sys.exit(f'{JSONL} exists; the jsonl is hand-maintained after the import (use --force)')
    catalogue = [json.loads(l) for l in open(args.catalogue) if l.strip()]
    shipped = read_shipped(args.bundle_switches)
    src = src_index()
    mesa = mesa_index(Path(args.mesa) if args.mesa else DEFAULT_MESA)
    if mesa is None:
        sys.exit('import needs the KosmicKrisp tree (--mesa) to verify MESA_* readers')
    registry = []
    excluded = []  # (name, kind, reason) for the report, including names not kept in the jsonl

    # ---- environment switches
    env_rows = expand_env_rows([r for r in catalogue if r['kind'] == 'env'])
    seen = set()
    for r in env_rows:
        name = r['name']
        if not re.fullmatch(r'[A-Z][A-Z0-9_]+', name):
            excluded.append((name, 'env', 'not a variable (documentation row)'))
            continue
        if name in seen:
            continue
        seen.add(name)
        src_readers = [site(p) for p in src.get(name, [])]
        gui_readers = [p for p in src_readers
                       if not p.startswith(('src/yuzu_cmd/', 'src/shader_corpus/'))]
        mesa_readers = [f'mesa:{site(p)}' for p in mesa.get(name, [])]
        readers = gui_readers or mesa_readers
        reason = None
        keep = True  # keep excluded rows whose name is in src so the check knows them
        if name in INTERNAL:
            reason = INTERNAL[name]
            keep = bool(src_readers)
        elif name in MAC_IRRELEVANT_ENV:
            reason = 'mac-irrelevant: ' + MAC_IRRELEVANT_ENV[name]
            keep = bool(src_readers)
        elif name in COMPILED_OUT:
            reason = 'dead: ' + COMPILED_OUT[name]
            keep = False
        elif not src_readers and not mesa_readers:
            reason = 'dead: no reader in this tree or in the shipped KosmicKrisp'
            keep = False
        elif not gui_readers and not mesa_readers:
            only = src_readers[0].split('/')[1]
            reason = ('glantine-cli only (src/yuzu_cmd): the GUI binary has no reader'
                      if only == 'yuzu_cmd' else 'offline tool only (src/shader_corpus)')
        if reason:
            excluded.append((name, 'env', reason))
            if keep:
                registry.append(base_row(id=name, kind='env', name=name, label=humanize(name),
                                         description=one_line(r['what']), status='excluded',
                                         reason=reason, reader=(src_readers or [''])[0],
                                         tier=AUDIENCE_TIER[r['audience']], pane='developer',
                                         subsystem=subsystem_of((src_readers or [''])[0]),
                                         type=env_type(r, name), apply='after_relaunch',
                                         risk=(r.get('risk') or 'none').lower()))
            continue
        for flag in r.get('_dead_flags', []):
            excluded.append((f'{name}={flag}', 'env flag', 'dead: ' + DEAD_FLAGS[(name, flag)]))
        t = env_type(r, name)
        tier = AUDIENCE_TIER[r['audience']]
        sub = subsystem_of(readers[0])
        if name.startswith('MESA_') or readers[0].startswith('mesa:'):
            sub = 'driver'
        if tier in ('user', 'advanced'):
            pane = 'graphics' if name in DISPLAY_ENV else ('audio' if sub == 'audio' else 'system')
        else:
            pane = 'developer'
        row = base_row(id=name, kind='env', name=name, label=ENV_LABELS.get(name, humanize(name)),
                       description=one_line(r['what']), type=t, tier=tier, pane=pane,
                       subsystem=sub, apply='after_relaunch', read=r['read'],
                       risk=(r.get('risk') or 'none').lower(), reader=readers[0],
                       default_text=one_line(r['default']), shipped=shipped.get(name, ''))
        if t in ('enum', 'flags'):
            row['choices'] = (r['values'].split('|') if t == 'flags' else enum_choices(r['values']))
        if t == 'bool':
            row['on'], row['off'] = '1', '0'
            row['default'] = bool_default(r['default'])
        elif t == 'presence':
            row['on'] = '1'
            row['default'] = ''
        elif t == 'enum':
            text = (r['default'] or '').strip().lower()
            word = re.split(r'[ (;,]', text)[0] if text else ''
            if word in row['choices']:
                row['default'] = word
            elif word == 'on' and '1' in row['choices']:
                row['default'] = '1'
            elif word in ('off', 'unset') and '0' in row['choices']:
                row['default'] = '0'
        else:
            row['default'] = plain_default(r['default'])
        row.update(ROW_FIX.get(name, {}))
        m = re.search(r'(-?\d+)\s*\.\.\s*(-?\d+)', r.get('values', '') or '')
        if m and t in ('int', 'float'):
            row['min'], row['max'] = m.group(1), m.group(2)
        registry.append(row)

    # names in the code the catalogue missed: add as developer rows so nothing is lost
    for name, places in sorted(src.items()):
        places = [site(p) for p in places]
        if not SWITCH_RE.match(name) or name in seen or name.endswith('_'):
            continue
        gui = [p for p in places if not p.startswith(('src/yuzu_cmd/', 'src/shader_corpus/'))]
        if name in INTERNAL or name in MAC_IRRELEVANT_ENV:
            continue
        seen.add(name)
        registry.append(base_row(id=name, kind='env', name=name, label=humanize(name),
                                 description='Not catalogued yet.', type='string',
                                 tier='developer', pane='developer', subsystem=subsystem_of(places[0]),
                                 apply='after_relaunch', read='unknown', risk='none',
                                 reader=(gui or places)[0],
                                 status='active' if gui else 'excluded',
                                 reason='' if gui else 'glantine-cli only (src/yuzu_cmd)'))
    for name in sorted(set(INTERNAL) | set(MAC_IRRELEVANT_ENV)):
        if name in seen or not src.get(name):
            continue
        seen.add(name)
        reason = INTERNAL.get(name) or 'mac-irrelevant: ' + MAC_IRRELEVANT_ENV[name]
        excluded.append((name, 'env', reason))
        first = site(src[name][0])
        registry.append(base_row(id=name, kind='env', name=name, label=humanize(name),
                                 description='', type='string', tier='developer', pane='developer',
                                 subsystem=subsystem_of(first), apply='after_relaunch',
                                 risk='none', reader=first, status='excluded', reason=reason))

    # ---- settings
    labels = parse_translations()
    by_key = {}
    for r in catalogue:
        if r['kind'] == 'setting':
            by_key[r['name']] = r
            if r.get('ini_key'):
                by_key.setdefault(('ini', r['ini_key']), r)
    reads = [r for r in catalogue if r['kind'] == 'setting-read']
    consumers = setting_consumers()
    strings = string_settings()
    for member, key, category, switchable, struct in parse_settings():
        sid = member if struct == 'setting' else f'ui.{member}'
        r = by_key.get(sid) or by_key.get(('ini', key))
        if r is None:
            r = next((x for x in reads if re.search(r'\b' + re.escape(member) + r'\b', x['name'])),
                     None)
        if r is None:
            excluded.append((sid, struct, 'not catalogued'))
            continue
        reason = SETTING_EXCLUDE.get(sid) or SETTING_EXCLUDE_CATEGORY.get(category)
        if not reason and not consumers.get(member):
            reason = 'dead: no reader (only its declaration and the config dialog)'
        if reason:
            excluded.append((sid, struct, reason))
            continue
        tier = AUDIENCE_TIER[r['audience']]
        pane = SETTING_PANE.get(sid) or CATEGORY_PANE.get(category, 'general')
        if tier in ('developer', 'test'):
            pane = 'developer'
        apply = SETTING_APPLY.get(sid) or apply_of_setting(r['read'], r['live'])
        # Strings are never written while a game runs (a reader may hold the old buffer):
        # ChangeSetting queues them, so they apply at the next game start.
        if struct == 'setting' and member in strings and apply == 'immediately':
            apply = 'next_game_start'
        sites = consumers[member]
        row = base_row(id=sid, kind=struct, name=key,
                       label=labels.get((struct, member)) or humanize(member.upper()),
                       description=one_line(r['what']), type='', tier=tier, pane=pane,
                       subsystem=('frontend' if struct == 'ui_setting'
                                  else CATEGORY_SUBSYSTEM.get(category, 'frontend')),
                       apply=apply, read=r['read'], risk=(r.get('risk') or 'none').lower(),
                       per_game=switchable, quick=(sid in QUICK and apply == 'immediately'),
                       reader=sites[0], default_text=one_line(r['default']))
        registry.append(row)

    # hand-written config fields without Setting<> metadata
    for r in catalogue:
        if r['kind'] == 'setting' and 'Not a Setting<> object' in (r.get('notes') or ''):
            excluded.append((r['name'], 'setting', 'no Setting<> metadata (hand-written config '
                             'code; needs its own UI)'))
    for r in catalogue:
        if r['kind'] in ('const', 'cmake', 'bundle-file'):
            excluded.append((r['name'], r['kind'], 'not a runtime switch (build constant or file)'))

    registry.sort(key=lambda x: (KINDS.index(x['kind']), x['id']))
    write_jsonl(registry)
    if args.excluded_out:
        with open(args.excluded_out, 'w') as f:
            for name, kind, reason in excluded:
                f.write(json.dumps({'name': name, 'kind': kind, 'reason': reason}) + '\n')
    active = sum(1 for x in registry if x['status'] == 'active')
    print(f'{len(registry)} rows ({active} active), {len(excluded)} excluded names')


def write_jsonl(rows):
    with open(JSONL, 'w') as f:
        for row in rows:
            f.write(json.dumps({k: row[k] for k in FIELDS}, ensure_ascii=False) + '\n')


def load_jsonl():
    rows = []
    for number, line in enumerate(JSONL.read_text().splitlines(), 1):
        if line.strip():
            row = json.loads(line)
            row['_line'] = number
            rows.append(row)
    return rows


# --------------------------------------------------------------------------------------------
# Generate
# --------------------------------------------------------------------------------------------

def cxx(text):
    return '"' + str(text).replace('\\', '\\\\').replace('"', '\\"') + '"'


def camel(text):
    return ''.join(p.capitalize() for p in text.split('_'))


def validate(rows):
    errors = []
    ids = set()
    for r in rows:
        where = f"{JSONL.name}:{r['_line']} {r['id']}"
        if r['id'] in ids:
            errors.append(f'{where}: duplicate id')
        ids.add(r['id'])
        if r['kind'] not in KINDS:
            errors.append(f'{where}: kind {r["kind"]}')
        if r['status'] not in ('active', 'excluded'):
            errors.append(f'{where}: status {r["status"]}')
        if r['status'] != 'active':
            continue
        checks = [('tier', TIERS), ('pane', PANES), ('apply', APPLY), ('risk', RISKS)]
        if r['kind'] == 'env':
            checks.append(('type', TYPES))
            if r['apply'] != 'after_relaunch':
                errors.append(f'{where}: env rows apply after_relaunch until the reader is live')
        for field, allowed in checks:
            if r[field] not in allowed:
                errors.append(f'{where}: {field} {r[field]!r}')
        if r['kind'] == 'env' and r['type'] == 'bool' and not (r['on'] and r['off']):
            errors.append(f'{where}: bool rows need on and off values')
        if r['kind'] == 'env' and r['type'] == 'presence' and not r['on']:
            errors.append(f'{where}: presence rows need an on value')
        if r['type'] == 'enum' and r['default'] and r['default'] not in r['choices']:
            errors.append(f'{where}: default {r["default"]!r} is not a choice')
        if r['quick'] and r['apply'] != 'immediately':
            errors.append(f'{where}: quick rows must apply immediately')
        if r['system_apply'] and r['kind'] != 'setting':
            errors.append(f'{where}: system_apply is for Settings::values rows')
        if not isinstance(r['order'], int) or r['order'] < 0:
            errors.append(f'{where}: order must be a non-negative integer')
        if (r['tier'] in ('developer', 'test')) != (r['pane'] == 'developer'):
            errors.append(f'{where}: developer/test rows (and only they) go to the developer pane')
        for field in ('label', 'description'):
            if '\n' in r[field]:
                errors.append(f'{where}: {field} has a newline')
        if not r['label']:
            errors.append(f'{where}: empty label')
    return errors


def generate(rows):
    lines = ['// Generated by tools/nx2/switch_registry.py gen from nx2_switch_registry.jsonl.',
             '// Do not edit: edit the jsonl and regenerate.',
             '// clang-format off']
    for r in rows:
        if r['status'] != 'active':
            continue
        kind = camel(r['kind'])
        type_ = camel(r['type']) if r['kind'] == 'env' else 'Setting'
        lines.append('{' + ', '.join([
            cxx(r['id']), f'SwitchKind::{kind}', cxx(r['name']), cxx(r['label']),
            cxx(r['description']), f'SwitchType::{type_}', cxx('|'.join(r['choices'])),
            cxx(r['min']), cxx(r['max']), cxx(r['on']), cxx(r['off']), cxx(r['default']),
            cxx(r['default_text']), cxx(r['shipped']), f'SwitchTier::{camel(r["tier"])}',
            f'SwitchPane::{camel(r["pane"])}', cxx(r['section']), str(r['order']),
            cxx(r['subsystem']),
            f'ApplyClass::{camel(r["apply"])}', cxx(r['read']), f'SwitchRisk::{camel(r["risk"])}',
            'true' if r['per_game'] else 'false', 'true' if r['quick'] else 'false',
            'true' if r['system_apply'] else 'false']) + '},')
    lines.append('// clang-format on')
    return '\n'.join(lines) + '\n'


def cmd_gen(args):
    rows = load_jsonl()
    errors = validate(rows)
    if errors:
        print('\n'.join(errors))
        sys.exit(1)
    INC.write_text(generate(rows))
    print(f'wrote {INC.relative_to(ROOT)} ({sum(r["status"] == "active" for r in rows)} rows)')


# --------------------------------------------------------------------------------------------
# Check
# --------------------------------------------------------------------------------------------

def cmd_check(args):
    rows = load_jsonl()
    errors = validate(rows)
    src = src_index()
    mesa_dir = Path(args.mesa) if args.mesa else DEFAULT_MESA
    mesa = mesa_index(mesa_dir)
    names = {r['name'] for r in rows if r['kind'] == 'env'}
    # 1. every switch name the code uses is in the registry (driver/loader prefixes: on lines
    #    that touch the environment)
    for name, places in sorted(src.items()):
        if name.endswith('_') or name in names:
            continue
        env_places = [p for p in places if p.endswith('*')]
        if SWITCH_RE.match(name) or (DRIVER_RE.match(name) and env_places):
            errors.append(f'{site((env_places or places)[0])}: {name} is read but not in the '
                          'registry')
    # 1b. every KK switch name the driver reads (getenv, debug_get_*_option) is in the registry
    for name, places in sorted((mesa or {}).items()):
        env_places = [p for p in places if p.endswith('*')]
        if name.startswith('MESA_KK_') and env_places and name not in names:
            errors.append(f'mesa:{site(env_places[0])}: {name} is read but not in the registry')
    # 2. every active row has a reader
    settings = {(struct, key): member for member, key, _, _, struct in parse_settings()}
    consumers = setting_consumers()
    strings = string_settings()
    skipped = 0
    pending = []
    for r in rows:
        if r['status'] != 'active':
            continue
        if r['kind'] == 'env':
            gui = [p for p in src.get(r['name'], [])
                   if not p.startswith(('src/yuzu_cmd/', 'src/shader_corpus/'))]
            if gui:
                if r['id'] in PENDING_READERS:
                    print(f'note: {r["id"]} has its reader now: remove it from PENDING_READERS')
                continue
            if mesa is None and r['reader'].startswith('mesa:'):
                skipped += 1
                continue
            if r['id'] in PENDING_READERS:
                pending.append(r['id'])
            elif mesa is None or not mesa.get(r['name']):
                errors.append(f'{JSONL.name}:{r["_line"]}: {r["name"]} has no reader')
        elif (r['kind'], r['name']) not in settings:
            errors.append(f'{JSONL.name}:{r["_line"]}: {r["id"]}: no Setting<> with ini key '
                          f'{r["name"]}')
        elif not consumers.get(settings[(r['kind'], r['name'])]):
            if r['id'] in PENDING_READERS:
                pending.append(r['id'])
            else:
                errors.append(f'{JSONL.name}:{r["_line"]}: {r["id"]}: nothing reads the setting')
        elif r['id'] in PENDING_READERS:
            print(f'note: {r["id"]} has its reader now: remove it from PENDING_READERS')
        elif (r['kind'] == 'setting' and settings[(r['kind'], r['name'])] in strings
              and r['apply'] == 'immediately'):
            errors.append(f'{JSONL.name}:{r["_line"]}: {r["id"]}: string settings apply at the '
                          'next game start (ChangeSetting queues them while a game runs)')
    # 3. the compiled table matches the jsonl
    if not INC.exists() or INC.read_text() != generate(rows):
        errors.append(f'{INC.relative_to(ROOT)} is stale: run tools/nx2/switch_registry.py gen')
    if pending:
        print(f'note: {len(pending)} rows wait for their reader: ' +
              ', '.join(f'{id_} ({PENDING_READERS[id_]})' for id_ in pending))
    if skipped:
        print(f'note: {skipped} driver rows not checked ' +
              (f'({mesa_dir} not found)' if mesa_dir else '(no KosmicKrisp tree: --mesa or KK_MESA_DIR)'))
    if errors:
        print('\n'.join(errors))
        print(f'switch registry check: {len(errors)} problem(s)')
        sys.exit(1)
    print(f'switch registry check: ok ({sum(r["status"] == "active" for r in rows)} active rows)')


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('import')
    p.add_argument('--catalogue', required=True)
    p.add_argument('--bundle-switches', help='Contents/MacOS/nx2_switches.txt of the dist app')
    p.add_argument('--mesa', help='KosmicKrisp mesa tree (default $KK_MESA_DIR)')
    p.add_argument('--excluded-out')
    p.add_argument('--force', action='store_true')
    p.set_defaults(func=import_catalogue)
    p = sub.add_parser('gen')
    p.set_defaults(func=cmd_gen)
    p = sub.add_parser('check')
    p.add_argument('--mesa', help='KosmicKrisp mesa tree (default $KK_MESA_DIR)')
    p.set_defaults(func=cmd_check)
    args = ap.parse_args()
    args.func(args)


if __name__ == '__main__':
    main()
