#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 MacGlantine contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""mkini.py KIND MODE OUT [--seed N]: writes a minimal command-line frontend config (ini) for one benchmark run.

KIND m = MacGlantine, l = Lichii. MODE o = original fps (speed limit 100 %, vsync FIFO), u = uncapped (speed limit
off, vsync Immediate). Only the keys below are written; every other setting stays at the app's own default (the CLI
fills in missing keys and rewrites the full file at exit, so OUT ends up holding the effective configuration).

Rule: one arm, each app at its best-performing settings.
  BASE (both apps, identical): mode keys, resolution 1x, Docked, null audio, fixed RNG seed; frame generation off
    (generated frames would be counted as frames), and no option that changes what the game renders.
  Lichii: BASE + LICHII_PERF (its fastest options).
  MacGlantine: BASE + its release defaults (already its fastest); run.zsh can pass extra environment (APP_ENV).
Values are the settings' enum indices, which are the same in both apps (both descend from yuzu/Eden).
"""
import argparse
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument('kind', choices='ml'); p.add_argument('mode', choices='ou'); p.add_argument('out')
p.add_argument('--seed', type=int, default=0x1234)
a = p.parse_args()
orig = a.mode == 'o'

BASE = {'Core': {'use_speed_limit': 'true' if orig else 'false', 'speed_limit': '100'},
        'Renderer': {'use_vsync': '2' if orig else '0',               # 2 = FIFO, 0 = Immediate
                     'resolution_setup': '3', 'frame_gen': 'false'},  # 3 = 1x
        'Audio': {'output_engine': '3'},                              # 3 = Null
        'System': {'use_docked_mode': '1', 'rng_seed_enabled': 'true', 'rng_seed': str(a.seed)},
        'Miscellaneous': {'log_filter': '"*:Info"'}}
LICHII_PERF = {'Renderer': {
    'gpu_accuracy': '0',                 # Low (default High)
    'use_asynchronous_shaders': 'true',  # skip work whose shader is still compiling (default on)
    'async_presentation': 'true',        # (default off)
    'anti_aliasing': '0',                # None (default FXAA)
    'scaling_filter': '0',               # NearestNeighbor (default ScaleForce)
    'precache_shaders': '2',             # Always: build the game's shaders on the loading screen
    'build_all_cached_shaders': 'true',
    'render_thread': 'true',             # experimental option
    'native_async_draws': '2',           # Skip: never wait for unbuilt redraw work (default Bounded)
    'skip_unbuilt_mesh_draws': 'true',
    'pin_gpu_threads': 'true',           # default on, written explicitly
    'fps_limit': '0', 'nx2_frame_rate_limit': '60',   # its frame caps at their defaults, written explicitly
    'mkw_60fps': 'false', 'mkw_30fps': 'false', 'mkw_dynamic_fps': 'false',      # game frame-rate patches off
    'hyrule_30fps': 'false', 'hyrule_dynamic_fps': 'false', 'ocarina_fsr': 'false',  # (all defaults)
}}
# Player 1 on the keyboard (SDL scancodes), the same in both apps: A=4 (A key), B=22 (S), X=29 (Z), Y=27 (X),
# L=9 (F), R=11 (H), ZL=20 (Q), ZR=26 (W), +=16 (M), -=17 (N); left stick = arrows (82 up, 81 down, 80 left,
# 79 right), right stick = I/K/J/L (12 up, 14 down, 13 left, 15 right); d-pad 1/2/3/B (30/31/0/5), stick clicks T/G.
def key(c): return f'"engine:keyboard,toggle:0,code:{c}"'
def stick(u, d, l, r, mod):
    k = lambda c: f'engine$0keyboard$1toggle$00$1code$0{c}'
    return (f'"engine:analog_from_button,modifier:{k(mod)},up:{k(u)},down:{k(d)},left:{k(l)},right:{k(r)},'
            f'modifier_scale:0.500000"')
CONTROLS = {'player_0_type': '0', 'player_0_connected': 'true',
            'player_0_button_a': key(4), 'player_0_button_b': key(22), 'player_0_button_x': key(29),
            'player_0_button_y': key(27), 'player_0_button_l': key(9), 'player_0_button_r': key(11),
            'player_0_button_zl': key(20), 'player_0_button_zr': key(26), 'player_0_button_plus': key(16),
            'player_0_button_minus': key(17), 'player_0_lstick': stick(82, 81, 80, 79, 7),
            'player_0_rstick': stick(12, 14, 13, 15, 0),
            'player_0_button_dup': key(31), 'player_0_button_ddown': key(0), 'player_0_button_dleft': key(30),
            'player_0_button_dright': key(5), 'player_0_button_lstick': key(23), 'player_0_button_rstick': key(10),
            'player_0_button_home': key(0), 'player_0_button_screenshot': key(0), 'player_0_button_slleft': key(0),
            'player_0_button_slright': key(0), 'player_0_button_srleft': key(0), 'player_0_button_srright': key(0),
            'player_0_button_color_left': '7710', 'player_0_button_color_right': '1968650'}

sections = {}
for part in [BASE] + ([LICHII_PERF] if a.kind == 'l' else []):
    for sec, kv in part.items(): sections.setdefault(sec, {}).update(kv)
sections['Controls'] = CONTROLS
out = []
for sec, kv in sections.items():
    out.append(f'[{sec}]')
    for k, v in kv.items(): out += [f'{k}\\default=false', f'{k}={v}']
    out.append('')
Path(a.out).write_text('\n'.join(out))
