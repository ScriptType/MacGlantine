#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 MacGlantine contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""table.py RESULTS.jsonl [--since STAMP] [--chart OUT.svg]: the Markdown results table (and a small SVG chart).

Run tags: <scene>-<m|l>-<o|u>-<round>-<stamp>-<c|w> (pair.zsh). A cell with two runs shows their mean and, in brackets,
the range; a run that failed, or whose window was not on screen (display_stall), is left out.
Original fps columns: frames later than their 60 Hz slot per 1,000 (> 20.8 ms), p99 and max interval (ms).
Uncapped: fps. Memory: peak physical footprint (kernel peak at the window end) and peak Metal allocation (part of the
footprint on Apple silicon).
"""
import argparse, json, re
from collections import defaultdict
from pathlib import Path

p = argparse.ArgumentParser(); p.add_argument('results'); p.add_argument('--since'); p.add_argument('--chart')
a = p.parse_args()
cells = defaultdict(list)
for line in Path(a.results).read_text().splitlines():
    try: r = json.loads(line)
    except ValueError: continue
    m = re.match(r'(mkw|oot)-(m|l)-(o|u)-(\d)-(\d+)-(c|w)$', r.get('tag', ''))
    if not m or (a.since and m.group(5) != a.since): continue
    cells[(m.group(1), m.group(2), m.group(6), m.group(3))].append(r)

def valid(x):   # scored runs only: scene reached, window marks present, frames, no display stall, not disturbed
    r = x.get('r', {})
    return bool(x.get('ok') and r.get('frames') and not r.get('no_window') and not r.get('display_stall')
                and not str(r.get('env', '')).startswith('DISTURBED'))

def agg(runs, key, fmt='{:.1f}'):
    vals = [x['r'][key] for x in runs if valid(x) and key in x['r']]
    if not vals: return 'did not run' if runs else '–'
    mean = sum(vals) / len(vals); s = fmt.format(mean)
    return s if len(vals) == 1 else f'{s} ({fmt.format(min(vals))}–{fmt.format(max(vals))})'

ARM = {'m': 'MacGlantine', 'l': 'Lichii'}
SCENE = {'mkw': 'Mario Kart World, title flyover', 'oot': 'Ocarina of Time, camera turn'}
out = ['| Scene | Cache | Emulator | 60 fps: late /1k ↓ | p99 ms ↓ | max ms ↓ | Uncapped fps ↑ | Peak memory MB ↓ | GPU MB ↓ | runs (orig/uncapped) |',
       '|---|---|---|---|---|---|---|---|---|---|']
for sc in ('mkw', 'oot'):
    for cw, cname in (('c', 'cold'), ('w', 'warm')):
        for arm in ('m', 'l'):
            o, u = cells.get((sc, arm, cw, 'o'), []), cells.get((sc, arm, cw, 'u'), [])
            if not o and not u: continue
            mem = o + u
            no, nu = sum(map(valid, o)), sum(map(valid, u))   # counts of scored runs only
            n = f'{no}' if no == nu else f'{no}/{nu}'
            out.append(f'| {SCENE[sc]} | {cname} | {ARM[arm]} | {agg(o, "late_per_k")} | {agg(o, "p99_ms")} | '
                       f'{agg(o, "max_ms", "{:.0f}")} | {agg(u, "fps")} | {agg(mem, "footprint_peak_mb", "{:.0f}")} | '
                       f'{agg(mem, "gpu_peak_mb", "{:.0f}")} | {n} |')
print('\n'.join(out))

if a.chart:   # paired bars: MKW warm uncapped fps and MKW warm original-fps late/1k, per emulator (plain SVG, no deps)
    def val(arm, mode, key):
        rs = [x['r'][key] for x in cells.get(('mkw', arm, 'w', mode), []) if valid(x) and key in x['r']]
        return sum(rs) / len(rs) if rs else None
    arms = [x for x in ('m', 'l') if val(x, 'u', 'fps') is not None or val(x, 'o', 'late_per_k') is not None]
    colors = {'m': '#2a6fdb', 'l': '#9aa3ad'}
    panels = (('Uncapped fps (higher is better)', 'u', 'fps'), ('Late frames per 1,000 at 60 fps (lower is better)', 'o', 'late_per_k'))
    W, H, svg = 640, 120 + 34 * len(arms) * 2, []
    y = 30
    for title, mode, key in panels:
        vals = {x: val(x, mode, key) or 0.0 for x in arms}; top = max(vals.values()) or 1.0
        svg.append(f'<text x="10" y="{y}" font-size="14" font-weight="600">{title}</text>'); y += 12
        for x in arms:
            w = 420 * vals[x] / top
            svg.append(f'<text x="10" y="{y + 17}" font-size="13">{ARM[x]}</text>'
                       f'<rect x="130" y="{y + 4}" width="{w:.0f}" height="18" rx="3" fill="{colors[x]}"/>'
                       f'<text x="{136 + w:.0f}" y="{y + 18}" font-size="13">{vals[x]:.1f}</text>'); y += 26
        y += 22
    Path(a.chart).write_text(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{y}" font-family="-apple-system,Helvetica,sans-serif">'
                             f'<rect width="100%" height="100%" fill="white"/>{"".join(svg)}</svg>\n')
