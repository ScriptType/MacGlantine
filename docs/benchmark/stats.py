#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 MacGlantine contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""stats.py OUT [--source probe|hud|auto]: one compact JSON line for a run directory written by run.zsh.

Frames (the same instrument for both apps, never an emulator's own counters):
  probe  OUT/present.jsonl from presentprobe.dylib: the time each frame reached the screen (presentedTime), so the
         intervals are on-screen frame intervals.
  hud    OUT/hud.ndjson, the Metal Performance HUD log. On macOS 27 its per-frame list is redacted (<private>); its
         frame counter is not, so it serves as an independent cross-check: hud_counter_fps vs probe_span_fps over the
         same seconds should agree within about 1 %.
Window: OUT/window.txt ("start <epoch>", "end <epoch>"); boot: OUT/launch.txt.
Metrics: late_per_k = intervals > 20.8 ms per 1,000 (a frame later than its 60 Hz slot; on a 120 Hz display that is a
  25 ms interval), p99_ms, max_ms, over100 (intervals > 100 ms), stall_s (sum of intervals > 50 ms), fps (frames per
  window second), boot_s (launch to first shown frame).
Memory: footprint_mb / footprint_peak_mb (footprint --noCategories at the window end: phys_footprint and the
  kernel-kept peak, the figure Activity Monitor shows), rss_peak_mb (ps samples), gpu_peak_mb (the probe's
  MTLDevice.currentAllocatedSize maximum; part of the footprint on Apple silicon, not in addition to it).
Validity: unshown = frames presented but never shown by the system inside the window; a streak over 30 (display_stall)
  means the window was not on screen (covered, Space switched): rerun such a run.
"""
import argparse, json, re, sys
from datetime import datetime
from pathlib import Path

p = argparse.ArgumentParser(); p.add_argument('dir'); p.add_argument('--source', default='auto', choices=['auto', 'hud', 'probe'])
a = p.parse_args(); D = Path(a.dir)

def read_kv(path):
    out = {}
    if path.exists():
        for line in path.read_text().split('\n'):
            k, _, v = line.strip().partition(' ')
            if k and v:
                try: out[k] = float(v)
                except ValueError: pass
    return out

win = read_kv(D / 'window.txt'); launch = read_kv(D / 'launch.txt').get('epoch')
pid = None
if (D / 'pid').exists():
    try: pid = int((D / 'pid').read_text().split()[0])
    except (ValueError, IndexError): pass

def ts_epoch(s):   # "2026-12-05 15:24:00.123456+0100"
    return datetime.strptime(s, '%Y-%m-%d %H:%M:%S.%f%z').timestamp()

counters = []   # (line epoch, first frame number): HUD frame counter, public on macOS 27
def hud_frames():
    """[(end_epoch, interval_ms)], max gfx mem MB, redacted?, compile events."""
    f = D / 'hud.ndjson'
    frames, gfx, redacted, compiles = [], 0.0, False, 0
    counters.clear()
    if not f.exists(): return frames, gfx, redacted, compiles
    for line in f.open(errors='replace'):
        try: r = json.loads(line)
        except ValueError: continue
        if pid is not None and r.get('processID') not in (pid, None): continue
        msg = r.get('eventMessage') or ''
        if r.get('eventType') == 'signpostEvent' or 'compil' in msg.lower():
            if r.get('signpostType') in (None, 'begin', 'event'): compiles += 1
            continue
        m = re.search(r'metal-HUD:\s*(.*)', msg)
        if not m: continue
        if mc := re.match(r'(\d+),', m.group(1)):   # the frame counter stays public even when the list is redacted
            counters.append((ts_epoch(r['timestamp']), int(mc.group(1))))
        if '<private>' in m.group(1): redacted = True; continue
        vals = [v for v in m.group(1).split(',') if v.strip()]
        try: nums = [float(v) for v in vals]
        except ValueError: redacted = True; continue
        if len(nums) < 5: continue
        gfx = max(gfx, nums[1])
        ivs = nums[3::2]
        t = ts_epoch(r['timestamp'])
        for iv in reversed(ivs):
            frames.append((t, iv)); t -= iv / 1000.0
    frames.sort()
    return frames, gfx, redacted, compiles

def probe_frames():
    f = D / 'present.jsonl'
    frames, gpu, shown = [], 0, []
    if not f.exists(): return frames, 0.0
    for line in f.open():
        try: r = json.loads(line)
        except ValueError: continue
        if r.get('k') == 'p' and r.get('t', 0) > 0: shown.append((r['t'], r['w'] - (r['cb'] - r['t'])))
        elif r.get('k') == 'm': gpu = max(gpu, r.get('gpu', 0))
    shown.sort()
    for (t0, _), (t1, w1) in zip(shown, shown[1:]):
        frames.append((w1, (t1 - t0) * 1000.0))
    return frames, gpu / 2**20

hud, gfx_mb, redacted, compiles = hud_frames()
probe, probe_gpu_mb = probe_frames()
src = a.source if a.source != 'auto' else ('hud' if hud else 'probe')
frames = hud if src == 'hud' else probe
res = dict(run=D.name, source=src, hud_redacted=redacted or None)
if launch and frames: res['boot_s'] = round(frames[0][0] - frames[0][1] / 1000.0 - launch, 1)
s, e = win.get('start'), win.get('end')
if s is None or e is None: res['no_window'] = 1   # no measuring window marks: the run is not scored (table.py)
w = [iv for t, iv in frames if (s is None or t >= s) and (e is None or t <= e)]
if w:
    ws = sorted(w); n = len(w)
    secs = (e - s) if (s and e) else sum(w) / 1000.0
    res.update(frames=n, fps=round(n / secs, 1), mean_ms=round(sum(w) / n, 2),
               late_per_k=round(1000.0 * sum(iv > 20.8 for iv in w) / n, 1),
               p99_ms=round(ws[min(n - 1, int(0.99 * n))], 1), max_ms=round(ws[-1], 1),
               over100=sum(iv > 100 for iv in w), stall_s=round(sum(iv for iv in w if iv > 50) / 1000.0, 2))
else:
    res['frames'] = 0
if compiles: res['compiles'] = compiles
fp = D / 'footprint-end.txt'
if fp.exists():
    t = fp.read_text()
    unit = {'B': 1 / 2**20, 'KB': 1 / 1024, 'MB': 1, 'GB': 1024}
    for key, name in (('phys_footprint', 'footprint_mb'), ('phys_footprint_peak', 'footprint_peak_mb')):
        m = re.search(rf'{key}:\s*([\d.]+)\s*([KMG]?B)', t)
        if m: res[name] = round(float(m.group(1)) * unit[m.group(2)])
rss = D / 'rss.csv'
if rss.exists():
    vals = [int(l.split(',')[1]) for l in rss.read_text().split('\n')[1:] if l.count(',') == 1 and l.split(',')[1].isdigit()]
    if vals: res['rss_peak_mb'] = round(max(vals) / 1024)
# Cross-check: frames counted by the HUD frame counter vs the probe's shown frames over the same span.
inw = [c for c in counters if (s is None or c[0] >= s) and (e is None or c[0] <= e)]
if len(inw) >= 2 and probe:
    a0, a1 = inw[0][0], inw[-1][0]
    res['hud_counter_fps'] = round((inw[-1][1] - inw[0][1]) / (a1 - a0), 1)
    res['probe_span_fps'] = round(sum(1 for t, _ in probe if a0 <= t <= a1) / (a1 - a0), 1)
# GPU memory: MTLDevice.currentAllocatedSize from the probe (the HUD's graphics-memory field is a different figure).
gpu = probe_gpu_mb or gfx_mb
if gpu: res['gpu_peak_mb'] = round(gpu)
# Presents the system never showed (presentedTime 0) inside the window. A long streak while the app keeps presenting
# means the window itself was not on screen (covered, Space switched): an environment problem, rerun the run.
pf = D / 'present.jsonl'
if pf.exists() and s is not None and e is not None:
    seq = []
    for line in pf.open():
        try: r = json.loads(line)
        except ValueError: continue
        if r.get('k') == 'p' and s <= r.get('w', 0) <= e: seq.append(r.get('t', 0) == 0)
    streak = best = 0
    for z in seq:
        streak = streak + 1 if z else 0; best = max(best, streak)
    res['unshown'] = sum(seq)
    if best > 30: res['display_stall'] = best
print(json.dumps({k: v for k, v in res.items() if v is not None}, separators=(',', ':')))
