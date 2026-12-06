#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 MacGlantine contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""detect.py title|house REFS CAPDIR TIMEOUT PID: waits for a scene in the apps' frame captures.

Both apps write a capture every N presents (EDEN_NX2_FRAME_CAPTURE, 1280x720 TGA). The same rule is used for both:
  title  MKW's title screen: the white glyphs of the "Press L+R" prompt match REFS/title-mask.npy (pixels at
         y 645:690, x 420:860 whose min channel > 200), at least 80 % of the glyph pixels white and under 15 % of the
         others (the background moves).
  house  OoT gameplay in the house: the minimap (bottom right) and the hearts (top left), averaged 2x2 to 640x360,
         differ from REFS/house.npz by less than 20 / 25 (mean absolute difference per channel), in two consecutive
         captures. Measured: title, intro and file select 29..49 / 22..53, the house 2..19 / 2..21.
The reference files are made from your own captures with make_refs.py (no game imagery ships with this kit).
Without a reference file it only waits 2 minutes (so the run leaves captures to make one from) and exits 1.
Exit 0 = found (prints the capture name), 1 = timeout, 2 = the app (PID) has ended."""
import os, sys, time
from pathlib import Path
import numpy as np

kind, refs, cap, timeout, pid = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), float(sys.argv[4]), int(sys.argv[5])

def tga(f):
    b = f.read_bytes(); w = b[12] | b[13] << 8; h = b[14] | b[15] << 8
    x = np.frombuffer(b, np.uint8, w * h * 4, 18).reshape(h, w, 4)
    return (x if b[17] & 0x20 else x[::-1])[..., 2::-1]

def gone():
    try: os.kill(pid, 0); return False
    except ProcessLookupError: return True
    except PermissionError: return False

need_file = refs / ('title-mask.npy' if kind == 'title' else 'house.npz')
if kind in ('title', 'house') and not need_file.exists():
    # no reference yet: keep the run going for 2 minutes so it leaves captures to make one from (make_refs.py)
    print(f'{need_file} missing: collecting captures for make_refs.py', file=sys.stderr)
    end = time.monotonic() + min(timeout, 120)
    while time.monotonic() < end and not gone(): time.sleep(1)
    sys.exit(1)

if kind == 'title':
    mask = np.load(refs / 'title-mask.npy')
    def match(f):
        x = tga(f)[645:690, 420:860]
        if x.shape[:2] != mask.shape: return False
        w = x.min(2) > 200
        return bool(w[mask].mean() > 0.8 and w[~mask].mean() < 0.15)
    need = 1
elif kind == 'house':
    ref = np.load(refs / 'house.npz')
    def match(f):
        x = tga(f).astype(np.float32)
        if x.shape[:2] != (720, 1280): return False
        x = x.reshape(360, 2, 640, 2, 3).mean((1, 3))
        m = np.abs(x[265:345, 470:630] - ref['minimap']).mean(); h = np.abs(x[8:30, 20:75] - ref['hearts']).mean()
        return m < 20 and h < 25
    need = 2
else:
    sys.exit('detect.py title|house REFS CAPDIR TIMEOUT PID')

deadline, seen, hits = time.monotonic() + timeout, set(), 0
while time.monotonic() < deadline:
    if gone(): sys.exit(2)
    for f in sorted(cap.glob('nx2-frame-*.tga'), key=lambda f: f.stat().st_mtime)[:-1]:   # newest may be half written
        if f.name in seen: continue
        seen.add(f.name)
        try: ok = match(f)
        except (OSError, ValueError): ok = False
        hits = hits + 1 if ok else 0
        if hits >= need: print(f.name); sys.exit(0)
    time.sleep(0.5)
sys.exit(1)
