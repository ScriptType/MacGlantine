#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 MacGlantine contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""make_refs.py title|house IMAGE REFS: makes a scene detector's reference file from one of your own captures.

IMAGE: a 1280x720 frame of the scene: a capture TGA from a run (OUT/cap; run.zsh keeps JPEG copies at 640x360, which
work for `house` only), or any 1280x720 or 640x360 image of the app's game view.
  title  a frame that shows Mario Kart World's title screen with the "Press L+R" prompt -> REFS/title-mask.npy
         (which pixels of the prompt area y 645:690, x 420:860 are white).
  house  a frame of Ocarina of Time in the house of your save, standing still, HUD visible -> REFS/house.npz
         (640x360 crops of the minimap y 265:345, x 470:630 and the hearts y 8:30, x 20:75).
The files hold small crops of your own game's picture; keep them local, do not publish them.
How to get a first capture: run run.zsh once; it fails to find the scene (no reference yet) but keeps the captures in
OUT/cap. Pick the frame there, make the reference, then run again."""
import sys
from pathlib import Path
import numpy as np

kind, img, refs = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
refs.mkdir(parents=True, exist_ok=True)

def load(f):
    if f.suffix.lower() == '.tga':
        b = f.read_bytes(); w = b[12] | b[13] << 8; h = b[14] | b[15] << 8
        x = np.frombuffer(b, np.uint8, w * h * 4, 18).reshape(h, w, 4)
        return (x if b[17] & 0x20 else x[::-1])[..., 2::-1]
    from PIL import Image
    return np.asarray(Image.open(f).convert('RGB'))

x = load(img)
if kind == 'title':
    if x.shape[:2] != (720, 1280): sys.exit('title needs a 1280x720 frame (a capture TGA)')
    mask = x[645:690, 420:860].min(2) > 200
    np.save(refs / 'title-mask.npy', mask); print(f'title-mask.npy: {mask.mean():.1%} of the prompt area white')
elif kind == 'house':
    if x.shape[:2] == (720, 1280): x = x.astype(np.float32).reshape(360, 2, 640, 2, 3).mean((1, 3))
    if x.shape[:2] != (360, 640): sys.exit('house needs a 1280x720 or 640x360 frame')
    np.savez_compressed(refs / 'house.npz', minimap=x[265:345, 470:630], hearts=x[8:30, 20:75]); print('house.npz written')
else:
    sys.exit(__doc__)
