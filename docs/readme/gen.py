#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright 2026 MacGlantine contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""gen.py: writes the README's SVGs next to itself.

    python3 docs/readme/gen.py

The look follows the app (src/yuzu/native_shell/Sources/Common/Theme.swift): ivory on warm
graphite, no hue of its own; rounded display type for headers; the rose of the app icon
(dist/glantine.icon) as the one motif. Text sizes are chosen for a 1200-unit canvas shown about
900 px wide. The numbers of the comparison chart are in COMPARE below; the README's tables carry
the same runs.
"""
from pathlib import Path

OUT = Path(__file__).resolve().parent

# One look for every page: each image is a card with its own ground, so it reads on GitHub's
# light and dark themes and in viewers that ignore <picture>.
THEME = dict(bg0='#2A2724', bg1='#141211', fg='#EDE6DA', fg0='#F7F2E8', fg1='#DCD4C5',
             muted='#A8A095', grey='#8C8377', halo='0.09', line='0.14', card='0.05')
DISPLAY = "ui-rounded, 'SF Pro Rounded', -apple-system, BlinkMacSystemFont, 'Segoe UI', 'Helvetica Neue', Arial, sans-serif"
BODY = "-apple-system, BlinkMacSystemFont, 'Segoe UI', 'Helvetica Neue', Arial, sans-serif"
MONO = "ui-monospace, SFMono-Regular, Menlo, Consolas, monospace"

# The icon's three layers (dist/glantine.icon/Assets), in its 1024-unit space.
HALO = ('M649.57 277.24A60 60 0 0 0 713.68 323.82A141 141 0 1 1 798.7 585.49A60 60 0 0 0 774.21 660.86'
        'A141 141 0 1 1 551.62 822.58A60 60 0 0 0 472.38 822.58A141 141 0 1 1 249.79 660.86'
        'A60 60 0 0 0 225.3 585.49A141 141 0 1 1 310.32 323.82A60 60 0 0 0 374.43 277.24'
        'A141 141 0 1 1 649.57 277.24Z')
ROSE = ('M462.63 376.13L677.4 532.17A84 84 0 1 0 646.89 438.26L564.85 690.74A84 84 0 1 0 644.74 632.7'
        'L379.26 632.7A84 84 0 1 0 459.15 690.74L377.11 438.26A84 84 0 1 0 346.6 532.17'
        'L561.37 376.13A84 84 0 1 0 462.63 376.13Z')


def rose(t, cx, cy, size):
    """The mark, `size` units wide, centred on (cx, cy)."""
    s = size / 1024
    parts = [f'<g transform="translate({cx - 512 * s:.1f} {cy - 512 * s:.1f}) scale({s:.4f})">']
    parts.append(f'<path d="{HALO}" fill="{t["fg"]}" opacity="{t["halo"]}"/>')
    parts.append(f'<path d="{ROSE}" fill="none" stroke="url(#ink)" stroke-width="46" '
                 'stroke-linecap="round" stroke-linejoin="round"/>')
    parts.append('<ellipse cx="512" cy="534" rx="52" ry="34" transform="rotate(-35 512 534)" fill="url(#ink)"/>')
    parts.append('</g>')
    return ''.join(parts)


def seed(t, x, y, fill=None):
    """The rose's seed as a bullet."""
    return (f'<ellipse cx="{x}" cy="{y}" rx="7" ry="4.6" transform="rotate(-35 {x} {y})" '
            f'fill="{fill or t["fg"]}"/>')


def text(x, y, s, size, fill, family=BODY, weight=400, anchor='start', extra=''):
    return (f'<text x="{x}" y="{y}" font-family="{family}" font-size="{size}" font-weight="{weight}" '
            f'fill="{fill}" text-anchor="{anchor}"{extra}>{s}</text>')


def svg(t, w, h, title, desc, body, frame=True):
    card = f'<rect width="{w}" height="{h}" rx="26" fill="url(#field)"/>' if frame else ''
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
            'role="img" aria-labelledby="title desc">\n'
            f'<title id="title">{title}</title>\n<desc id="desc">{desc}</desc>\n'
            '<defs>\n'
            f'<linearGradient id="field" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="{t["bg0"]}"/>'
            f'<stop offset="1" stop-color="{t["bg1"]}"/></linearGradient>\n'
            f'<linearGradient id="ink" gradientUnits="userSpaceOnUse" x1="0" y1="180" x2="0" y2="860">'
            f'<stop offset="0" stop-color="{t["fg0"]}"/><stop offset="1" stop-color="{t["fg1"]}"/></linearGradient>\n'
            '</defs>\n' + card + '\n' + '\n'.join(body) + '\n</svg>\n')


# ---------------------------------------------------------------- hero

def hero(t):
    w, h = 1200, 400
    b = ['<g id="mark">', rose(t, 948, 200, 420), '</g>', '<g id="title-block">']
    b.append(text(64, 104, 'SWITCH 2 EMULATOR FOR APPLE SILICON', 18, t['muted'], MONO, 500,
                  extra=' letter-spacing="2.4"'))
    b.append(text(60, 198, 'MacGlantine', 92, t['fg'], DISPLAY, 600, extra=' letter-spacing="-1"'))
    b.append(text(64, 264, 'Built for the Mac, and much faster.', 36, t['fg'], DISPLAY, 600))
    b.append(text(64, 310, "1.3 to 2.5× upstream's frame rate in our tests on an M5 Max.", 22, t['muted']))
    b.append('</g>')
    return svg(t, w, h, 'MacGlantine',
               'MacGlantine, a Switch 2 emulator for Apple Silicon. Built for the Mac, and much faster: '
               "1.3 to 2.5 times upstream's frame rate in our tests on an M5 Max. Beside the name, the "
               "app's five-loop rose mark.", b)


# ---------------------------------------------------------------- how it fits together

def stack(t):
    w, h = 1200, 470
    b = [text(56, 70, 'One app, nothing else to install', 30, t['fg'], DISPLAY, 600)]
    # legend: what is in the bundle, what is macOS
    b.append(f'<rect x="760" y="50" width="26" height="18" rx="5" fill="none" stroke="{t["fg"]}" stroke-width="2"/>')
    b.append(text(796, 66, 'in the app', 18, t['muted']))
    b.append(f'<rect x="920" y="50" width="26" height="18" rx="5" fill="none" stroke="{t["grey"]}" '
             'stroke-width="2" stroke-dasharray="5 4"/>')
    b.append(text(956, 66, 'part of macOS', 18, t['muted']))

    # row 1: what you see
    b.append(text(56, 126, 'WHAT YOU SEE', 18, t['muted'], MONO, 500, extra=' letter-spacing="2"'))
    b.append(f'<rect x="56" y="142" width="1088" height="92" rx="14" fill="{t["fg"]}" fill-opacity="{t["card"]}" '
             f'stroke="{t["fg"]}" stroke-width="2"/>')
    b.append(text(84, 180, 'The Mac app', 24, t['fg'], DISPLAY, 600))
    b.append(text(84, 212, 'SwiftUI and AppKit', 19, t['muted']))
    for i, name in enumerate(['Library', 'Game bar', 'Settings', 'Who is playing?']):
        x = 372 + i * 190
        b.append(seed(t, x, 188))
        b.append(text(x + 18, 195, name, 21, t['fg']))

    # row 2: what runs the game
    b.append(text(56, 282, 'WHAT RUNS THE GAME', 18, t['muted'], MONO, 500, extra=' letter-spacing="2"'))
    boxes = [('Processor', "Apple's Hypervisor", 'runs the game code', False),
             ('Renderer', 'console graphics', 'become Vulkan', True),
             ('KosmicKrisp', 'the driver:', 'Vulkan becomes Metal', True),
             ('Metal', "your Mac's GPU", 'draws the frame', False)]
    bw, gap, y0, bh = 245, 36, 298, 124
    for i, (name, l1, l2, ours) in enumerate(boxes):
        x = 56 + i * (bw + gap)
        if ours:
            b.append(f'<rect x="{x}" y="{y0}" width="{bw}" height="{bh}" rx="14" fill="{t["fg"]}" '
                     f'fill-opacity="{t["card"]}" stroke="{t["fg"]}" stroke-width="2"/>')
        else:
            b.append(f'<rect x="{x}" y="{y0}" width="{bw}" height="{bh}" rx="14" fill="none" '
                     f'stroke="{t["grey"]}" stroke-width="2" stroke-dasharray="7 6"/>')
        b.append(text(x + 24, y0 + 42, name, 24, t['fg'], DISPLAY, 600))
        b.append(text(x + 24, y0 + 74, l1, 19, t['muted']))
        b.append(text(x + 24, y0 + 100, l2, 19, t['muted']))
        if i < len(boxes) - 1:   # arrow to the next box
            ax, ay = x + bw + 7, y0 + bh / 2
            b.append(f'<path d="M{ax} {ay}h{gap - 16}m-8 -7l8 7l-8 7" fill="none" stroke="{t["muted"]}" '
                     'stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>')
    return svg(t, w, h, 'How MacGlantine fits together',
               'The app bundle holds the native Mac interface (Library, game bar, Settings, Who is playing?), '
               "the renderer and the KosmicKrisp driver. Game code runs on Apple's Hypervisor; the renderer turns "
               "the console's graphics into Vulkan, KosmicKrisp turns Vulkan into Metal, and Metal draws on the "
               "Mac's GPU. Hypervisor and Metal are part of macOS.", b)


# ---------------------------------------------------------------- comparison chart

# (game, scene and cache, late frames per 1,000 at 60 fps [ours, upstream], uncapped fps [ours, upstream],
#  peak memory in GB as Activity Monitor shows it [ours, upstream]; the README tables' values)
COMPARE = [
    ('Mario Kart World', 'title flyover, cold', (21.4, 496.2), (64.8, 49.7), (14, 30)),
    ('Mario Kart World', 'title flyover, warm', (6.4, 579.3), (81.9, 47.0), (14, 30)),
    ('Ocarina of Time', 'camera turn, cold', (14.3, 132.4), (119.7, 48.8), (17, 28)),
    ('Ocarina of Time', 'camera turn, warm', (2.4, 37.5), (130.2, 62.4), (18, 24)),
]


def bar(x, y, width, fill):
    """A bar from its baseline at x: square there, 4 units round at the data end."""
    width = max(width, 2.0)
    r = min(4.0, width / 2)
    return (f'<path d="M{x} {y}h{width - r:.1f}a{r} {r} 0 0 1 {r} {r}v{18 - 2 * r}a{r} {r} 0 0 1 -{r} {r}'
            f'h-{width - r:.1f}z" fill="{fill}"/>')


def pct(per_k):
    v = per_k / 10
    return f'{v:.1f}%' if v < 10 else f'{v:.0f}%'


def compare(t):
    w, h = 1200, 690
    xa, xb, xc, span = 322, 600, 878, 196  # panel baselines, bar length at the scale's end
    late_max, fps_max, mem_max = 60.0, 140.0, 32.0   # percent, fps, GB
    b = [text(56, 70, 'MacGlantine and Lichii on the same Mac', 30, t['fg'], DISPLAY, 600)]
    b.append(text(56, 104, 'Two scenes, each with an empty shader cache (cold) and a filled one (warm).', 20, t['muted']))
    # legend
    b.append(f'<rect x="56" y="134" width="22" height="14" rx="3" fill="{t["fg"]}"/>')
    b.append(text(88, 148, 'MacGlantine', 20, t['fg']))
    b.append(f'<rect x="236" y="134" width="22" height="14" rx="3" fill="{t["grey"]}"/>')
    b.append(text(268, 148, 'Lichii (upstream)', 20, t['fg']))
    # panel heads
    for x, head, sub in ((xa, 'Late frames at 60 fps ↓', 'lower is better'), (xb, 'Uncapped frame rate ↑', 'higher is better'),
                         (xc, 'Peak memory ↓', 'as Activity Monitor shows')):
        b.append(text(x, 204, head, 22, t['fg'], BODY, 600))
        b.append(text(x, 230, sub, 18, t['muted']))
    top, row = 252, 88
    bottom = top + row * len(COMPARE)
    # baselines and the 60 fps mark of the right panel
    for x in (xa, xb, xc):
        b.append(f'<path d="M{x} {top}V{bottom - 8}" stroke="{t["fg"]}" stroke-opacity="{t["line"]}" stroke-width="1"/>')
    x60 = xb + span * 60 / fps_max
    b.append(f'<path d="M{x60:.1f} {top}V{bottom - 8}" stroke="{t["fg"]}" stroke-opacity="{t["line"]}" stroke-width="1"/>')
    b.append(text(f'{x60:.1f}', bottom + 14, '60 fps', 18, t['muted'], anchor='middle'))
    for i, (game, scene, late, fps, mem) in enumerate(COMPARE):
        y = top + i * row
        if i:
            b.append(f'<path d="M56 {y - 6}H1144" stroke="{t["fg"]}" stroke-opacity="{t["line"]}" stroke-width="1"/>')
        b.append(text(56, y + 30, game, 21, t['fg'], BODY, 500))
        b.append(text(56, y + 56, scene, 18, t['muted']))
        for j, (fill, lv, fv, mv) in enumerate(((t['fg'], late[0], fps[0], mem[0]), (t['grey'], late[1], fps[1], mem[1]))):
            by = y + 14 + j * 24
            lw = span * (lv / 10) / late_max
            b.append(bar(xa, by, lw, fill))
            b.append(text(f'{xa + max(lw, 2) + 10:.1f}', by + 15, pct(lv), 20, t['fg'], extra=' font-variant-numeric="tabular-nums"'))
            fw = span * fv / fps_max
            b.append(bar(xb, by, fw, fill))
            b.append(text(f'{xb + fw + 10:.1f}', by + 15, f'{fv:.0f}', 20, t['fg'],
                          extra=' font-variant-numeric="tabular-nums"'))
            mw = span * mv / mem_max
            b.append(bar(xc, by, mw, fill))
            b.append(text(f'{xc + mw + 10:.1f}', by + 15, f'{mv:.0f} GB', 20, t['fg'],
                          extra=' font-variant-numeric="tabular-nums"'))
    fy = bottom + 54
    notes = ['Apple M5 Max, 64 GB, macOS 27.0.1. 1× internal resolution (native), docked, both apps. Each at its fastest settings.',
             'One to four runs per bar, shown as their mean. Every run is in docs/benchmark.']
    for k, n in enumerate(notes):
        b.append(text(56, fy + k * 26, n, 18, t['muted']))
    rows = '; '.join(f'{g}, {s}: {pct(l[0])} against {pct(l[1])} late frames, {f[0]:.0f} against {f[1]:.0f} fps uncapped, '
                     f'{m[0]:.0f} against {m[1]:.0f} GB peak memory'
                     for g, s, l, f, m in COMPARE)
    return svg(t, w, h, 'MacGlantine and Lichii on the same Mac',
               'Paired bars for MacGlantine and its upstream Lichii, measured on an Apple M5 Max. '
               'MacGlantine first in each pair. ' + rows + '.', b)


FILES = {
    'hero': hero,
    'stack': stack,
    'compare': compare,
}

if __name__ == '__main__':
    for name, make in FILES.items():
        (OUT / f'{name}.svg').write_text(make(THEME))
    print(f'{len(FILES)} files in {OUT}')
