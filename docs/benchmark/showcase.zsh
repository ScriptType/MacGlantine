#!/bin/zsh
# SPDX-FileCopyrightText: 2026 MacGlantine contributors
# SPDX-License-Identifier: GPL-3.0-or-later
#
# showcase.zsh: the published run set. Each item is a cold + warm pair (pair.zsh); the apps alternate (A-B-B-A).
#   MKW title flyover: m-o l-o l-u m-u, then a second round m-u l-u l-o (the published set skipped its last m-o).
#   OoT camera turn:   m-o l-o, then m-u l-u (one pair each).
# Needs MAPP, LAPP, GAME_MKW, GAME_OOT, DATA, REFS, SAVE, SAVE_REL (see README). About 2 h; the screen must stay on and
# the windows visible. Then: python3 table.py $ROOT/results.jsonl --chart $ROOT/chart.svg
K=${0:A:h}; S=$(date +%m%d%H%M); export M_APP_ENV=${M_APP_ENV-}   # MacGlantine at its default settings (no environment overrides)
run() { GAME=$1 zsh $K/pair.zsh ${@:2}; }
run $GAME_MKW m o mkw mkw-m-o-1-$S; run $GAME_MKW l o mkw mkw-l-o-1-$S; run $GAME_MKW l u mkw mkw-l-u-1-$S; run $GAME_MKW m u mkw mkw-m-u-1-$S
run $GAME_MKW m u mkw mkw-m-u-2-$S; run $GAME_MKW l u mkw mkw-l-u-2-$S; run $GAME_MKW l o mkw mkw-l-o-2-$S
run $GAME_OOT m o oot oot-m-o-1-$S; run $GAME_OOT l o oot oot-l-o-1-$S; run $GAME_OOT m u oot oot-m-u-1-$S; run $GAME_OOT l u oot oot-l-u-1-$S
