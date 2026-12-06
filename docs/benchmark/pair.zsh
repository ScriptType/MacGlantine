#!/bin/zsh
# SPDX-FileCopyrightText: 2026 MacGlantine contributors
# SPDX-License-Identifier: GPL-3.0-or-later
#
# pair.zsh KIND MODE SCENE TAG: a cold run and the warm run on the cache it left (same app copy, same cache directory)
# -> $ROOT/runs/TAG-c and $ROOT/runs/TAG-w. KIND m|l, MODE o|u, SCENE mkw|oot.
# Environment: MAPP / LAPP = the MacGlantine / Lichii app bundle (the one for KIND is required), ROOT (default
# ./bench-out), plus everything run.zsh needs (GAME, DATA, REFS; SAVE and SAVE_REL for oot). M_APP_ENV is passed to
# MacGlantine runs as APP_ENV (showcase.zsh sets EDEN_NX2_ASYNC_SKIP_LEVEL=2,
# the release default, explicitly).
setopt err_return
KIND=$1; MODE=$2; SCENE=$3; TAG=$4; K=${0:A:h}; ROOT=${ROOT:-$PWD/bench-out}
case $KIND in m) SRC=${MAPP:?MAPP required};; l) SRC=${LAPP:?LAPP required};; *) echo "pair.zsh m|l o|u mkw|oot TAG"; return 1;; esac
mkdir -p $ROOT/runs $ROOT/apps $ROOT/cache
APPB=$(zsh $K/mkcold.zsh $SRC $ROOT/apps/$TAG.app)
CACHE=$ROOT/cache/$TAG; rm -rf $CACHE; mkdir -p $CACHE
if [[ $KIND == m ]]; then export NONCE=bench-$TAG-$EPOCHSECONDS APP_ENV=$M_APP_ENV; else export APP_ENV=; fi
zsh $K/run.zsh $ROOT/runs/$TAG-c $KIND $APPB $CACHE $MODE $SCENE
zsh $K/run.zsh $ROOT/runs/$TAG-w $KIND $APPB $CACHE $MODE $SCENE
rm -rf $APPB $CACHE
