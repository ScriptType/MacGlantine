#!/bin/zsh
# SPDX-FileCopyrightText: 2026 MacGlantine contributors
# SPDX-License-Identifier: GPL-3.0-or-later
#
# run.zsh OUT KIND APP CACHE MODE SCENE: one benchmark run of one emulator, measured from outside the app.
#   OUT    a new directory for this run's files (must not exist yet)
#   KIND   m = MacGlantine, l = Lichii
#   APP    the app bundle to run (a per-run copy from mkcold.zsh; its bundled command-line frontend is started:
#          glantine-cli in MacGlantine from v0.1.0, eden-cli in Lichii and older builds)
#   CACHE  the run's shader cache directory (XDG_CACHE_HOME): empty = cold run; the cold run's directory again = warm
#   MODE   o = original fps (speed limit 100 %, vsync), u = uncapped
#   SCENE  mkw = Mario Kart World title flyover (no input); oot = Ocarina of Time, camera turn inside a house
# Required environment:
#   GAME      the game to boot (passed to the frontend's -g)
#   DATA      your emulator data directory (keys, firmware, nand). It is COPIED for each run (APFS clone); the run never
#             writes to it. Both apps use the same layout (keys/, nand/, ...).
#   REFS      directory with the scene detectors' reference files (make_refs.py; see README)
# For SCENE=oot also: SAVE = a save directory that starts inside a house (see README), SAVE_REL = its path relative to the
#   data directory, e.g. nand/user/save/0000000000000000/<your profile id>/0400486024DEC000
# Optional: WIN (MKW window seconds, default 60), CAPEVERY (frame-capture interval in presents, default 120),
#   NONCE (MacGlantine: MESA_KK_NONCE, so the pair's warm run hits the cold run's cache), APP_ENV="K=V ..." (extra
#   environment for the app), SANDBOX=0 (no sandbox; not recommended),
#   PROBE (path of presentprobe.dylib, default ./presentprobe/presentprobe.dylib), KEEP_TGA=1 (keep the full-size capture
#   TGAs instead of 640x360 JPEGs: needed once for make_refs.py title).
# What it does: copies DATA (+ SAVE) into OUT/data, writes the config (mkini.py), starts the bundled frontend under
#   sandbox.sb in a clean environment (env -i; HOME and XDG_* inside OUT/data), records frames with presentprobe.dylib
#   (no Metal HUD: its overlay is drawn into the measured window), drives the scene, samples memory, quits the app, writes
#   OUT/result.json (stats.py) and appends one line to results.jsonl next to OUT.
# Close other apps first, keep the window visible and do not switch Spaces during the run: a frame the system never
# shows (window covered, Space switched) is counted, and a long streak of them marks the run as invalid.
setopt no_bg_nice
zmodload zsh/datetime   # EPOCHREALTIME / EPOCHSECONDS (window marks, launch time, rss.csv); unset without it
K=${0:A:h}
D=${1:A}; KIND=$2; APPB=${3:A}; CACHE=${4:A}; MODE=$5; SCENE=$6
CLI=$APPB/Contents/MacOS/glantine-cli; [[ -x $CLI ]] || CLI=$APPB/Contents/MacOS/eden-cli
[[ $KIND == (m|l) && $MODE == (o|u) && $SCENE == (mkw|oot) && -x $CLI ]] ||
  { echo "usage: run.zsh OUT m|l APP CACHE o|u mkw|oot"; exit 1; }
[[ -e $D ]] && { echo "run.zsh: $D exists"; exit 1; }
: ${GAME:?GAME=<game file> required} ${DATA:?DATA=<emulator data dir> required} ${REFS:?REFS=<reference dir> required}
[[ $SCENE == oot ]] && : ${SAVE:?SAVE=<save dir> required for oot} ${SAVE_REL:?SAVE_REL required for oot}
PROBE=${PROBE:-$K/presentprobe/presentprobe.dylib}
mkdir -p $D/cap $CACHE; : > $D/keys
# ---- config, data copy, environment
python3 -I $K/mkini.py $KIND $MODE $D/run.ini ${=MKINI_ARGS} || exit 1
LD=$D/data; mkdir -p $LD/home $LD/config $LD/run
if [[ ${CLI:t} == glantine-cli ]]; then
  # v0.1.0 layout: everything under HOME (no XDG): data in Library/Application Support/Glantine, caches (the
  # driver's own in mesa/) in Library/Caches/Glantine, which points at CACHE so the warm run finds the cold run's cache
  DN="home/Library/Application Support/Glantine"; mkdir -p $LD/home/Library/Caches; ln -s $CACHE $LD/home/Library/Caches/Glantine
else
  DN=$([[ $KIND == l ]] && echo lichii || echo eden)   # the data directory name each app looks for under XDG_DATA_HOME
fi
mkdir -p "$LD/${DN:h}"
cp -cR ${DATA%/} "$LD/$DN" || { echo "data copy failed"; exit 1; }
if [[ $SCENE == oot ]]; then rm -rf "$LD/$DN/$SAVE_REL"; mkdir -p "$LD/$DN/${SAVE_REL:h}"; cp -R ${SAVE%/} "$LD/$DN/$SAVE_REL"; fi
SW=($APPB/Contents/MacOS/nx2_switches.txt $APPB/Contents/Resources/nx2_switches.txt)   # each app's shipped defaults
ENVS=(${(f)"$(/usr/bin/grep -hE '^[A-Z_0-9]+=' $SW 2>/dev/null | tr -d ' ')"}); ENVS=(${ENVS:#})
RUNENV=(HOME=$LD/home CFFIXED_USER_HOME=$LD/home USER=$USER LOGNAME=$USER PATH=/usr/bin:/bin:/usr/sbin:/sbin TMPDIR=$TMPDIR LANG=en_US.UTF-8
  XDG_DATA_HOME=$LD XDG_CONFIG_HOME=$LD/config XDG_CACHE_HOME=$CACHE $ENVS
  EDEN_NX2_FRAME_CAPTURE=$D/cap EDEN_NX2_FRAME_CAPTURE_EVERY=${CAPEVERY:-120} EDEN_NX2_FRAME_CAPTURE_TRIGGER=$D/cap.on
  DYLD_INSERT_LIBRARIES=$PROBE PRESENTPROBE_OUT=$D/present.jsonl)
# No Metal HUD (its overlay is drawn into the measured window). Frame captures (scene detection) only until the scene
# is found: cap.on is removed before the measuring window, so no capture drains the GPU inside it.
: > $D/cap.on
# PRIME=1: an untimed priming run (pair.zsh): our own per-frame perf lines over the window, to count pipeline builds.
[[ ( $PRIME == 1 || $PERFLOG == 1 ) && $KIND == m ]] && RUNENV+=(EDEN_NX2_PERF_TRIGGER=$D/perf.on EDEN_NX2_PERF_WARMUP=0 EDEN_NX2_PERF_WINDOW=$(( ${WIN:-60} * 60 )))
if [[ $KIND == m ]]; then
  RUNENV+=(EDEN_NX2_KEY_LIVE=$D/keys EDEN_NX2_QUIT_TRIGGER=$D/quit); [[ -n $NONCE ]] && RUNENV+=(MESA_KK_NONCE=$NONCE)
else
  RUNENV+=(EDEN_NX2_KEY_PIPE=$D/keys)
fi
[[ -n $APP_ENV ]] && RUNENV+=(${=APP_ENV})
print -l -- $RUNENV | sed "s|$HOME|~|g" > $D/env.txt
{ echo "kind $KIND"; echo "mode $MODE"; echo "scene $SCENE"; echo "app_env ${APP_ENV:-}"
  echo "frontend ${CLI:t}"; echo "frontend_sha256 $(shasum -a 256 $CLI | cut -d' ' -f1)"
  echo "cache_kb_before $(du -sk $CACHE | cut -f1)"; } > $D/meta.txt
SB=(sandbox-exec -f $K/sandbox.sb -D REALHOME=$HOME -D DATA=$LD -D RUN=$D -D CACHE=$CACHE -D APP=$APPB)
[[ $SANDBOX == 0 ]] && SB=()
# ---- launch
echo "epoch $EPOCHREALTIME" > $D/launch.txt
( cd $LD/run && exec $SB /usr/bin/env -i $RUNENV $CLI -c $D/run.ini -g $GAME ) > $D/log.txt 2>&1 &
PID=$!; echo $PID > $D/pid
( echo "t,rss_kb"; while kill -0 $PID 2>/dev/null; do echo "$EPOCHSECONDS,$(ps -o rss= -p $PID | tr -d ' ')"; sleep 2; done ) > $D/rss.csv &
mark() { echo "$1 $EPOCHREALTIME" >> $D/window.txt; }
alive() { kill -0 $PID 2>/dev/null; }
press() { echo "$1," >> $D/keys; }; release() { echo "-$1," >> $D/keys; }
hold() { press $1; sleep $2; release $1; sleep 0.3; }   # wall clock (Lichii reads the key file every 100 ms)
# ---- scene
OK=1
if [[ $SCENE == mkw ]]; then
  # title flyover, no input: the window starts when a capture shows the title screen
  T=$(python3 $K/detect.py title $REFS $D/cap 600 $PID) || { echo "title not reached" >> $D/drive.out; OK=0; }
  if (( OK )); then echo "title at $T" >> $D/drive.out; rm -f $D/cap.on; sleep 1; [[ $PRIME == 1 || $PERFLOG == 1 ]] && : > $D/perf.on; mark start; sleep ${WIN:-60}; mark end; fi
else
  # tap A until two consecutive captures show the house, settle, then one camera-turn round (wall-clock holds)
  python3 $K/detect.py house $REFS $D/cap 600 $PID > $D/ingame.txt 2>> $D/drive.out &
  IGP=$!; n=0
  while kill -0 $IGP 2>/dev/null && (( n < 400 )) && alive; do hold 4 0.15; sleep 0.35; n=$((n+1)); done
  wait $IGP; IGR=$?
  if (( IGR == 0 )); then echo "in game at $(cat $D/ingame.txt) after $n taps" >> $D/drive.out
  else echo "house not reached (rc $IGR) after $n taps" >> $D/drive.out; OK=0; fi
  if (( OK )); then
    rm -f $D/cap.on; sleep 4; [[ $PRIME == 1 || $PERFLOG == 1 ]] && : > $D/perf.on; mark start
    for kv in 15:4.0 13:6.67 15:1.67 12:0.5 15:2.5 14:1.0 13:2.0; do alive && hold ${kv%%:*} ${kv##*:}; done
    mark end
  fi
fi
# ---- memory at the window end, then quit (MacGlantine: quit file; Lichii: SIGTERM, which it handles as a normal quit)
alive && footprint --noCategories -p $PID > $D/footprint-end.txt 2>&1
if [[ $KIND == m ]]; then touch $D/quit; else kill -TERM $PID 2>/dev/null; fi
w=0; while alive && (( w < 300 )); do sleep 0.2; w=$((w+1)); done
alive && { kill -TERM $PID; w=0; while alive && (( w < 30 )); do sleep 1; w=$((w+1)); done; }
alive && echo "STILL RUNNING pid $PID" >> $D/drive.out || echo "exited" >> $D/drive.out
echo "cache_kb_after $(du -sk $CACHE | cut -f1)" >> $D/meta.txt
rm -rf $LD   # the run's copy of your data; your DATA directory was never written
[[ $KEEP_TGA == 1 ]] || for f in $D/cap/*.tga(N); do sips -s format jpeg -Z 640 $f --out ${f%.tga}.jpg >/dev/null 2>&1 && rm -f $f; done
python3 -I $K/stats.py $D > $D/result.json
( print -n -- "{\"tag\":\"${D:t}\",\"kind\":\"$KIND\",\"mode\":\"$MODE\",\"scene\":\"$SCENE\",\"ok\":$OK,\"r\":"
  tr -d '\n' < $D/result.json; echo "}" ) >> ${D:h}/results.jsonl
cat $D/result.json
