#!/bin/sh
# SPDX-FileCopyrightText: Copyright 2026 MacGlantine contributors
# SPDX-License-Identifier: MIT
#
# usage: sh kosmickrisp/check-overlay.sh MESA_GIT_DIR REV
# The tree-equality gate: the pinned Mesa release plus overlay/ must be exactly the tree of REV
# in a Mesa clone (a branch that carries this driver's changes as commits). Prints the
# differences and fails when there are any.

set -eu
. "$(dirname -- "$0")/common.sh"

repo=${1:?usage: check-overlay.sh MESA_GIT_DIR REV}
rev=${2:?usage: check-overlay.sh MESA_GIT_DIR REV}
tmp=$(mktemp -d "${TMPDIR:-/tmp}/kk-check.XXXXXX")
trap 'rm -rf "$tmp"' EXIT HUP INT TERM

base=$(upstream_get MESA_SHA)
git -C "$repo" merge-base --is-ancestor "$base" "$rev" ||
    die "$rev does not descend from the pinned Mesa commit $base"
compose "$tmp/composed"
mkdir "$tmp/reference"
git -C "$repo" archive "$rev" | tar -x -C "$tmp/reference"
if diff -rq --no-dereference "$tmp/composed" "$tmp/reference"; then
    log "overlay equals $rev ($(git -C "$repo" rev-parse --short=12 "$rev")): $(find "$KK_ROOT/overlay" -type f | wc -l | tr -d ' ') files over mesa $base"
else
    die "the composed tree differs from $rev"
fi
