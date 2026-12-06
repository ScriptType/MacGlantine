#!/bin/sh
# SPDX-FileCopyrightText: Copyright 2026 MacGlantine contributors
# SPDX-License-Identifier: MIT
#
# usage: sh kosmickrisp/bump.sh NEW_MESA_SHA
# Moves the overlay to another Mesa commit: every overlay file that Mesa has at both commits gets
# a three-way merge (git merge-file: ours = overlay, base = the pinned commit, theirs = the new
# one); files only the overlay has stay as they are. Conflicts are left in the files with the
# usual markers and listed. UPSTREAM then names the new commit and its tarball's checksum.
# Review with git diff, build, test, commit.

set -eu
. "$(dirname -- "$0")/common.sh"

new=${1:?usage: bump.sh NEW_MESA_SHA}
old=$(upstream_get MESA_SHA)
[ "$new" != "$old" ] || die "the overlay is already on $new"
tmp=$(mktemp -d "${TMPDIR:-/tmp}/kk-bump.XXXXXX")
trap 'rm -rf "$tmp"' EXIT HUP INT TERM

old_tarball=$(mesa_tarball)
url=$(sed -n 's/^MESA_TARBALL_URL=//p' "$KK_ROOT/UPSTREAM" | sed "s/@SHA@/$new/g")
new_tarball="$DOWNLOADS/mesa-$new.tar.gz"
if [ ! -f "$new_tarball" ]; then
    mkdir -p "$DOWNLOADS"
    log "downloading $url"
    curl -fL --retry 3 -o "$new_tarball.part" "$url" || die "download failed: $url"
    mv "$new_tarball.part" "$new_tarball"
fi
new_sha256=$(sha256_of "$new_tarball")
mkdir "$tmp/old" "$tmp/new"
tar -xzf "$old_tarball" -C "$tmp/old"
tar -xzf "$new_tarball" -C "$tmp/new"
base="$tmp/old/mesa-$old"
theirs="$tmp/new/mesa-$new"
[ -d "$theirs" ] || die "$new_tarball does not hold mesa-$new"

conflicts=0
merged=0
cd "$KK_ROOT/overlay"
for file in $(find . -type f | sed 's|^\./||' | LC_ALL=C sort); do
    if [ -f "$base/$file" ] && [ -f "$theirs/$file" ]; then
        if cmp -s "$base/$file" "$theirs/$file"; then
            continue
        fi
        merged=$((merged + 1))
        if ! git merge-file -L overlay -L "mesa $old" -L "mesa $new" "$file" "$base/$file" \
                "$theirs/$file"; then
            echo "conflict: $file"
            conflicts=$((conflicts + 1))
        fi
    elif [ -f "$base/$file" ]; then
        echo "removed in mesa $new (still in the overlay): $file"
    elif [ -f "$theirs/$file" ]; then
        echo "added in mesa $new as well (the overlay's copy wins): $file"
    fi
done

sed -i '' -e "s/^MESA_SHA=.*/MESA_SHA=$new/" \
    -e "s/^MESA_TARBALL_SHA256=.*/MESA_TARBALL_SHA256=$new_sha256/" "$KK_ROOT/UPSTREAM"
log "overlay on mesa $new: $merged files merged, $conflicts with conflicts"
[ "$conflicts" -eq 0 ] || exit 1
