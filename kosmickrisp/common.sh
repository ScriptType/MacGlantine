# SPDX-FileCopyrightText: Copyright 2026 MacGlantine contributors
# SPDX-License-Identifier: MIT
#
# Shared by the KosmicKrisp scripts (sourced). Sets KK_ROOT (this folder), WORK (KK_WORK_DIR,
# default build-kk next to this folder) and DOWNLOADS (KK_DOWNLOADS, default WORK/downloads).

KK_ROOT=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
WORK=${KK_WORK_DIR:-$(dirname -- "$KK_ROOT")/build-kk}
DOWNLOADS=${KK_DOWNLOADS:-$WORK/downloads}

log() { printf '==> %s\n' "$*"; }
die() { printf 'error: %s\n' "$*" >&2; exit 1; }

# upstream_get KEY: a value of UPSTREAM (@SHA@ in a URL stands for MESA_SHA)
upstream_get() {
    value=$(sed -n "s/^$1=//p" "$KK_ROOT/UPSTREAM" | head -n 1)
    sha=$(sed -n 's/^MESA_SHA=//p' "$KK_ROOT/UPSTREAM" | head -n 1)
    printf '%s\n' "$value" | sed "s/@SHA@/$sha/g"
}

sha256_of() { shasum -a 256 "$1" | cut -d' ' -f1; }

# fetch URL SHA256 FILE: FILE with that checksum, downloaded when it is missing or wrong
fetch() {
    if [ -f "$3" ] && [ "$(sha256_of "$3")" = "$2" ]; then
        return 0
    fi
    mkdir -p "$(dirname -- "$3")"
    log "downloading $1"
    curl -fL --retry 3 -o "$3.part" "$1" || die "download failed: $1"
    got=$(sha256_of "$3.part")
    [ "$got" = "$2" ] || die "checksum of $1 is $got, expected $2"
    mv "$3.part" "$3"
}

# overlay_hash: one checksum over the overlay's paths and contents
overlay_hash() {
    (cd "$KK_ROOT/overlay" && find . -type f | LC_ALL=C sort | while IFS= read -r f; do
        printf '%s %s\n' "$(sha256_of "$f")" "$f"
    done) | shasum -a 256 | cut -d' ' -f1
}

# mesa_tarball: the pinned Mesa source tarball (MESA_TARBALL: a local copy, checked the same way)
mesa_tarball() {
    want=$(upstream_get MESA_TARBALL_SHA256)
    if [ -n "${MESA_TARBALL:-}" ]; then
        [ "$(sha256_of "$MESA_TARBALL")" = "$want" ] || die "$MESA_TARBALL is not the pinned Mesa tarball"
        printf '%s\n' "$MESA_TARBALL"
        return 0
    fi
    file="$DOWNLOADS/mesa-$(upstream_get MESA_SHA).tar.gz"
    fetch "$(upstream_get MESA_TARBALL_URL)" "$want" "$file" >&2
    printf '%s\n' "$file"
}

# compose DIR: the pinned Mesa release with the overlay copied over it, in DIR (replaced)
compose() {
    tarball=$(mesa_tarball)
    rm -rf "$1" "$1.tmp"
    mkdir -p "$1.tmp"
    tar -xzf "$tarball" -C "$1.tmp"
    mv "$1.tmp/mesa-$(upstream_get MESA_SHA)" "$1"
    rmdir "$1.tmp"
    cp -R "$KK_ROOT/overlay/." "$1/"
}
