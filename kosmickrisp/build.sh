#!/bin/sh
# SPDX-FileCopyrightText: Copyright 2026 MacGlantine contributors
# SPDX-License-Identifier: MIT
#
# usage: sh kosmickrisp/build.sh [OUT_DIR]
# Builds MacGlantine's KosmicKrisp: the pinned Mesa release (UPSTREAM) with overlay/ copied over
# it. OUT_DIR (default build-kk/out) then holds libvulkan_kosmickrisp.dylib, kosmickrisp_icd.json,
# BUILD_INFO.json and Mesa's licence texts: the KK_DIR of tools/macos/package.sh.
#
# Environment (all optional):
#   KK_WORK_DIR         work folder (default build-kk next to this folder)
#   KK_DOWNLOADS        download cache (default KK_WORK_DIR/downloads)
#   MESA_TARBALL        a local copy of the pinned Mesa tarball (its checksum is checked)
#   KK_AIR_LLVM_CONFIG  llvm-config of the static LLVM 15 (default: built by build-llvm15.sh)
#   LLVM_CONFIG         llvm-config of the LLVM for the host tools (default Homebrew's llvm)
#   BISON_DIR           folder of a GNU Bison >= 3.7 (default Homebrew's bison)
#   MESA_VENV           a Python (>= 3.10) venv with mako, packaging and pyyaml (default: made in
#                       KK_WORK_DIR/venv from PYTHON or the newest python3.1x on PATH)
#   PYTHON              the Python >= 3.10 to make that venv from
#   KK_BUILDTYPE        release (default) | debugoptimized | debug
#   KK_PGO              off (default) | generate: the instrumented driver that writes a profile |
#                       FILE.profdata: optimise with this profile. No LTO: Mesa calls it broken.
#
# Needs: Xcode command line tools, Homebrew meson ninja pkg-config bison llvm spirv-llvm-translator
# spirv-tools glslang python (Python >= 3.10; mako, packaging and pyyaml are installed into a venv).

set -eu
. "$(dirname -- "$0")/common.sh"

out=${1:-$WORK/out}
case $out in /*) ;; *) out=$(pwd)/$out ;; esac
buildtype=${KK_BUILDTYPE:-release}
llvm_config=${LLVM_CONFIG:-$(brew --prefix llvm)/bin/llvm-config}
export MACOSX_DEPLOYMENT_TARGET=27.0
pgo=${KK_PGO:-off}
case $pgo in
    off | generate) pgo_id=$pgo ;;
    *)
        [ -s "$pgo" ] || die "KK_PGO: no profile at $pgo"
        pgo_id=$(shasum -a 256 "$pgo" | cut -d' ' -f1)
        ;;
esac

[ "$(uname -m)" = arm64 ] || die "only Apple Silicon hosts are supported"
command -v meson > /dev/null || die "meson not found"
command -v ninja > /dev/null || die "ninja not found"
[ -x "$llvm_config" ] || die "llvm-config not found at $llvm_config"
# Mesa's SPIR-V assembler grammar needs GNU Bison >= 3.7. macOS's own bison is 2.3, and Homebrew's
# is not on PATH (BISON_DIR names another folder with a newer bison).
bison_dir=${BISON_DIR:-$(brew --prefix bison)/bin}
[ -x "$bison_dir/bison" ] || die "bison >= 3.7 not found in $bison_dir (brew install bison)"
PATH="$bison_dir:$PATH"

# Mesa's generators need Python >= 3.10 with mako, packaging and pyyaml. MESA_VENV names a venv that
# has them; otherwise one is made in the work folder from PYTHON, or the newest python3.1x on PATH
# (macOS's own /usr/bin/python3 is 3.9 and too old).
python_ok() { "$1" -c 'import sys; sys.exit(sys.version_info < (3, 10))' 2> /dev/null; }
if [ -z "${MESA_VENV:-}" ]; then
    MESA_VENV="$WORK/venv"
    if ! python_ok "$MESA_VENV/bin/python3" ||
            ! "$MESA_VENV/bin/python3" -c 'import mako, packaging, yaml' 2> /dev/null; then
        base=${PYTHON:-}
        if [ -z "$base" ]; then
            for candidate in python3.16 python3.15 python3.14 python3.13 python3.12 python3.11 \
                    python3.10 python3; do
                if command -v "$candidate" > /dev/null && python_ok "$(command -v "$candidate")"; then
                    base=$(command -v "$candidate")
                    break
                fi
            done
        fi
        [ -n "$base" ] && python_ok "$base" ||
            die "no Python >= 3.10 found (brew install python, or set PYTHON)"
        log "making a Python venv for Mesa from $base"
        rm -rf "$MESA_VENV"
        "$base" -m venv "$MESA_VENV"
        "$MESA_VENV/bin/python3" -m pip install --quiet mako packaging pyyaml ||
            die "pip could not install mako, packaging and pyyaml"
    fi
fi
PATH="$MESA_VENV/bin:$PATH"
python_ok python3 || die "the Python in $MESA_VENV is older than 3.10"
python3 -c 'import mako, packaging, yaml' 2> /dev/null ||
    die "the Python in $MESA_VENV lacks mako, packaging or pyyaml"

air_llvm_config=${KK_AIR_LLVM_CONFIG:-$WORK/llvm15/build/bin/llvm-config}
if [ -z "${KK_AIR_LLVM_CONFIG:-}" ]; then
    sh "$KK_ROOT/build-llvm15.sh"
fi
[ -x "$air_llvm_config" ] || die "LLVM 15 llvm-config not found at $air_llvm_config"

# ----- source: the pinned release with the overlay ------------------------------------------------
src="$WORK/mesa"
want="$(upstream_get MESA_TARBALL_SHA256) $(overlay_hash)"
if [ "$(cat "$WORK/mesa.stamp" 2> /dev/null || true)" != "$want" ]; then
    log "composing mesa $(upstream_get MESA_SHA) + overlay"
    compose "$src"
    printf '%s\n' "$want" > "$WORK/mesa.stamp"
fi

# ----- meson: host tools, then the driver -----------------------------------------------------------
common="-Dplatforms=macos -Dvulkan-drivers=kosmickrisp -Dgallium-drivers= -Dopengl=false -Dzstd=disabled"

# setup BUILD_DIR ARGS...: configure, or reconfigure an existing build folder
setup() {
    dir=$1
    shift
    if [ -f "$dir/build.ninja" ]; then
        meson setup --reconfigure "$dir" "$src" "$@"
    else
        meson setup "$dir" "$src" "$@"
    fi
}

tools="$WORK/build-tools"
target="$WORK/build-target"
# A folder for each kind and each profile: ninja does not see that a profile has changed.
[ "$pgo_id" = off ] || target="$target-$(printf %.12s "$pgo_id")"
log "host tools"
# shellcheck disable=SC2086
LLVM_CONFIG="$llvm_config" setup "$tools" --buildtype=release -Dinstall-mesa-clc=true \
    -Dinstall-precomp-compiler=true $common
LLVM_CONFIG="$llvm_config" meson compile -C "$tools" mesa_clc vtn_bindgen2 kk_clc

log "driver"
PATH="$tools/src/compiler/clc:$tools/src/compiler/spirv:$tools/src/kosmickrisp/clc:$PATH"
case $pgo_id in
    off) pgo_arg= ;;
    generate) pgo_arg=-Db_pgo=generate ;;
    *)
        pgo_arg=-Db_pgo=use
        mkdir -p "$target"
        cp "$pgo" "$target/default.profdata" # where clang looks: ninja compiles in this folder
        ;;
esac
# shellcheck disable=SC2086
setup "$target" $pgo_arg --buildtype="$buildtype" --cross-file="$KK_ROOT/mesa-aarch64.ini" \
    --prefer-static -Dmesa-clc=system -Dprecomp-compiler=system -Dspirv-tools=disabled \
    -Dshader-cache=enabled "-Dkosmickrisp-air-llvm-config=$air_llvm_config" $common
meson compile -C "$target" vulkan_kosmickrisp kosmickrisp_mesa_icd

dylib="$target/src/kosmickrisp/vulkan/libvulkan_kosmickrisp.dylib"
icd="$target/src/kosmickrisp/vulkan/kosmickrisp_mesa_icd.aarch64.json"
[ -f "$dylib" ] && [ -f "$icd" ] || die "the build left no driver"
minos=$(otool -l "$dylib" | awk '/LC_BUILD_VERSION/{b=1} b&&/minos/{print $2; exit}')
[ "$minos" = "$MACOSX_DEPLOYMENT_TARGET" ] || die "the driver's minimum macOS is $minos"

# ----- output -------------------------------------------------------------------------------------
mkdir -p "$out"
rm -f "$out/libvulkan_kosmickrisp.dylib" # a new inode: macOS caches signatures per inode
cp "$dylib" "$out/libvulkan_kosmickrisp.dylib"
if otool -L "$out/libvulkan_kosmickrisp.dylib" | grep -q '@rpath/libz.1.dylib'; then
    install_name_tool -change @rpath/libz.1.dylib /usr/lib/libz.1.dylib \
        "$out/libvulkan_kosmickrisp.dylib" 2> /dev/null
fi
codesign --force --sign - "$out/libvulkan_kosmickrisp.dylib"
cp "$src/docs/license.rst" "$out/LICENSE.rst"
rm -rf "$out/licenses"
mkdir "$out/licenses"
find "$src/licenses" -maxdepth 1 -type f -exec cp {} "$out/licenses/" \;

python3 - "$icd" "$out" "$(upstream_get MESA_REPO)" "$(upstream_get MESA_SHA)" \
    "$(upstream_get MESA_TARBALL_SHA256)" "$(overlay_hash)" "$buildtype" "$(meson --version)" \
    "$("$llvm_config" --version)" "$("$air_llvm_config" --version)" \
    "$(clang --version | head -n 1)" "$(xcrun --show-sdk-version 2> /dev/null || echo unknown)" \
    "$MACOSX_DEPLOYMENT_TARGET" "$pgo_id" << 'PY'
import datetime
import hashlib
import json
import os
import sys

(icd, out, repo, sha, tarball, overlay, buildtype, meson, llvm, air_llvm, clang, sdk,
 deploy, pgo) = sys.argv[1:15]
data = json.load(open(icd))
data["ICD"]["library_path"] = "./libvulkan_kosmickrisp.dylib"
with open(os.path.join(out, "kosmickrisp_icd.json"), "w") as f:
    json.dump(data, f, indent=4, sort_keys=True)
    f.write("\n")
dylib = open(os.path.join(out, "libvulkan_kosmickrisp.dylib"), "rb").read()
info = {
    "mesa_repo": repo,
    "mesa_sha": sha,
    "mesa_tarball_sha256": tarball,
    "overlay_sha256": overlay,
    "dylib_sha256": hashlib.sha256(dylib).hexdigest(),
    "buildtype": buildtype,
    "pgo": pgo,
    "toolchain": {"meson": meson, "llvm_host_tools": llvm, "llvm_air": air_llvm, "clang": clang,
                  "macos_sdk": sdk, "macos_deployment_target": deploy},
    "date": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
}
with open(os.path.join(out, "BUILD_INFO.json"), "w") as f:
    json.dump(info, f, indent=2)
    f.write("\n")
PY
log "done: $out (KK_DIR for tools/macos/package.sh)"
