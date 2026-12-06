#!/bin/zsh
# Builds and runs the shell preview tool: the Swift sources of the native shell plus a mock bridge,
# drawn into PNG files (nothing appears on screen, the process never activates).
#   preview.sh <out-dir> [scene ...]    scenes: preview.sh - list; "movie-*" scenes write short .mp4 films
# The binary is kept in $EG_PREVIEW_BUILD (default: <out-dir>/.build) and rebuilt when a source
# is newer. Not part of the app build.
set -e
here=${0:A:h}; shell=${here:h}; root=${shell:h:h:h}
out=${1:?usage: preview.sh <out-dir> [scene ...]}; shift || true
build=${EG_PREVIEW_BUILD:-$out/.build}
mkdir -p $build
bin=$build/glantine-preview
sources=($shell/Sources/**/*.swift $here/*.swift)
if [[ ! -x $bin || -n $(find $sources -newer $bin 2>/dev/null | head -1) ]]; then
  xcrun swiftc -parse-as-library -swift-version 6 -O -o $bin \
    -I $shell/bridge -module-name glantine_native_shell $sources 2>&1 | grep -v "^$" | tail -40
  [[ ${pipestatus[1]} == 0 ]] || { echo "preview build FAILED"; exit 1; }
fi
[[ $out == - ]] && out=
EG_PREVIEW_REGISTRY=$root/src/common/nx2_switch_registry.jsonl exec $bin ${out:-list} "$@"
