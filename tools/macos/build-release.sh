#!/bin/sh
# SPDX-FileCopyrightText: Copyright 2026 MacGlantine contributors
# SPDX-License-Identifier: GPL-3.0-or-later

# Release build of the app and the command-line frontend: ThinLTO, tuned for the M1 so the result
# runs on every Apple Silicon Mac, macOS 27.0 as the minimum, and no call of an API newer than
# that without an availability check. Package the result with tools/macos/package.sh.
#
# usage: tools/macos/build-release.sh [--build-dir DIR] [--version vX.Y.Z] [--updater]
#                                      [--no-pgo | --pgo FILE.profdata | --pgo-generate]
#                                      [--order-file FILE]
#   --build-dir DIR     default build-release (build-pgo-generate with --pgo-generate)
#   --version V         the version the app shows (About, Settings, log), exactly as given;
#                       without it the build shows <commit>-<branch>
#   --updater           official releases: in-app updates (Sparkle; GLANTINE_UPDATER=ON). The
#                       package needs SPARKLE_FEED_URL and SPARKLE_PUBLIC_KEY (package.sh)
#   --no-pgo            no profile (the default)
#   --pgo FILE          optimise with this profile (clang IR profile, see below)
#   --pgo-generate      build the instrumented app that writes such a profile
#   --order-file FILE   functions in this order at the front of the code (one symbol a line)
#   JOBS=N              parallel jobs (default: ninja's)
#
# A profile: build with --pgo-generate, play the scenes that matter with
#   LLVM_PROFILE_FILE=/some/folder/glantine-%p-%m.profraw
# set, quit through the menu (the profile is written at a normal exit), then
#   xcrun llvm-profdata merge -output=glantine.profdata /some/folder/*.profraw
# The profile fits the commit it was trained on: clang drops the profile of every function whose
# control flow changed since.

set -eu

source_dir=$(CDPATH='' cd -- "$(dirname -- "$0")/../.." && pwd)
build_dir=
pgo=off
profile=
version=
updater=OFF
order=
while [ $# -gt 0 ]; do
    case $1 in
        --build-dir) build_dir=$2; shift ;;
        --version) version=$2; shift ;;
        --updater) updater=ON ;;
        --no-pgo) pgo=off; profile= ;;
        --pgo) pgo=use; profile=$2; shift ;;
        --pgo-generate) pgo=generate ;;
        --order-file) order=$2; shift ;;
        *) echo "unknown option $1" >&2; exit 2 ;;
    esac
    shift
done
if [ -z "$build_dir" ]; then
    if [ $pgo = generate ]; then build_dir=build-pgo-generate; else build_dir=build-release; fi
fi
case $build_dir in /*) ;; *) build_dir=$source_dir/$build_dir ;; esac

flags="-mcpu=apple-m1 -Werror=unguarded-availability-new"
link_flags="-Wl,-cache_path_lto,$build_dir/lto-cache"
if [ -n "$order" ]; then
    test -s "$order" || { echo "missing order file $order" >&2; exit 1; }
    order=$(CDPATH='' cd -- "$(dirname -- "$order")" && pwd)/$(basename -- "$order")
    link_flags="$link_flags -Wl,-order_file,$order"
fi
stamp=off
case $pgo in
    use)
        test -s "$profile" || { echo "missing profile $profile" >&2; exit 1; }
        profile=$(CDPATH='' cd -- "$(dirname -- "$profile")" && pwd)/$(basename -- "$profile")
        flags="$flags -fprofile-use=$profile -Wno-profile-instr-unprofiled"
        stamp=$(shasum -a 256 "$profile" | cut -d' ' -f1)
        ;;
    generate)
        flags="$flags -Wno-backend-plugin -fprofile-generate -DEDEN_PGO_GEN"
        link_flags="-fprofile-generate $link_flags"
        stamp=generate
        ;;
esac

export MACOSX_DEPLOYMENT_TARGET=27.0 # also for the dependencies CPM builds
cmake -S "$source_dir" -B "$build_dir" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_OSX_DEPLOYMENT_TARGET=27.0 \
    -DCMAKE_PREFIX_PATH=/opt/homebrew \
    "-DCMAKE_C_FLAGS=$flags" "-DCMAKE_CXX_FLAGS=$flags" "-DCMAKE_OBJCXX_FLAGS=$flags" \
    "-DCMAKE_Swift_FLAGS=-target-cpu apple-m1" \
    "-DCMAKE_EXE_LINKER_FLAGS=$link_flags" "-DCMAKE_SHARED_LINKER_FLAGS=$link_flags" \
    "-DGLANTINE_VERSION=$version" \
    -DENABLE_LTO=ON \
    -DENABLE_WERROR=OFF \
    -DENABLE_UPDATE_CHECKER=OFF \
    -DGLANTINE_UPDATER=$updater \
    -DVulkanHeaders_FORCE_BUNDLED=ON \
    -DVulkanUtilityLibraries_FORCE_BUNDLED=ON

# ninja does not track the profile's content: with another profile every object is built again,
# or ThinLTO would mix two profile summaries.
if [ "$(cat "$build_dir/pgo.stamp" 2>/dev/null || true)" != "$stamp" ]; then
    if [ -e "$build_dir/pgo.stamp" ]; then
        echo "the profile changed: building everything again"
        cmake --build "$build_dir" --target clean > /dev/null
    fi
fi
cmake --build "$build_dir" --target glantine_native yuzu-cmd ${JOBS:+-j "$JOBS"}
echo "$stamp" > "$build_dir/pgo.stamp"

echo "built $build_dir/bin/glantine.app and $build_dir/bin/glantine-cli (PGO: $pgo, version: ${version:-<commit>-<branch>})"
echo "package: KK_DIR=<KosmicKrisp build> ${version:+VERSION=${version#v} }sh tools/macos/package.sh $build_dir <output>.zip"
