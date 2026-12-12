#!/bin/sh
# SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
# SPDX-License-Identifier: GPL-3.0-or-later

# usage: KK_DIR=<KosmicKrisp build> sh tools/macos/package.sh BUILD_DIR OUTPUT.zip
# Environment:
#   KK_DIR                       the KosmicKrisp build to bundle (required)
#   VULKAN_LOADER                the Vulkan loader to bundle (default: Homebrew's)
#   VERSION                      the version for the bundle's Info.plist (e.g. 1.0.2)
#   PACKAGE_BUNDLE_ID            another bundle identifier (default: the build's, app.glantine)
#   SPARKLE_FEED_URL             official releases (a build with GLANTINE_UPDATER): the update
#                                feed (HTTPS appcast URL) written to the Info.plist; needs VERSION,
#                                SPARKLE_PUBLIC_KEY and SPARKLE_AUTO_CHECKS
#   SPARKLE_PUBLIC_KEY           the feed's EdDSA public key (base64, generate_keys -p)
#   SPARKLE_AUTO_CHECKS          on: daily update checks from the first start; ask: Sparkle asks
#                                at the second start
#   BOTTLE_CACHE                 where downloaded Homebrew bottles are kept
#                                (default: BUILD_DIR/bottles)
#   PACKAGE_SKIP_LAUNCH_CHECKS   1: nothing of the package is started

set -eu

build_dir=${1:?Usage: package.sh BUILD_DIR OUTPUT.zip}
output=${2:?Usage: package.sh BUILD_DIR OUTPUT.zip}
# The only graphics driver: MacGlantine's KosmicKrisp build (KK_DIR holds libvulkan_kosmickrisp.dylib
# and kosmickrisp_icd.json) with the Vulkan loader (VULKAN_LOADER, default Homebrew's). Without
# them there is no package.
kk_dir=${KK_DIR:?KK_DIR must point to the MacGlantine KosmicKrisp build}
loader=${VULKAN_LOADER:-$(brew --prefix)/lib/libvulkan.1.dylib}
for file in "$kk_dir/libvulkan_kosmickrisp.dylib" "$kk_dir/kosmickrisp_icd.json" "$loader"; do
    test -s "$file" || { echo "missing $file" >&2; exit 1; }
done
source_dir=$(CDPATH='' cd -- "$(dirname -- "$0")/../.." && pwd)
stage=$(mktemp -d "${TMPDIR:-/tmp}/glantine-package.XXXXXX")
trap 'rm -rf "$stage"' EXIT HUP INT TERM

# The bundle people see is MacGlantine.app; its identifier (app.glantine) and executable (glantine)
# keep the build's names.
app="$stage/MacGlantine.app"
ditto "$build_dir/bin/glantine.app" "$app"
# Sparkle (official builds): the app is not sandboxed, so the XPC services are not needed; headers
# and modules are build inputs only.
sparkle="$app/Contents/Frameworks/Sparkle.framework"
# The app has the updater when its executable links Sparkle; the framework must be there exactly
# then (a build folder can keep a stale copy).
updater=no
if otool -L "$app/Contents/MacOS/glantine" | grep -q '@rpath/Sparkle.framework/'; then
    updater=yes
fi
case $updater:$(test -e "$sparkle" && echo framework) in
    yes:framework | no:) ;;
    yes:*) echo "glantine links Sparkle, but the app has no Sparkle.framework" >&2; exit 1 ;;
    *) echo "Sparkle.framework in the app, but glantine does not link it (stale build folder?)" >&2; exit 1 ;;
esac
if [ $updater = yes ]; then
    for part in XPCServices Headers PrivateHeaders Modules; do
        rm -rf "$sparkle/Versions/B/$part"
        rm -f "$sparkle/$part"
    done
fi
rm -f "$app/Contents/MacOS/nx2_switches.txt"
cp -f "$build_dir/bin/glantine-cli" "$app/Contents/MacOS/glantine-cli"
mkdir -p "$app/Contents/Frameworks" "$app/Contents/Resources/vulkan/icd.d"
cp -f "$loader" "$app/Contents/Frameworks/libvulkan.1.dylib"
chmod u+w "$app/Contents/Frameworks/libvulkan.1.dylib"
install_name_tool -id @rpath/libvulkan.1.dylib "$app/Contents/Frameworks/libvulkan.1.dylib"
cp -f "$kk_dir/libvulkan_kosmickrisp.dylib" "$app/Contents/Frameworks/"
python3 - "$kk_dir/kosmickrisp_icd.json" "$app/Contents/Resources/vulkan/icd.d/kosmickrisp_icd.json" <<'PY'
import json
import sys

icd = json.load(open(sys.argv[1]))
icd["ICD"]["library_path"] = "../../../Frameworks/libvulkan_kosmickrisp.dylib"  # relative to the JSON
open(sys.argv[2], "w").write(json.dumps(icd, indent=4, sort_keys=True) + "\n")
PY
# What the driver was built from, without the builder's paths.
if [ -s "$kk_dir/BUILD_INFO.json" ]; then
    python3 - "$kk_dir/BUILD_INFO.json" "$app/Contents/Resources/kosmickrisp_BUILD_INFO.json" <<'PY'
import json
import sys

info = json.load(open(sys.argv[1]))
for key in ("mesa_worktree", "build_dir"):
    info.pop(key, None)
open(sys.argv[2], "w").write(json.dumps(info, indent=2) + "\n")
PY
fi
if [ -n "${VERSION:-}" ]; then
    /usr/libexec/PlistBuddy -c "Set :CFBundleShortVersionString $VERSION" \
        -c "Set :CFBundleVersion $VERSION" "$app/Contents/Info.plist"
fi
if [ -n "${PACKAGE_BUNDLE_ID:-}" ]; then
    /usr/libexec/PlistBuddy -c "Set :CFBundleIdentifier $PACKAGE_BUNDLE_ID" "$app/Contents/Info.plist"
fi
# In-app updates: Sparkle compares CFBundleVersion, so it must be a plain dotted number. Installs
# always ask (SUAllowsAutomaticUpdates false); archive and feed must both carry a valid signature.
if [ -n "${SPARKLE_FEED_URL:-}" ]; then
    echo "${VERSION:-}" | grep -Eq '^[0-9]+(\.[0-9]+){1,3}$' || {
        echo "SPARKLE_FEED_URL needs VERSION as a dotted number (got '${VERSION:-}')" >&2; exit 1; }
    test -n "${SPARKLE_PUBLIC_KEY:-}" || { echo "SPARKLE_FEED_URL needs SPARKLE_PUBLIC_KEY" >&2; exit 1; }
    test $updater = yes || {
        echo "SPARKLE_FEED_URL needs a build with GLANTINE_UPDATER=ON (glantine does not link Sparkle)" >&2
        exit 1
    }
    plist="$app/Contents/Info.plist"
    /usr/libexec/PlistBuddy -c "Add :SUFeedURL string $SPARKLE_FEED_URL" \
        -c "Add :SUPublicEDKey string $SPARKLE_PUBLIC_KEY" \
        -c "Add :SUVerifyUpdateBeforeExtraction bool true" \
        -c "Add :SURequireSignedFeed bool true" \
        -c "Add :SUSignedFeedFailureExpirationInterval integer 0" \
        -c "Add :SUAllowsAutomaticUpdates bool false" "$plist"
    case ${SPARKLE_AUTO_CHECKS:-} in
        on) /usr/libexec/PlistBuddy -c "Add :SUEnableAutomaticChecks bool true" "$plist" ;;
        ask) ;;
        *) echo "SPARKLE_AUTO_CHECKS must be on or ask (got '${SPARKLE_AUTO_CHECKS:-}')" >&2; exit 1 ;;
    esac
elif [ $updater = yes ]; then
    echo "note: Sparkle without SPARKLE_FEED_URL: the app has no updater" >&2
fi
min_os=$(/usr/libexec/PlistBuddy -c 'Print :LSMinimumSystemVersion' "$app/Contents/Info.plist")

# Every library the executables need that is not part of macOS goes into Frameworks, and every
# reference to it becomes bundle-relative (@loader_path); rpaths that point at the build machine
# go.
python3 - "$app" <<'PY'
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

app = Path(sys.argv[1])
frameworks = app / "Contents/Frameworks"
SYSTEM = ("/System/Library/", "/usr/lib/")


def load_commands(path):
    text = subprocess.check_output(["otool", "-l", str(path)], text=True)
    deps = re.findall(
        r"cmd LC_(?:LOAD|LOAD_WEAK|REEXPORT|LAZY_LOAD|LOAD_UPWARD)_DYLIB\n.*\n\s+name (.*) \(offset", text)
    rpaths = re.findall(r"cmd LC_RPATH\n.*\n\s+path (.*) \(offset", text)
    return deps, rpaths


todo = [app / "Contents/MacOS/glantine", app / "Contents/MacOS/glantine-cli",
        frameworks / "libvulkan.1.dylib", frameworks / "libvulkan_kosmickrisp.dylib"]
done = set()
while todo:
    binary = todo.pop()
    if binary in done:
        continue
    done.add(binary)
    deps, rpaths = load_commands(binary)
    args = []
    for dep in deps:
        if dep.startswith(SYSTEM):
            continue
        name = Path(dep).name
        bundled = frameworks / name
        if dep.startswith("@rpath/") and ".framework/" in dep and (frameworks / dep[7:]).exists():
            continue  # a bundled framework (Sparkle), found through @loader_path/../Frameworks
        if not bundled.exists():
            if dep.startswith("@"):
                raise SystemExit(f"{binary.name}: {dep} is not in the bundle")
            shutil.copy2(os.path.realpath(dep), bundled)
            os.chmod(bundled, 0o755)
            subprocess.check_call(["install_name_tool", "-id", f"@rpath/{name}", str(bundled)])
        todo.append(bundled)
        wanted = "@loader_path/" + os.path.relpath(bundled, binary.parent)
        if dep != wanted:
            args += ["-change", dep, wanted]
    for rpath in rpaths:
        if not rpath.startswith(("@loader_path", "@executable_path")):
            args += ["-delete_rpath", rpath]
    if args:
        subprocess.check_call(["install_name_tool", *args, str(binary)],
                              stderr=subprocess.DEVNULL)
print(f"bundled {len(done) - 2} libraries")
PY

# Homebrew libraries built for a newer macOS than the app's minimum are replaced by their bottles
# for that minimum.
python3 "$source_dir/tools/macos/min_os_bottles.py" "$app" --min-os "$min_os" \
    --cache "${BOTTLE_CACHE:-$build_dir/bottles}"
# The licence texts of everything in the package, with the address of each source.
python3 "$source_dir/tools/macos/licenses.py" --build-dir "$build_dir" --app "$app" \
    --kk-dir "$kk_dir" --bottles "${BOTTLE_CACHE:-$build_dir/bottles}/replaced.json"

# Ad-hoc, inside out, the hypervisor entitlement on both executables.
sh "$source_dir/tools/macos/sign.sh" "$app"

ditto -c -k --sequesterRsrc --keepParent "$app" "$output"
ditto -x -k "$output" "$stage/unpacked"
app="$stage/unpacked/MacGlantine.app"

plutil -lint "$app/Contents/Info.plist"
test "$(/usr/libexec/PlistBuddy -c 'Print :CFBundleExecutable' "$app/Contents/Info.plist")" = glantine
test -s "$app/Contents/Resources/glantine.icns"
test -s "$app/Contents/Resources/nx2_switches.txt"
test -s "$app/Contents/Frameworks/libvulkan.1.dylib"
test -s "$app/Contents/Resources/vulkan/icd.d/kosmickrisp_icd.json"
test -s "$app/Contents/Resources/Licenses/THIRD_PARTY_NOTICES.txt"
test -s "$app/Contents/Resources/Licenses/MacGlantine/LICENSE.txt"
test -s "$app/Contents/Frameworks/libvulkan_kosmickrisp.dylib"
sparkle="$app/Contents/Frameworks/Sparkle.framework"
if [ $updater = yes ]; then
    # The zip kept the framework's symlinks and modes; no XPC services.
    for link in Versions/Current Sparkle Resources Autoupdate Updater.app; do
        test -L "$sparkle/$link" || { echo "Sparkle.framework/$link is not a symlink" >&2; exit 1; }
    done
    test -x "$sparkle/Versions/B/Autoupdate"
    test -x "$sparkle/Versions/B/Updater.app/Contents/MacOS/Updater"
    test ! -e "$sparkle/Versions/B/XPCServices" || { echo "Sparkle XPC services left" >&2; exit 1; }
fi
codesign --verify --deep --strict --verbose=2 "$app"
python3 "$source_dir/tools/macos/distcheck.py" "$app" --min-os "$min_os"

find "$app" -type f | while IFS= read -r binary; do
    if ! file -b "$binary" | grep -q 'Mach-O'; then
        continue
    fi
    lipo "$binary" -verify_arch arm64
    otool -arch arm64 -L "$binary" | tail -n +2 | awk '{print $1}' | while IFS= read -r dependency; do
        case "$dependency" in
            /System/Library/* | /usr/lib/*) ;;
            @rpath/*) test -e "$app/Contents/Frameworks/${dependency#@rpath/}" ;;
            @loader_path/*) test -e "$(dirname "$binary")/${dependency#@loader_path/}" ;;
            @executable_path/*) test -e "$app/Contents/MacOS/${dependency#@executable_path/}" ;;
            *)
                echo "Unbundled dependency in $binary: $dependency" >&2
                exit 1
                ;;
        esac
    done
done

for executable in glantine glantine-cli; do
    codesign --display --entitlements :- "$app/Contents/MacOS/$executable" \
        > "$stage/$executable-entitlements.plist"
    test "$(/usr/libexec/PlistBuddy -c 'Print :com.apple.security.hypervisor' \
        "$stage/$executable-entitlements.plist")" = true || {
        echo "$executable lacks com.apple.security.hypervisor" >&2
        exit 1
    }
done

# PACKAGE_SKIP_LAUNCH_CHECKS=1: the package is made and checked as files only; nothing of it is
# started (for build machines where an app window must not come up).
if [ "${PACKAGE_SKIP_LAUNCH_CHECKS:-0}" = 1 ]; then
    echo "Packaged; launch checks skipped (PACKAGE_SKIP_LAUNCH_CHECKS=1)"
    exit 0
fi

python3 - "$app" "$stage" <<'PY'
import os
from pathlib import Path
import subprocess
import sys

app = Path(sys.argv[1])
stage = Path(sys.argv[2])
env = os.environ.copy()
for name in ("DYLD_LIBRARY_PATH", "DYLD_FRAMEWORK_PATH"):
    env.pop(name, None)
# The checks start the app on data folders of their own, never on the builder's.
home = stage / "home"
home.mkdir(parents=True, exist_ok=True)
env["HOME"] = str(home)
# No update check from a packaging run.
env["GLANTINE_NO_UPDATER"] = "1"

cli = subprocess.run([str(app / "Contents/MacOS/glantine-cli")],
                     capture_output=True, text=True, timeout=30, env=env)
output = cli.stdout + cli.stderr
if cli.returncode != 1 or "No ROM specified" not in output:
    raise SystemExit(f"CLI startup check failed ({cli.returncode}):\n{output}")

# The GUI's startup driver check on its own: it must load the bundled KosmicKrisp. A probe that
# does not finish in time counts as a failure (subprocess.run kills it).
try:
    probe = subprocess.run([str(app / "Contents/MacOS/glantine")], capture_output=True,
                           text=True, timeout=60, env={**env, "YUZU_DO_STARTUP_CHECKS": "ON"})
except subprocess.TimeoutExpired as timeout:
    partial = timeout.stderr or b""
    if isinstance(partial, bytes):
        partial = partial.decode(errors="replace")
    raise SystemExit(f"Graphics driver check did not finish:\n{partial}")
if (probe.returncode != 0 or "Graphics driver KosmicKrisp" not in probe.stderr
        or "is not KosmicKrisp" in probe.stderr):
    raise SystemExit(f"Graphics driver check failed ({probe.returncode}):\n{probe.stderr}")

with (stage / "gui-startup.log").open("w+") as log:
    gui = subprocess.Popen([str(app / "Contents/MacOS/glantine")],
                           stdout=log, stderr=subprocess.STDOUT, env=env)
    try:
        gui.wait(timeout=10)
        log.seek(0)
        raise SystemExit(f"GUI exited during startup ({gui.returncode}):\n{log.read()}")
    except subprocess.TimeoutExpired:
        pass
    finally:
        gui.terminate()
        try:
            gui.wait(timeout=5)
        except subprocess.TimeoutExpired:
            gui.kill()
            gui.wait()

print("Packaged GUI, CLI and graphics driver checks passed")
PY
