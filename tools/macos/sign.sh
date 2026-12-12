#!/bin/sh
# SPDX-FileCopyrightText: Copyright 2026 MacGlantine contributors
# SPDX-License-Identifier: GPL-3.0-or-later

# usage: sh tools/macos/sign.sh APP
# Ad-hoc signs a MacGlantine .app from the inside out and checks the result. No Developer ID, no
# hardened runtime, no notarization: a downloaded copy needs Gatekeeper's "Open Anyway" once.
# The app and the command-line frontend carry the hypervisor entitlement (the CPU backend runs
# on Hypervisor.framework); every other piece of code gets a plain ad-hoc signature. Sparkle
# (official builds) is signed as a unit: its helpers, then the framework, without hardened runtime.

set -eu

app=${1:?Usage: sign.sh APP}
source_dir=$(CDPATH='' cd -- "$(dirname -- "$0")/../.." && pwd)
entitlements="$source_dir/src/yuzu/hypervisor.entitlements"
bundle_id=$(/usr/libexec/PlistBuddy -c 'Print :CFBundleIdentifier' "$app/Contents/Info.plist")
main="$app/Contents/MacOS/$(/usr/libexec/PlistBuddy -c 'Print :CFBundleExecutable' \
    "$app/Contents/Info.plist")"
cli="$app/Contents/MacOS/glantine-cli"

# Extended attributes (quarantine, Finder info) make codesign refuse a bundle.
xattr -cr "$app"

# Inside out: the deepest code first, so each outer signature seals finished inner ones.
list=$(mktemp "${TMPDIR:-/tmp}/glantine-sign.XXXXXX")
trap 'rm -f "$list"' EXIT HUP INT TERM
find "$app/Contents" -type f | awk -F/ '{print NF "\t" $0}' | sort -rn | cut -f2- > "$list"
signed=0
while IFS= read -r binary; do
    case $binary in */Sparkle.framework/*) continue ;; esac
    if [ "$binary" = "$main" ] || [ "$binary" = "$cli" ] || \
            ! file -b "$binary" | grep -q 'Mach-O'; then
        continue
    fi
    codesign --force --sign - --timestamp=none "$binary"
    signed=$((signed + 1))
done < "$list"
sparkle="$app/Contents/Frameworks/Sparkle.framework"
if [ -d "$sparkle" ]; then
    for piece in "$sparkle/Versions/B/Autoupdate" "$sparkle/Versions/B/Updater.app" "$sparkle"; do
        codesign --force --sign - --timestamp=none "$piece"
        signed=$((signed + 1))
    done
    for piece in "$sparkle/Versions/B/Autoupdate" "$sparkle/Versions/B/Updater.app" "$sparkle"; do
        if codesign --display --verbose=2 "$piece" 2>&1 | grep -q '^CodeDirectory.*flags=.*runtime'; then
            echo "hardened runtime left on $piece" >&2
            exit 1
        fi
    done
fi
if [ -e "$cli" ]; then
    codesign --force --sign - --timestamp=none --identifier "$bundle_id.cli" \
        --entitlements "$entitlements" "$cli"
    signed=$((signed + 1))
fi
codesign --force --sign - --timestamp=none --identifier "$bundle_id" \
    --entitlements "$entitlements" "$app"
signed=$((signed + 1))

# Checks: the seal holds, every Mach-O is signed ad-hoc (no certificate authority), both
# executables carry the hypervisor entitlement.
codesign --verify --deep --strict "$app"
find "$app/Contents" -type f | while IFS= read -r binary; do
    file -b "$binary" | grep -q 'Mach-O' || continue
    details=$(codesign --display --verbose=2 "$binary" 2>&1) || {
        echo "unsigned: $binary" >&2
        exit 1
    }
    case "$details" in
        *Authority=*) echo "not ad-hoc: $binary" >&2; exit 1 ;;
        *Signature=adhoc*) ;;
        *) echo "no ad-hoc signature: $binary" >&2; exit 1 ;;
    esac
done
for executable in "$main" "$cli"; do
    [ -e "$executable" ] || continue
    codesign --display --entitlements - --xml "$executable" 2>/dev/null |
        grep -q '<key>com.apple.security.hypervisor</key><true/>' || {
        echo "$executable lacks com.apple.security.hypervisor" >&2
        exit 1
    }
done
# Gatekeeper rejects an ad-hoc signed app: expected, the user approves it once.
if spctl --assess --type execute "$app" 2>/dev/null; then
    gatekeeper="accepted"
else
    gatekeeper="rejected (expected for ad-hoc)"
fi
echo "signed $signed pieces of code ad-hoc ($bundle_id); Gatekeeper: $gatekeeper"
