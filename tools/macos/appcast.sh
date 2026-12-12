#!/bin/sh
# SPDX-FileCopyrightText: Copyright 2026 MacGlantine contributors
# SPDX-License-Identifier: GPL-3.0-or-later

# usage: SPARKLE_BIN=DIR sh tools/macos/appcast.sh ZIP NOTES OUT (--account NAME | --ed-key-file FILE)
# The update feed of an official release (a package with SPARKLE_FEED_URL, see package.sh):
# OUT/appcast.xml with exactly one item, ZIP, with NOTES (.md, .html or .txt) embedded. The
# enclosure and the feed are signed with the release key: the Keychain account NAME (macOS asks to
# allow the access), or a key file (tests only). That key must be the app's SUPublicEDKey (checked
# before signing), and the enclosure's signature is verified against SUPublicEDKey afterwards. No
# delta updates. ZIP itself is not changed.
# Environment:
#   SPARKLE_BIN           the folder with Sparkle's generate_appcast (bin/ of the Sparkle release)
#   DOWNLOAD_URL_PREFIX   where ZIP is downloaded from (default: the release's tag,
#                         https://github.com/ScriptType/MacGlantine/releases/download/v<version>/)
#   RELEASE_LINK          the page for people who cannot update in the app
#                         (default: https://github.com/ScriptType/MacGlantine/releases)

set -eu

usage="usage: SPARKLE_BIN=DIR sh tools/macos/appcast.sh ZIP NOTES OUT (--account NAME | --ed-key-file FILE)"
[ $# -eq 5 ] || { echo "$usage" >&2; exit 2; }
zip=$1
notes=$2
out=$3
case $4 in
    --account | --ed-key-file) key_option=$4; key_value=$5 ;;
    *) echo "$usage" >&2; exit 2 ;;
esac
tool="${SPARKLE_BIN:?SPARKLE_BIN must name the folder with generate_appcast}/generate_appcast"
test -x "$tool" || { echo "missing $tool" >&2; exit 1; }
test -s "$zip" || { echo "missing $zip" >&2; exit 1; }
test -s "$notes" || { echo "missing $notes" >&2; exit 1; }
case $notes in
    *.md | *.html | *.txt) ;;
    *) echo "NOTES must be .md, .html or .txt" >&2; exit 1 ;;
esac
mkdir -p "$out"

plist=$(unzip -Z1 "$zip" | grep -E '^[^/]+\.app/Contents/Info\.plist$' | head -n 1)
test -n "$plist" || { echo "$zip holds no app" >&2; exit 1; }
version=$(unzip -p "$zip" "$plist" | plutil -extract CFBundleVersion raw -o - -)
app_key=$(unzip -p "$zip" "$plist" | plutil -extract SUPublicEDKey raw -o - -) || {
    echo "the app in $zip has no SUPublicEDKey (not packaged with SPARKLE_FEED_URL)" >&2; exit 1; }
# The signing key is the app's key.
if [ "$key_option" = --account ]; then
    sign_key=$("$SPARKLE_BIN/generate_keys" --account "$key_value" -p)
else
    sign_key=$(python3 "$(dirname -- "$0")/sparkle_ed25519.py" public "$key_value")
fi
test "$sign_key" = "$app_key" || {
    echo "the signing key ($sign_key) is not the app's SUPublicEDKey ($app_key)" >&2; exit 1; }
prefix=${DOWNLOAD_URL_PREFIX:-https://github.com/ScriptType/MacGlantine/releases/download/v$version/}
link=${RELEASE_LINK:-https://github.com/ScriptType/MacGlantine/releases}

# generate_appcast reads every archive of its folder, and an appcast.xml there (writing next to
# them): a fresh folder with only this zip and its notes.
work=$(mktemp -d "${TMPDIR:-/tmp}/glantine-appcast.XXXXXX")
trap 'rm -rf "$work"' EXIT HUP INT TERM
name=$(basename "$zip")
before=$(shasum -a 256 "$zip" | cut -d' ' -f1)
cp "$zip" "$work/$name"
cp "$notes" "$work/${name%.zip}.${notes##*.}"
"$tool" "$key_option" "$key_value" --download-url-prefix "$prefix" --link "$link" \
    --embed-release-notes --maximum-deltas 0 -o "$work/appcast.xml" "$work"
test "$(shasum -a 256 "$zip" | cut -d' ' -f1)" = "$before"
test "$(shasum -a 256 "$work/$name" | cut -d' ' -f1)" = "$before" || {
    echo "generate_appcast changed the archive" >&2; exit 1; }

# The feed holds exactly this release, signed, for the app's minimum macOS, without deltas, and
# the enclosure's signature holds for the app's key.
unzip -p "$zip" "$plist" > "$work/Info.plist"
python3 - "$work/appcast.xml" "$work/Info.plist" "$prefix$name" "$(wc -c < "$zip" | tr -d ' ')" \
    "$zip" "$(dirname -- "$0")" <<'PY'
import base64
import plistlib
import sys
import xml.etree.ElementTree as ET

feed, info, url, length = sys.argv[1], plistlib.load(open(sys.argv[2], 'rb')), sys.argv[3], sys.argv[4]
zip_path = sys.argv[5]
sys.dont_write_bytecode = True  # nothing written into the source tree
sys.path.insert(0, sys.argv[6])
import sparkle_ed25519
S = '{http://www.andymatuschak.org/xml-namespaces/sparkle}'
text = open(feed, encoding='utf-8').read()
items = ET.parse(feed).getroot().findall('./channel/item')
problems = []
if len(items) != 1:
    problems.append(f'{len(items)} items, not 1')
for item in items[:1]:
    enclosure = item.find('enclosure')
    found = {
        'version': (item.findtext(S + 'version'), info['CFBundleVersion']),
        'shortVersionString': (item.findtext(S + 'shortVersionString'),
                               info['CFBundleShortVersionString']),
        'minimumSystemVersion': (item.findtext(S + 'minimumSystemVersion'),
                                 info['LSMinimumSystemVersion']),
        'enclosure url': (enclosure.get('url') if enclosure is not None else None, url),
        'enclosure length': (enclosure.get('length') if enclosure is not None else None, length),
    }
    problems += [f'{key} {got!r} != {want!r}' for key, (got, want) in found.items() if got != want]
    if enclosure is None or not enclosure.get(S + 'edSignature'):
        problems.append('no edSignature on the enclosure')
    elif not sparkle_ed25519.verify(base64.b64decode(info['SUPublicEDKey']), zip_path,
                                    base64.b64decode(enclosure.get(S + 'edSignature'))):
        problems.append("the enclosure's edSignature does not verify with SUPublicEDKey")
    if item.find(S + 'deltas') is not None:
        problems.append('delta updates')
if '<!-- sparkle-signatures:' not in text or 'edSignature: ' not in text.split('<!-- sparkle-signatures:')[-1]:
    problems.append('the feed is not signed')
if problems:
    sys.exit('appcast check failed: ' + '; '.join(problems))
print(f'appcast: version {info["CFBundleVersion"]}, {url}, signed')
PY
cp "$work/appcast.xml" "$out/appcast.xml"
echo "wrote $out/appcast.xml"
