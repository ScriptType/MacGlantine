#!/bin/zsh
# SPDX-FileCopyrightText: 2026 MacGlantine contributors
# SPDX-License-Identifier: GPL-3.0-or-later
#
# mkcold.zsh SRC_APP DEST_APP: makes DEST_APP, a copy of SRC_APP with its own never-used bundle identifier
# (<original id>.bench-<epoch>), and prints its path. macOS keeps compiled Metal shaders per bundle identifier in
# $(getconf DARWIN_USER_CACHE_DIR)/<bundle id>/com.apple.metal, so a new identifier starts with an empty OS shader
# cache: a truly cold first run, without deleting anything of yours. The warm run reuses the same copy.
# The copy is re-signed ad hoc with identifier, entitlements and flags kept (both apps need the hypervisor entitlement
# on their command-line frontend: glantine-cli, or eden-cli in Lichii and older builds). APFS volumes make the copy a clone (cp -c), so it costs almost no space.
setopt err_return
SRC=${1:A}; DST=${2:A}
[[ -d $SRC/Contents/MacOS && -n $DST && ! -e $DST ]] || { print -u2 "usage: mkcold.zsh SRC_APP NEW_DEST_APP"; return 1; }
mkdir -p ${DST:h}; cp -cR $SRC $DST
OLD=$(/usr/libexec/PlistBuddy -c 'Print :CFBundleIdentifier' $DST/Contents/Info.plist)
BID=$OLD.bench-$(date +%s)
/usr/libexec/PlistBuddy -c "Set :CFBundleIdentifier $BID" $DST/Contents/Info.plist
codesign --force -s - --preserve-metadata=identifier,entitlements,flags $DST 2>/dev/null
codesign --verify --strict $DST
CLI=$DST/Contents/MacOS/glantine-cli; [[ -x $CLI ]] || CLI=$DST/Contents/MacOS/eden-cli
codesign -d --entitlements - $CLI 2>&1 | /usr/bin/grep -q com.apple.security.hypervisor ||
  { print -u2 "mkcold: ${CLI:t} lost its hypervisor entitlement"; return 1; }
[[ -e $(getconf DARWIN_USER_CACHE_DIR)/$BID ]] && { print -u2 "mkcold: OS cache dir for $BID already exists"; return 1; }
print -u2 "mkcold: bundle id $BID"
print -r -- $DST
