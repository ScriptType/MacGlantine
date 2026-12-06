#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright 2026 MacGlantine contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Make every bundled Homebrew library run on the app's minimum macOS.

Homebrew installs the bottle built for the macOS of the build machine, often for a newer point
release than the app's minimum. Every Mach-O in Contents/Frameworks whose minimum is above
--min-os is replaced by the same file from the formula's bottle for an older macOS, fetched from
Homebrew's bottle store (ghcr.io) into --cache, and its install names are pointed into the bundle
again. The app's own executables and the KosmicKrisp driver are not touched: they are built for
the minimum.

usage: min_os_bottles.py APP --min-os 27.0 --cache DIR [--bottle-tag TAG]
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import urllib.request

# Bottle tags to try for a minimum macOS, oldest acceptable last.
TAGS = {26: ['arm64_tahoe'], 27: ['arm64_golden_gate', 'arm64_tahoe']}
SYSTEM = ('/System/Library/', '/usr/lib/')
BREW = Path('/opt/homebrew')

parser = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument('app')
parser.add_argument('--min-os', required=True)
parser.add_argument('--cache', required=True)
parser.add_argument('--bottle-tag')
args = parser.parse_args()
frameworks = Path(args.app).resolve() / 'Contents/Frameworks'
cache = Path(args.cache)


def version(text):  # '27' == '27.0' == '27.0.0'
    parts = tuple(int(x) for x in text.split('.'))
    return parts + (0,) * (3 - len(parts))


MIN = version(args.min_os)
tags = [args.bottle_tag] if args.bottle_tag else TAGS.get(MIN[0], [])


def run(*cmd):
    result = subprocess.run([str(c) for c in cmd], capture_output=True, text=True)
    if result.returncode:
        sys.exit(f'failed: {" ".join(map(str, cmd))}\n{result.stderr}')
    return result.stdout


def is_macho(path):
    with open(path, 'rb') as f:
        return f.read(4) in (b'\xcf\xfa\xed\xfe', b'\xca\xfe\xba\xbe')


def min_os(path):
    found = re.findall(r'minos (\S+)', run('otool', '-l', path))
    return max(map(version, found), default=(0, 0, 0))


def load_commands(path):
    text = run('otool', '-l', path)
    deps = re.findall(
        r'cmd LC_(?:LOAD|LOAD_WEAK|REEXPORT|LAZY_LOAD|LOAD_UPWARD)_DYLIB\n.*\n\s+name (.*) \(offset',
        text)
    rpaths = re.findall(r'cmd LC_RPATH\n.*\n\s+path (.*) \(offset', text)
    return deps, rpaths


def keg_file(name):
    """(formula, version, path inside the keg) of a bundled library, by the installed Homebrew."""
    for candidate in [BREW / 'lib' / name, *(BREW / 'opt').glob(f'*/lib/{name}')]:
        real = Path(os.path.realpath(candidate))
        match = re.match(rf'{BREW}/Cellar/([^/]+)/([^/]+)/(.+)$', str(real))
        if real.is_file() and match:
            return match.groups()
    return None


bottles = {}
sources = {}  # formula -> address of the source of the bottle's version


def bottle(formula, tag):
    """(version, archive) of the formula's bottle for the tag, downloaded once; None if none."""
    if (formula, tag) not in bottles:
        with urllib.request.urlopen(f'https://formulae.brew.sh/api/formula/{formula}.json',
                                    timeout=60) as response:
            info = json.load(response)
        entry = info['bottle']['stable']['files'].get(tag)
        if entry is None:
            bottles[formula, tag] = None
            return None
        revision = info.get('revision', 0)
        ver = info['versions']['stable'] + (f'_{revision}' if revision else '')
        sources[formula] = (info.get('urls', {}).get('stable') or {}).get('url', '')
        archive = cache / f'{formula}--{ver}.{tag}.bottle.tar.gz'
        if not archive.is_file() or \
                hashlib.sha256(archive.read_bytes()).hexdigest() != entry['sha256']:
            print(f'  fetch {formula} {ver} {tag}')
            cache.mkdir(parents=True, exist_ok=True)
            # The bottle store takes anonymous requests with this token.
            request = urllib.request.Request(entry['url'],
                                             headers={'Authorization': 'Bearer QQ=='})
            part = archive.with_name(archive.name + '.part')
            with urllib.request.urlopen(request, timeout=600) as response, \
                    open(part, 'wb') as out:
                shutil.copyfileobj(response, out, 1 << 20)
            if hashlib.sha256(part.read_bytes()).hexdigest() != entry['sha256']:
                sys.exit(f'{part}: checksum differs from Homebrew\'s')
            os.replace(part, archive)
        bottles[formula, tag] = (ver, archive)
    return bottles[formula, tag]


def from_bottle(formula, tag, keg_path, dest):
    """Write the bottle's file over dest: by the bundled name first (a newer bottle version keeps
    the soname), else by the path in the installed keg. Returns the bottle's version or None."""
    found = bottle(formula, tag)
    if found is None:
        return None
    ver, archive = found
    folder = Path(keg_path).parent
    with tarfile.open(archive) as tar:
        members = {m.name: m for m in tar.getmembers()}
        for name in (f'{formula}/{ver}/{folder}/{dest.name}', f'{formula}/{ver}/{keg_path}'):
            if name in members:
                break
        else:
            print(f'  {keg_path} ({dest.name}) is not in {archive.name}')
            return None
        member = members[name]
        while member.issym():
            name = os.path.normpath(str(Path(name).parent / member.linkname))
            member = members[name]
        data = tar.extractfile(member).read()
    os.chmod(dest, 0o755)
    dest.write_bytes(data)
    return ver


def point_into_bundle(path):
    """A bottle's file names its libraries by Homebrew's placeholders: point them at the bundle."""
    deps, rpaths = load_commands(path)
    changes = ['-id', f'@rpath/{path.name}']
    for dep in deps:
        if dep.startswith(SYSTEM):
            continue
        bundled = frameworks / Path(dep).name
        if not bundled.is_file():
            sys.exit(f'{path.name}: its bottle needs {dep}, which is not in the bundle')
        changes += ['-change', dep, f'@loader_path/{bundled.name}']
    for rpath in rpaths:
        if not rpath.startswith(('@loader_path', '@executable_path')):
            changes += ['-delete_rpath', rpath]
    subprocess.run(['install_name_tool', *changes, str(path)], check=True,
                   stderr=subprocess.DEVNULL)


replaced, other_version, record = [], [], {}
for lib in sorted(frameworks.iterdir()):
    if not lib.is_file() or lib.is_symlink() or not is_macho(lib) or \
            lib.name == 'libvulkan_kosmickrisp.dylib' or min_os(lib) <= MIN:
        continue
    origin = keg_file(lib.name)
    if origin is None:
        sys.exit(f'{lib.name}: built for macOS {".".join(map(str, min_os(lib)))} and not from '
                 'Homebrew: no bottle to replace it from')
    if not tags:
        sys.exit(f'no Homebrew bottle tag known for macOS {args.min_os}: pass --bottle-tag')
    formula, installed, keg_path = origin
    for tag in tags:
        ver = from_bottle(formula, tag, keg_path, lib)
        if ver and min_os(lib) <= MIN:
            break
    else:
        sys.exit(f'{lib.name}: no {" / ".join(tags)} bottle of {formula} runs on macOS '
                 f'{args.min_os}')
    point_into_bundle(lib)
    replaced.append(f'{formula}:{lib.name}@{tag}')
    record[formula] = {'version': ver, 'tag': tag, 'source': sources.get(formula, '')}
    if ver != installed:
        other_version.append(f'{formula} {installed} -> {ver}')

# For the licence notices: which version of a formula the bundle really holds.
cache.mkdir(parents=True, exist_ok=True)
(cache / 'replaced.json').write_text(json.dumps(record, indent=2) + '\n')
if replaced:
    print(f'replaced {len(replaced)} libraries from bottles: {" ".join(replaced)}')
else:
    print(f'every bundled library runs on macOS {args.min_os}: nothing replaced')
if other_version:
    print('bottle version differs from the installed one (same library name): ' +
          ', '.join(sorted(set(other_version))))
