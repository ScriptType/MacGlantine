#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright 2026 MacGlantine contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Collect the licences of everything a build contains.

  licenses.py --build-dir BUILD
        writes THIRD_PARTY_NOTICES.txt in the source tree: what a build compiles in (the packages
        CPM fetched, the vendored code in externals/, the Homebrew packages it was configured with).
  licenses.py --build-dir BUILD --app APP [--kk-dir DIR] [--bottles FILE]
        writes APP/Contents/Resources/Licenses: one folder per component with its licence files,
        and THIRD_PARTY_NOTICES.txt, which also lists every bundled library with the address of
        its source.

A component's licence is named as Homebrew declares it, or as its licence files read (a few
well-known texts are recognised); the files themselves are what counts.
"""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import sys

SOURCE = Path(__file__).resolve().parents[2]
BREW = Path('/opt/homebrew')
LICENCE_FILE = re.compile(r'^(LICEN[CS]E|COPYING|COPYRIGHT|NOTICE|UNLICENSE|AUTHORS|PATENTS)',
                          re.I)

parser = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument('--build-dir', required=True)
parser.add_argument('--app')
parser.add_argument('--kk-dir', help='the KosmicKrisp build that is bundled (BUILD_INFO.json)')
parser.add_argument('--bottles', help='replaced.json written by min_os_bottles.py')
args = parser.parse_args()
build = Path(args.build_dir).resolve()
cache_text = (build / 'CMakeCache.txt').read_text()


def cache_value(name):
    match = re.search(rf'^{re.escape(name)}:[A-Z]+=(.*)$', cache_text, re.M)
    return match.group(1) if match else ''


def detect(text):
    """The SPDX name of a well-known licence text, or ''."""
    flat = ' '.join(text.split())
    if 'GNU AFFERO GENERAL PUBLIC LICENSE' in flat:
        return 'AGPL-3.0'
    if 'GNU LESSER GENERAL PUBLIC LICENSE' in flat:
        return 'LGPL-2.1' if 'Version 2.1' in flat else 'LGPL-3.0'
    if 'GNU GENERAL PUBLIC LICENSE' in flat:
        return 'GPL-2.0' if 'Version 2, June 1991' in flat else 'GPL-3.0'
    if 'Apache License' in flat and 'Version 2.0' in flat:
        return 'Apache-2.0'
    if 'Mozilla Public License Version 2.0' in flat:
        return 'MPL-2.0'
    if 'Boost Software License' in flat:
        return 'BSL-1.0'
    if 'Permission is hereby granted, free of charge' in flat:
        return 'MIT'
    if 'Permission to use, copy, modify, and/or distribute this software' in flat or \
            'Permission to use, copy, modify, and distribute this software' in flat:
        return 'ISC' if 'copyright notice' in flat else '0BSD'
    if 'Redistribution and use in source and binary forms' in flat:
        return 'BSD-3-Clause' if 'Neither the name' in flat or 'may not be used to endorse' in flat \
            else 'BSD-2-Clause'
    if 'altered source versions must be plainly marked' in flat.lower():
        return 'Zlib'
    if 'This is free and unencumbered software released into the public domain' in flat:
        return 'Unlicense'
    return ''


def licence_files(folder):
    """The licence files at the top of a folder, then those of its licences folder."""
    found = [p for p in sorted(folder.iterdir()) if p.is_file() and LICENCE_FILE.match(p.name)]
    for sub in sorted(folder.iterdir()):
        if sub.is_dir() and sub.name.lower() in ('licenses', 'license', 'licences'):
            found += [p for p in sorted(sub.iterdir()) if p.is_file()]
    return found


def detected(files):
    """What the licence files at the top of the folder read as (a licences folder may also hold
    the licences of tools and tests, so it only counts when there is nothing else)."""
    top = [p for p in files if LICENCE_FILE.match(p.name)]
    for group in (top, [p for p in files if p not in top]):
        names = []
        for path in group:
            name = detect(path.read_text(errors='replace'))
            if name and name not in names:
                names.append(name)
        if names:
            return ', '.join(names)
    return ''


def vendored_sources(folder):
    """The files of a folder in externals/ that are code, not build glue."""
    return [p for p in folder.rglob('*') if p.is_file() and p.name != 'CMakeLists.txt'
            and p.suffix not in ('.cmake', '.md', '.in', '.txt', '.patch')]


def declared(folder):
    """The licences the files of a vendored folder name: SPDX headers and .reuse/dep5."""
    names = set()
    for path in vendored_sources(folder):
        head = path.read_text(errors='replace')[:2000]
        names.update(m.strip() for m in re.findall(r'SPDX-License-Identifier:\s*([^\n*]+)', head))
    rel = folder.relative_to(SOURCE).as_posix() + '/'
    for stanza in (SOURCE / '.reuse/dep5').read_text().split('\n\n'):
        files = re.search(r'^Files:((?:.*\n?)+?)(?=^\S)', stanza + '\nEnd:', re.M)
        licence = re.search(r'^License:\s*(.+)$', stanza, re.M)
        if files and licence and any(f.startswith(rel) for f in files.group(1).split()):
            names.add(licence.group(1).strip())
    return ' AND '.join(sorted(names))


# What a name alone does not say.
NOTES = {
    'zbic': 'only src/zstd.c and zstd.h are used: Zstandard, which its authors license as '
            'BSD-3-Clause OR GPL-2.0-only (taken under the BSD licence; its text is with zstd)',
    'Catch2': 'the unit tests only, not in the app',
    'gamemode': 'not compiled on macOS',
}


class Component:
    def __init__(self, name, version='', licence='', source='', files=(), note=''):
        self.name, self.version, self.licence = name, version, licence
        self.source, self.files, self.note = source, list(files), note


# --- packages CPM fetched for this build ---------------------------------------------------------
manifest = {}
for path in [SOURCE / 'cpmfile.json', *sorted(SOURCE.glob('*/cpmfile.json')),
             *sorted(SOURCE.glob('src/*/cpmfile.json'))]:
    for key, entry in json.loads(path.read_text()).items():
        for name in (key, entry.get('package', '')):
            manifest.setdefault(re.sub(r'[^a-z0-9]', '', name.lower()), entry)
fetched = []
for name, folder in re.findall(r'^CPM_PACKAGE_([^:]+)_SOURCE_DIR:INTERNAL=(.+)$', cache_text, re.M):
    folder = Path(folder)
    if not folder.is_dir():
        continue
    entry = manifest.get(re.sub(r'[^a-z0-9]', '', name.lower()), {})
    host = entry.get('git_host', 'github.com')
    files = licence_files(folder)
    fetched.append(Component(name, folder.name, detected(files),
                             f'https://{host}/{entry["repo"]}' if 'repo' in entry else '', files,
                             NOTES.get(name, '')))

# --- vendored code -------------------------------------------------------------------------------
vendored = []
for folder in sorted((SOURCE / 'externals').iterdir()):
    # Not the folders that only hold build glue.
    if folder.is_dir() and folder.name != 'cmake-modules' and vendored_sources(folder):
        files = licence_files(folder)
        vendored.append(Component(folder.name, '', declared(folder) or detected(files), '', files,
                                  '' if files else 'its licence is named in its files or in '
                                  '.reuse/dep5; the texts are in LICENSES/'))


# --- Homebrew packages ---------------------------------------------------------------------------
def keg_of(path):
    match = re.match(rf'{BREW}/Cellar/([^/]+)/([^/]+)', os.path.realpath(path))
    return (match.group(1), match.group(2)) if match else None


def keg_component(formula, version, bundled=()):
    keg = BREW / 'Cellar' / formula / version
    licence = source = ''
    sbom = keg / 'sbom.spdx.json'
    if sbom.is_file():
        for package in json.loads(sbom.read_text()).get('packages', []):
            if package.get('SPDXID', '').endswith(f'Archive-{formula}-src'):
                licence = package.get('licenseConcluded', '')
                source = package.get('downloadLocation', '')
    files = licence_files(keg)
    if licence in ('', 'NOASSERTION'):
        licence = detected(files)
    note = 'bundled: ' + ', '.join(sorted(bundled)) if bundled else ''
    return Component(formula, version, licence, '' if source == 'NOASSERTION' else source, files,
                     note)


kegs = {}
for value in re.findall(rf'^[^:#/]+:[A-Z]+=({BREW}/[^;\n]+)$', cache_text, re.M):
    if '/bin/' not in value and (keg := keg_of(value)):  # not the build tools
        kegs.setdefault(keg, set())
replaced = {}
if args.app:
    frameworks = Path(args.app).resolve() / 'Contents/Frameworks'
    if args.bottles and Path(args.bottles).is_file():
        replaced = json.loads(Path(args.bottles).read_text())
    for lib in sorted(frameworks.glob('*.dylib')):
        for candidate in [BREW / 'lib' / lib.name, *(BREW / 'opt').glob(f'*/lib/{lib.name}')]:
            if candidate.exists() and (keg := keg_of(candidate)):
                kegs.setdefault(keg, set()).add(lib.name)
                break
homebrew = []
for (formula, version), libs in sorted(kegs.items()):
    component = keg_component(formula, version, libs)
    if formula in replaced:  # the bundled file is the bottle of another version
        component.version = replaced[formula]['version']
        component.source = replaced[formula].get('source') or component.source
    if not args.app:  # the source tree's list names no version of the build machine
        component.version = component.source = ''
    homebrew.append(component)

# --- the driver ----------------------------------------------------------------------------------
driver = None
if args.app:
    files = []
    for folder in (Path(args.kk_dir) if args.kk_dir else None, SOURCE / 'kosmickrisp'):
        if folder and folder.is_dir():
            files = licence_files(folder)
            if files:
                break
    info = {}
    if args.kk_dir and (Path(args.kk_dir) / 'BUILD_INFO.json').is_file():
        info = json.loads((Path(args.kk_dir) / 'BUILD_INFO.json').read_text())
    driver = Component('KosmicKrisp (Mesa)', info.get('mesa_sha', '')[:12], detected(files) or 'MIT',
                       info.get('mesa_repo', 'https://gitlab.freedesktop.org/mesa/mesa.git'), files,
                       'bundled: libvulkan_kosmickrisp.dylib; Mesa with the changes in kosmickrisp/')
    if not files:
        print('warning: no licence files for KosmicKrisp (none in --kk-dir or kosmickrisp/)',
              file=sys.stderr)

# --- output --------------------------------------------------------------------------------------
source_url = cache_value('GLANTINE_SOURCE_URL')


def section(title, components, where):
    lines = [title, '=' * len(title), '']
    for c in components:
        lines.append(c.name + (f' {c.version}' if c.version else ''))
        lines.append(f'    licence: {c.licence or "see its licence files"}')
        if c.source:
            lines.append(f'    source:  {c.source}')
        if c.files and where:
            lines.append(f'    texts:   {where(c)}')
        if c.note:
            lines.append(f'    {c.note}')
        lines.append('')
    return lines


def folder_name(component):
    return re.sub(r'[^A-Za-z0-9._+-]', '_', component.name)


head = ['MacGlantine: third-party notices', '',
        'MacGlantine is free software under the GNU General Public License, version 3 or (at your',
        'option) any later version; see LICENSE.txt. It is a fork of Lichii (formerly Eglantine) by',
        'zortos293, which descends from Eden and yuzu.']
if source_url:
    head += ['', f'Source code: {source_url}']
if args.app:
    out = Path(args.app).resolve() / 'Contents/Resources/Licenses'
    shutil.rmtree(out, ignore_errors=True)
    (out / 'MacGlantine').mkdir(parents=True)
    shutil.copy2(SOURCE / 'LICENSE.txt', out / 'MacGlantine/LICENSE.txt')
    shutil.copytree(SOURCE / 'LICENSES', out / 'MacGlantine/LICENSES')
    shutil.copy2(SOURCE / '.reuse/dep5', out / 'MacGlantine/dep5')
    everything = homebrew + ([driver] if driver else []) + fetched + vendored
    for c in everything:
        for path in c.files:
            target = out / folder_name(c) / path.name
            target.parent.mkdir(exist_ok=True)
            shutil.copyfile(path, target)
    head += ['', 'This package contains the libraries below, unchanged, as Homebrew builds them',
             '(https://brew.sh); the source of each is at the address given. The source of the',
             'exact MacGlantine version, with everything needed to build this package, is at the',
             'address above under the tag of the version. Each component\'s licence texts are in',
             'the folder named after it, next to this file.', '']
    text = head + section('Homebrew packages and the driver',
                          homebrew + ([driver] if driver else []),
                          lambda c: folder_name(c) + '/')
    text += section('Compiled into the app (fetched by the build)', fetched,
                    lambda c: folder_name(c) + '/')
    text += section('Compiled into the app (in the source tree)', vendored,
                    lambda c: folder_name(c) + '/')
    (out / 'THIRD_PARTY_NOTICES.txt').write_text('\n'.join(text))
    print(f'licences: {len(everything)} components in {out}')
else:
    head += ['', 'What a macOS build of this tree compiles in. A packaged app carries the licence',
             'texts of all of it, and of the libraries bundled with it, in',
             'Contents/Resources/Licenses. Written by tools/macos/licenses.py.', '']
    text = head + section('Fetched by the build (CPM, see cpmfile.json)', fetched,
                          lambda c: ', '.join(dict.fromkeys(p.name for p in c.files)) +
                          ' in its sources')
    text += section('In the source tree (externals/)', vendored,
                    lambda c: 'externals/' + c.name + '/')
    text += section('Homebrew packages the build uses', homebrew, None)
    (SOURCE / 'THIRD_PARTY_NOTICES.txt').write_text('\n'.join(text))
    print(f'wrote {SOURCE / "THIRD_PARTY_NOTICES.txt"}')
