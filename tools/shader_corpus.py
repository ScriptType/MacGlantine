#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
# SPDX-License-Identifier: GPL-3.0-or-later
"""Offline shader corpus: run the shader recompiler over every guest shader we have.

  shader_corpus.py build [--src WORKTREE]            build glantine-shader-corpus for a tree
  shader_corpus.py run [--src WORKTREE] [--spirv] [--kk] -o RUN.json [inputs...]
  shader_corpus.py summary RUN.json                  per-game table and top rejection reasons
  shader_corpus.py diff A.json B.json [--game GAME]  shaders whose result or SPIR-V changed;
                                                     new storage warnings count as regressions,
                                                     --storage lists tracking changes
  shader_corpus.py check [--game GAME] [--src WT]    run this tree, diff against the baseline;
                                                     exit 1 when a shader regressed
  shader_corpus.py logs [LOG...]                     rejections the emulator logged at runtime

The work folder (SHADER_CORPUS_DIR, default: the folder that holds this source tree) keeps the
baseline and the shader pairs (plans/), pipeline caches (cache/) and native dumps
(shader-dumps/<title id>/, EDEN_NX2_SHADER_DUMP=<that dir>). Inputs default to every pipeline
cache there, under ~/.cache/eden and ~/.local/share/eden, plus the native dumps.
--src builds the tool against another worktree's shader recompiler (a shadow source tree adds
the tool to it, the worktree is not modified).

Environment:
  SHADER_CORPUS_DIR    the work folder
  SHADER_CORPUS_HOLD   a file: builds wait while it exists (a measurement is running)
  CPM_SOURCE_CACHE     the CPM download cache the build uses
  KOSMICOMP            the kosmicomp binary for --kk (or --kosmicomp)
<work folder>/plans/shader-corpus-games.json may name games: {"<title id>": "<short name>"}.
"""

import argparse
import collections
import concurrent.futures
import datetime
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

TOOL_ROOT = Path(__file__).resolve().parents[1]   # the worktree holding src/shader_corpus
WORK = Path(os.environ.get('SHADER_CORPUS_DIR') or TOOL_ROOT.parent)
BASELINE = WORK / 'plans' / 'shader-corpus-baseline.json'
PAIRS = WORK / 'plans' / 'shader-corpus-pairs.txt'
GAMES_FILE = WORK / 'plans' / 'shader-corpus-games.json'
NATIVE_DUMPS = WORK / 'shader-dumps'
DEFAULT_INPUTS = [WORK / 'cache', Path.home() / '.cache/eden/shader',
                  Path.home() / '.local/share/eden/shader', NATIVE_DUMPS]

# Title id (16 lower-case hex digits) -> short name, for the tables and --game.
GAMES = ({title.lower(): name for title, name in json.loads(GAMES_FILE.read_text()).items()}
         if GAMES_FILE.exists() else {})


def game_of(title):
    return GAMES.get(title, title)


def log(message):
    print(message, file=sys.stderr, flush=True)


# ---------------------------------------------------------------------------------------------
# build

def wait_for_measurement():
    hold = os.environ.get('SHADER_CORPUS_HOLD')
    while hold and Path(hold).exists():
        log(f'{hold} exists: waiting before building')
        time.sleep(30)


def shadow_tree(src):
    """A source tree that is `src` plus src/shader_corpus from this worktree, made of symlinks."""
    shadow = TOOL_ROOT / 'build-corpus-shadow' / src.name
    (shadow / 'src').mkdir(parents=True, exist_ok=True)
    for entry in src.iterdir():
        if entry.name == 'src' or entry.name.startswith('build'):
            continue
        link = shadow / entry.name
        if not link.is_symlink():
            link.symlink_to(entry)
    for entry in (src / 'src').iterdir():
        if entry.name == 'CMakeLists.txt':
            continue
        link = shadow / 'src' / entry.name
        if not link.is_symlink():
            link.symlink_to(entry)
    corpus = shadow / 'src' / 'shader_corpus'
    if not corpus.is_symlink():
        corpus.symlink_to(TOOL_ROOT / 'src' / 'shader_corpus')
    text = (src / 'src' / 'CMakeLists.txt').read_text()
    if 'add_subdirectory(shader_corpus)' not in text:
        text = text.replace('add_subdirectory(shader_recompiler)\n',
                            'add_subdirectory(shader_recompiler)\nadd_subdirectory(shader_corpus)\n')
    target = shadow / 'src' / 'CMakeLists.txt'
    if not target.exists() or target.read_text() != text:
        target.write_text(text)
    return shadow


def build(src=None, build_dir=None, quiet=False):
    src = Path(src or TOOL_ROOT).resolve()
    if (src / 'src' / 'shader_corpus' / 'main.cpp').exists():
        source = src
        build_dir = Path(build_dir) if build_dir else src / 'build-corpus'
    else:
        source = shadow_tree(src)
        build_dir = Path(build_dir) if build_dir else TOOL_ROOT / 'build-corpus-shadow' / (src.name + '-build')
    wait_for_measurement()
    out = None if not quiet else subprocess.DEVNULL
    if not (build_dir / 'build.ninja').exists():
        flags = '-mcpu=apple-m1 -Wno-backend-plugin'
        cpm_cache = os.environ.get('CPM_SOURCE_CACHE')
        subprocess.run([
            'cmake', '-S', str(source), '-B', str(build_dir), '-G', 'Ninja',
            '-DCMAKE_BUILD_TYPE=Release', f'-DCMAKE_C_FLAGS={flags}', f'-DCMAKE_CXX_FLAGS={flags}',
            '-DCMAKE_OSX_DEPLOYMENT_TARGET=27.0', '-DCMAKE_PREFIX_PATH=/opt/homebrew',
            '-DVulkanHeaders_FORCE_BUNDLED=ON', '-DVulkanUtilityLibraries_FORCE_BUNDLED=ON',
            '-DENABLE_WERROR=OFF', '-DENABLE_UPDATE_CHECKER=OFF',
            '-DUSE_DISCORD_PRESENCE=OFF', '-DENABLE_QT=OFF', '-DYUZU_TESTS=OFF',
            *([f'-DCPM_SOURCE_CACHE={cpm_cache}'] if cpm_cache else [])], check=True, stdout=out)
    subprocess.run(['nice', '-n', '10', 'ninja', '-C', str(build_dir), 'glantine-shader-corpus'],
                   check=True, stdout=out)
    binary = build_dir / 'bin' / 'glantine-shader-corpus'
    if not binary.exists():
        sys.exit(f'build produced no {binary}')
    return binary, src


def git_describe(src):
    try:
        head = subprocess.run(['git', '-C', str(src), 'rev-parse', '--short', 'HEAD'],
                              capture_output=True, text=True).stdout.strip()
        branch = subprocess.run(['git', '-C', str(src), 'rev-parse', '--abbrev-ref', 'HEAD'],
                                capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(['git', '-C', str(src), 'status', '--porcelain', '--untracked-files=no',
                                '--', 'src'], capture_output=True, text=True).stdout.strip()
        return f'{branch}@{head}' + ('+dirty' if dirty else '')
    except OSError:
        return 'unknown'


# ---------------------------------------------------------------------------------------------
# KosmicKrisp stage: SPIR-V -> NIR -> MSL with kosmicomp. Experimental: kosmicomp lacks the
# driver's descriptor lowering and crashes in nir_to_msl on most shaders that sample textures.

def find_kosmicomp(explicit):
    explicit = explicit or os.environ.get('KOSMICOMP')
    return Path(explicit) if explicit else None


def first_error_line(text):
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    for line in lines:
        if re.search(r'assert|error|fail|unreachable|not supported|unsupported', line, re.I):
            return line[:300]
    return lines[-1][:300] if lines else ''


def run_kosmicomp(kosmicomp, record):
    spv = record['spv']
    if not re.search(r'\.(vert|frag|comp|task|mesh)\.spv$', spv):
        return {'kk': 'unsupported-stage', 'kk_reason': 'kosmicomp has no ' + spv.split('.')[-2] + ' stage'}
    try:
        proc = subprocess.run([str(kosmicomp), spv], capture_output=True, timeout=300)
    except subprocess.TimeoutExpired:
        return {'kk': 'crashed', 'kk_reason': 'timeout'}
    stderr = proc.stderr.decode(errors='replace')
    if proc.returncode < 0:
        return {'kk': 'crashed', 'kk_reason': f'signal {-proc.returncode}: ' + first_error_line(stderr)}
    if proc.returncode != 0:
        return {'kk': 'failed', 'kk_reason': f'exit {proc.returncode}: ' + first_error_line(stderr)}
    return {'kk': 'ok'}


def kk_stage(records, kosmicomp, jobs):
    todo = [r for r in records if r.get('spv')]
    log(f'kosmicomp {kosmicomp}: {len(todo)} shaders')
    with concurrent.futures.ThreadPoolExecutor(jobs) as pool:
        for record, result in zip(todo, pool.map(lambda r: run_kosmicomp(kosmicomp, r), todo)):
            record.update(result)


# ---------------------------------------------------------------------------------------------
# run

def shader_id(record):
    if record['kind'] == 'native':
        return 'native:' + record['key']
    return 'cache:' + record['hash']


def overall(record):
    """ok / rejected / crashed, counting the KosmicKrisp stages."""
    result = record['result']
    if result != 'ok':
        return result
    if record.get('kk') == 'crashed':
        return 'crashed'
    if record.get('kk') == 'failed':
        return 'rejected'
    return 'ok'


def failure_phase(record):
    if record['result'] != 'ok':
        return record.get('phase', '?')
    if record.get('kk') in ('failed', 'crashed'):
        return 'kk'
    return ''


def normalize(text):
    text = re.sub(r'0x[0-9a-fA-F]+', '0x_', text)
    text = re.sub(r'\b[0-9a-f]{8,16}\b', '_', text)
    text = re.sub(r'\b\d{3,}\b', 'N', text)
    return text


def reason_key(record):
    phase = failure_phase(record)
    if not phase:
        return None
    if phase == 'kk':
        reason = record.get('kk_reason', '')
    else:
        reason = record.get('reason', '')
    key = f'{phase}: {normalize(reason)}'
    if record.get('opcode'):
        key += f' [op {record["opcode"]}]'
    return key


def update_pairs(records, path):
    pairs = {}
    if path.exists():
        for line in path.read_text().splitlines():
            parts = line.split()
            if len(parts) == 3:
                pairs[(parts[0], parts[1])] = parts[2]
    for record in records:
        if record['kind'] == 'native' and record.get('hash'):
            pairs[(record['title'], record['key'])] = record['hash']
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(''.join(f'{t} {k} {h}\n' for (t, k), h in sorted(pairs.items())))


def binary_translation(stderr):
    m = re.search(r'(?m)^translation: (\S+)$', stderr)
    return {'direct': True, 'legacy': False}.get(m.group(1)) if m else None


def translation(meta):
    """direct, legacy or unknown. Runs without the key predate the direct default: legacy."""
    if 'direct' not in meta:
        return 'legacy'
    return {True: 'direct', False: 'legacy'}.get(meta['direct'], 'unknown')


# Exit status of diff --fail-on-regression and check when the two runs' translations differ or
# one is unknown: no verdict.
NOT_COMPARABLE = 3


def run(args):
    if args.bin:
        binary, src = Path(args.bin), Path(args.src or TOOL_ROOT).resolve()
    else:
        binary, src = build(args.src, args.build_dir, quiet=True)
    inputs = [Path(p) for p in args.inputs] if args.inputs else [p for p in DEFAULT_INPUTS if p.exists()]
    spirv = args.spirv or args.kk or args.dump_spirv
    out = Path(args.output)
    spv_dir = Path(args.dump_spirv) if args.dump_spirv else (out.with_suffix('.spv') if args.kk else None)
    if spv_dir and spv_dir.exists() and not args.dump_spirv:
        shutil.rmtree(spv_dir)
    cmd = [str(binary), '--jobs', str(args.jobs)]
    if args.no_direct:
        cmd.append('--no-direct')   # direct memory is the binary's (and the emulator's) default
    if spirv:
        cmd.append('--spirv')
    if spv_dir:
        cmd += ['--dump-spirv', str(spv_dir)]
    if PAIRS.exists() and not args.no_pairs:
        cmd += ['--pairs', str(PAIRS)]
    cmd += [str(p) for p in inputs]
    log(' '.join(cmd))
    started = time.time()
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    err_path = out.with_suffix('.log')
    err_path.write_text(proc.stderr)
    if proc.returncode != 0:
        sys.exit(f'glantine-shader-corpus failed ({proc.returncode}); see {err_path}')
    records = [json.loads(line) for line in proc.stdout.splitlines() if line.startswith('{')]
    if not records:
        # Unreadable inputs (every cache skipped, e.g. an unknown cache version) must not pass.
        sys.exit(f'no usable shaders in {", ".join(str(p) for p in inputs)}; see {err_path}')
    if args.kk:
        kosmicomp = find_kosmicomp(args.kosmicomp)
        if not kosmicomp:
            sys.exit('kosmicomp not found; pass --kosmicomp or set KOSMICOMP')
        kk_stage(records, kosmicomp, args.jobs)
    records.sort(key=lambda r: (r['title'], r['kind'], shader_id(r)))
    if not args.no_pairs:
        update_pairs(records, PAIRS)
    meta = {
        'date': datetime.datetime.now().isoformat(timespec='seconds'),
        'src': str(src), 'commit': git_describe(src), 'binary': str(binary),
        'inputs': [str(p) for p in inputs], 'spirv': bool(spirv), 'kk': bool(args.kk),
        # The binary's own word: true direct, false legacy, null unknown (no or an unknown
        # marker: binaries before it defaulted to legacy, those of e7f5129eff..6cdb1a8cfb to direct).
        'direct': binary_translation(proc.stderr),
        'seconds': round(time.time() - started, 1),
        'env': {k: v for k, v in os.environ.items() if k.startswith('EDEN_NX2_')},
        # Records carry "storage" (tracking result) and "warnings" (storage warnings).
        'storage_warnings': any('storage' in r or 'warnings' in r for r in records),
    }
    out.write_text(json.dumps({'meta': meta, 'shaders': records}, indent=0) + '\n')
    log(f'{len(records)} shaders in {meta["seconds"]} s -> {out}')
    print_summary(meta, records, args.top)


# ---------------------------------------------------------------------------------------------
# summary

def load(path):
    data = json.loads(Path(path).read_text())
    return data['meta'], data['shaders']


def print_summary(meta, records, top=25):
    print(f'# shader corpus: {meta.get("commit")} ({meta.get("date")})'
          f'{"  spirv" if meta.get("spirv") else ""}{"  kk" if meta.get("kk") else ""}'
          f'  {translation(meta)}')
    by_game = collections.defaultdict(list)
    for record in records:
        by_game[game_of(record['title'])].append(record)
    columns = ['shaders', 'native', 'cache', 'ok', 'rejected', 'crashed',
               'lower', 'translate', 'spirv', 'kk']
    print()
    print(f'{"game":<18}' + ''.join(f'{c:>10}' for c in columns))
    for game in sorted(by_game):
        rows = by_game[game]
        counts = collections.Counter()
        for record in rows:
            counts['shaders'] += 1
            counts[record['kind']] += 1
            counts[overall(record)] += 1
            phase = failure_phase(record)
            if phase:
                counts[phase] += 1
        print(f'{game:<18}' + ''.join(f'{counts[c]:>10}' for c in columns))
    print('\n(lower/translate/spirv/kk: shaders failing in that phase; '
          'native = lowered from a raw dump, cache = Maxwell code from a pipeline cache)')
    print_warnings(records, top)
    reasons = collections.defaultdict(collections.Counter)
    for record in records:
        key = reason_key(record)
        if key:
            reasons[key][game_of(record['title'])] += 1
    if not reasons:
        print('\nno rejections')
        return
    games = sorted(by_game)
    print(f'\n# top {top} reasons')
    print(f'{"total":>6} ' + ''.join(f'{g[:9]:>10}' for g in games) + '  reason')
    ranked = sorted(reasons.items(), key=lambda item: -sum(item[1].values()))
    for key, counts in ranked[:top]:
        print(f'{sum(counts.values()):>6} ' + ''.join(f'{counts[g]:>10}' for g in games) + f'  {key}')
    crashed = [r for r in records if overall(r) == 'crashed']
    if crashed:
        print(f'\n# crashes ({len(crashed)})')
        for record in crashed[:50]:
            print(f'  {game_of(record["title"])} {shader_id(record)} {record["stage"]} '
                  f'{failure_phase(record)}: {record.get("reason") or record.get("kk_reason")}  {record["file"]}')


def warning_key(warning):
    """A warning's identity, without its count: what is wrong, not how often."""
    return tuple((k, warning[k]) for k in sorted(warning) if k not in ('count', 'routable', 'buffers'))


def warning_text(warning):
    head = warning['kind']
    rest = ' '.join(f'{k}={warning[k]}' for k in ('op', 'address', 'fallback', 'binding', 'cbuf',
                                                    'value', 'written', 'buffers', 'count')
                    if k in warning)
    return f'{head} {rest}'.strip()


def warning_class(warning):
    """kind plus what it costs: untracked accesses by fallback (null = always empty)."""
    if warning['kind'].startswith('untracked-'):
        return f'{warning["kind"]} ({warning.get("fallback")}, {warning.get("address")} address)'
    return warning['kind']


def print_warnings(records, top=25):
    """Per-game count of storage warnings: shaders with any, and shaders per warning class."""
    if not any('storage' in r or 'warnings' in r for r in records):
        print('\n(no storage warning data in this run: built before the warnings were added)')
        return
    by_game = collections.defaultdict(collections.Counter)
    flagged = collections.Counter()
    for record in records:
        game = game_of(record['title'])
        if record.get('warnings'):
            flagged[game] += 1
        for cls in {warning_class(w) for w in record.get('warnings', [])}:
            by_game[cls][game] += 1
    games = sorted({game_of(r['title']) for r in records})
    print('\n# storage warnings (shaders; untracked: fallback null = loads read 0, stores and atomics dropped)')
    print(f'{"total":>6} ' + ''.join(f'{g[:9]:>10}' for g in games) + '  warning')
    print(f'{sum(flagged.values()):>6} ' + ''.join(f'{flagged[g]:>10}' for g in games) + '  any')
    for cls, counts in sorted(by_game.items(), key=lambda item: -sum(item[1].values()))[:top]:
        print(f'{sum(counts.values()):>6} ' + ''.join(f'{counts[g]:>10}' for g in games) + f'  {cls}')


def summary(args):
    meta, records = load(args.run)
    if args.game:
        records = [r for r in records if game_of(r['title']) in args.game]
    print_summary(meta, records, args.top)


# ---------------------------------------------------------------------------------------------
# diff

def outcome(record):
    return {
        'result': overall(record),
        'phase': failure_phase(record),
        'reason': reason_key(record) or '',
        'spirv_hash': record.get('spirv_hash', ''),
    }


def storage_changes(sa, sb):
    """What changed in a shader's tracking result ("storage"): one string per change."""
    sa, sb = sa or {}, sb or {}
    out = []
    ba = {buf['cbuf']: buf for buf in sa.get('buffers', [])}
    bb = {buf['cbuf']: buf for buf in sb.get('buffers', [])}
    counts = lambda buf: '/'.join(str(buf[k]) for k in ('load', 'store', 'atomic'))
    for cbuf in sorted(set(ba) | set(bb), key=lambda c: (len(c), c)):
        if cbuf not in ba:
            out.append(f'+{cbuf} l/s/a {counts(bb[cbuf])}')
        elif cbuf not in bb:
            out.append(f'-{cbuf} l/s/a {counts(ba[cbuf])}')
        elif counts(ba[cbuf]) != counts(bb[cbuf]) or ba[cbuf]['written'] != bb[cbuf]['written']:
            out.append(f'{cbuf} l/s/a {counts(ba[cbuf])} -> {counts(bb[cbuf])}')
    ua, ub = sa.get('untracked', {}), sb.get('untracked', {})
    if ua != ub:
        fmt_u = lambda u: '/'.join(str(u.get(k, 0)) for k in ('load', 'store', 'atomic'))
        out.append(f'untracked l/s/a {fmt_u(ua)} -> {fmt_u(ub)}')
    for key in ('untracked_writes', 'runtime_bounds', 'fallback'):
        if sa.get(key) != sb.get(key):
            out.append(f'{key} {sa.get(key)} -> {sb.get(key)}')
    return out


def diff_runs(old, new, games=None, spirv=True, warnings=False, storage=False):
    """Per game: lists of (category, id, stage, old outcome, new outcome).

    warnings: also 'new warning' (a regression) and 'warning gone'; storage: also
    'tracking changed' (which cbuf pointer an access is tracked to, or untracked counts)."""
    def index(records):
        return {(r['title'], shader_id(r)): r for r in records
                if not games or game_of(r['title']) in games}
    a, b = index(old), index(new)
    changes = collections.defaultdict(list)
    for key in sorted(set(a) | set(b)):
        game = game_of(key[0])
        ra, rb = a.get(key), b.get(key)
        if ra is None:
            changes[game].append(('added', key[1], rb['stage'], None, outcome(rb)))
            continue
        if rb is None:
            changes[game].append(('removed', key[1], ra['stage'], outcome(ra), None))
            continue
        oa, ob = outcome(ra), outcome(rb)
        if warnings:
            wa = {warning_key(w): w for w in ra.get('warnings', [])}
            wb = {warning_key(w): w for w in rb.get('warnings', [])}
            for k in sorted(set(wb) - set(wa)):
                changes[game].append(('new warning', key[1], rb['stage'], None, warning_text(wb[k])))
            for k in sorted(set(wa) - set(wb)):
                changes[game].append(('warning gone', key[1], rb['stage'], warning_text(wa[k]), None))
        if storage:
            tracked = storage_changes(ra.get('storage'), rb.get('storage'))
            if tracked:
                changes[game].append(('tracking changed', key[1], rb['stage'], None, '; '.join(tracked)))
        if oa['result'] == 'ok' and ob['result'] != 'ok':
            category = 'regressed'
        elif oa['result'] != 'ok' and ob['result'] == 'ok':
            category = 'fixed'
        elif oa['result'] != ob['result'] or oa['reason'] != ob['reason']:
            category = 'reason changed'
        elif spirv and oa['spirv_hash'] != ob['spirv_hash'] and oa['spirv_hash'] and ob['spirv_hash']:
            category = 'spirv changed'
        else:
            continue
        changes[game].append((category, key[1], rb['stage'], oa, ob))
    return changes, a, b


def print_diff(changes, a, b, limit):
    order = ['regressed', 'new warning', 'fixed', 'warning gone', 'reason changed', 'tracking changed',
             'spirv changed', 'added', 'removed']
    for game in sorted({game_of(t) for t, _ in set(a) | set(b)}):
        items = changes.get(game, [])
        counts = collections.Counter(c for c, *_ in items)
        total_a = sum(1 for t, _ in a if game_of(t) == game)
        total_b = sum(1 for t, _ in b if game_of(t) == game)
        status = 'UNCHANGED' if not items else ', '.join(f'{counts[c]} {c}' for c in order if counts[c])
        print(f'{game}: {total_a} -> {total_b} shaders: {status}')
        for category in order:
            listed = [i for i in items if i[0] == category]
            for _, sid, stage, oa, ob in listed[:limit]:
                if category in ('new warning', 'warning gone', 'tracking changed'):
                    print(f'  {category:<14} {sid} {stage:<12} {ob or oa}')
                    continue
                before = f'{oa["result"]} {oa["reason"]}'.strip() if oa else '-'
                after = f'{ob["result"]} {ob["reason"]}'.strip() if ob else '-'
                if category == 'spirv changed':
                    before, after = oa['spirv_hash'], ob['spirv_hash']
                print(f'  {category:<14} {sid} {stage:<12} {before}  ->  {after}')
            if len(listed) > limit:
                print(f'  {category:<14} ... {len(listed) - limit} more (--limit)')


def compare_warnings(meta_a, meta_b):
    """Warnings are compared only when both runs carry them (an older baseline does not)."""
    if meta_a.get('storage_warnings') and meta_b.get('storage_warnings'):
        return True
    print('(storage warnings not compared: a run has no warning data; make a baseline with this tool)')
    return False


def is_regression(category):
    return category in ('regressed', 'new warning')


def diff(args):
    meta_a, old = load(args.a)
    meta_b, new = load(args.b)
    print(f'A: {meta_a.get("commit")} ({meta_a.get("date")})\nB: {meta_b.get("commit")} ({meta_b.get("date")})')
    mode_a, mode_b = translation(meta_a), translation(meta_b)
    comparable = mode_a == mode_b and mode_a != 'unknown'
    if not comparable:
        print(f'NOT COMPARABLE: A translates {mode_a}, B {mode_b} (storage buffer host bases); '
              'regressions not judged')
    warnings = not args.no_warnings and compare_warnings(meta_a, meta_b)
    changes, a, b = diff_runs(old, new, set(args.game) if args.game else None, not args.no_spirv,
                              warnings, args.storage and warnings)
    print_diff(changes, a, b, args.limit)
    if not comparable:
        sys.exit(NOT_COMPARABLE if args.fail_on_regression else 0)
    regressed = any(is_regression(c) for items in changes.values() for c, *_ in items)
    sys.exit(1 if regressed and args.fail_on_regression else 0)


def check(args):
    """Run this tree with the baseline's options and inputs; exit 1 if a shader regressed."""
    baseline = Path(args.baseline)
    meta, old = load(baseline)
    args.inputs = args.inputs or meta['inputs']
    args.spirv, args.kk = meta.get('spirv'), meta.get('kk')
    baseline_mode = translation(meta)
    if baseline_mode == 'unknown':
        print(f'NOT COMPARABLE: the baseline {baseline} translates unknown (no marker); no verdict')
        sys.exit(NOT_COMPARABLE)
    args.no_direct = baseline_mode == 'legacy'
    args.dump_spirv = None
    run(args)
    meta_new, new = load(args.output)
    if translation(meta_new) != baseline_mode:
        # An old --bin without the marker (or without --no-direct) can't be judged.
        print(f'NOT COMPARABLE: the baseline translates {baseline_mode}, this run '
              f'{translation(meta_new)}; no verdict')
        sys.exit(NOT_COMPARABLE)
    games = set(args.game) if args.game else None
    print(f'\n# against {baseline} ({meta.get("commit")})')
    warnings = not args.no_warnings and compare_warnings(meta, meta_new)
    changes, a, b = diff_runs(old, new, games, not args.no_spirv, warnings, args.storage and warnings)
    print_diff(changes, a, b, args.limit)
    regressed = any(is_regression(c) for items in changes.values() for c, *_ in items)
    # A game whose inputs all became unreadable has no shaders left: that is no pass.
    missing = sorted({game_of(t) for t, _ in a} - {game_of(t) for t, _ in b})
    if missing:
        print(f'\nno usable shaders for: {", ".join(missing)}')
        regressed = True
    print('\nREGRESSED' if regressed else '\nno regressions')
    sys.exit(1 if regressed else 0)


# ---------------------------------------------------------------------------------------------
# logs: rejections the emulator logged (Native shader at <address>, instruction <offset>: ...)

LOG_LINE = re.compile(r'Native shader at (0x[0-9a-f]+), instruction (0x[0-9a-f]+): (.*?) \[op ([0-9a-f]{3})')


def logs(args):
    paths = args.logs or sorted(Path.home().glob('.local/share/eden/log/*.txt'))
    for path in paths:
        text = Path(path).read_text(errors='replace')
        title = re.search(r'(0[0-9a-f]{15})', ' '.join(l for l in text.splitlines()[:400]
                                                       if 'itle' in l or 'program' in l.lower()), re.I)
        seen = {}
        for match in LOG_LINE.finditer(text):
            seen[match.group(1)] = (match.group(3), match.group(4))
        counts = collections.Counter(f'{reason} [op 0x{op}]' for reason, op in seen.values())
        print(f'{path}: {len(seen)} rejected programs{" (" + game_of(title.group(1).lower()) + ")" if title else ""}')
        for key, count in counts.most_common(args.top):
            print(f'  {count:>5}  {key}')


# ---------------------------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)

    def run_options(p, output_default):
        p.add_argument('inputs', nargs='*', help='caches, native dumps or dirs (default: all known)')
        p.add_argument('--src', help='worktree whose shader recompiler to use (default: this one)')
        p.add_argument('--build-dir', help='build directory (default: <src>/build-corpus)')
        p.add_argument('--bin', help='use this glantine-shader-corpus binary instead of building')
        p.add_argument('-o', '--output', default=output_default)
        p.add_argument('--jobs', type=int, default=os.cpu_count())
        p.add_argument('--kosmicomp', help='kosmicomp binary (default: $KOSMICOMP)')
        p.add_argument('--no-pairs', action='store_true', help='do not read or update ' + str(PAIRS))
        p.add_argument('--no-direct', action='store_true',
                       help='legacy translation without direct memory (as without the hypervisor)')
        p.add_argument('--top', type=int, default=25)
        p.add_argument('--limit', type=int, default=40, help='shaders listed per diff category')

    p = sub.add_parser('build', help='build glantine-shader-corpus')
    p.add_argument('--src')
    p.add_argument('--build-dir')
    p.set_defaults(func=lambda a: print(build(a.src, a.build_dir)[0]))

    p = sub.add_parser('run', help='run the corpus')
    run_options(p, 'shader-corpus-run.json')
    p.add_argument('--spirv', action='store_true', help='also run the SPIR-V backend')
    p.add_argument('--dump-spirv', help='keep the SPIR-V in this directory')
    p.add_argument('--kk', action='store_true', help='also run kosmicomp (SPIR-V -> NIR -> MSL; experimental)')
    p.set_defaults(func=run)

    p = sub.add_parser('summary', help='per-game summary of a run')
    p.add_argument('run')
    p.add_argument('--game', action='append')
    p.add_argument('--top', type=int, default=25)
    p.set_defaults(func=summary)

    p = sub.add_parser('diff', help='shaders whose result or SPIR-V changed between two runs')
    p.add_argument('a')
    p.add_argument('b')
    p.add_argument('--game', action='append', help='a title id or a name from shader-corpus-games.json')
    p.add_argument('--limit', type=int, default=40)
    p.add_argument('--fail-on-regression', action='store_true')
    p.add_argument('--no-spirv', action='store_true', help='ignore SPIR-V hash changes')
    p.add_argument('--no-warnings', action='store_true', help='ignore storage warnings')
    p.add_argument('--storage', action='store_true',
                   help='also list shaders whose storage tracking changed (cbuf pointer per access)')
    p.set_defaults(func=diff)

    p = sub.add_parser('check', help='run this tree and diff against the baseline')
    run_options(p, '/tmp/shader-corpus-check.json')
    p.add_argument('--baseline', default=str(BASELINE))
    p.add_argument('--game', action='append')
    p.add_argument('--no-spirv', action='store_true', help='ignore SPIR-V hash changes')
    p.add_argument('--no-warnings', action='store_true', help='ignore storage warnings')
    p.add_argument('--storage', action='store_true',
                   help='also list shaders whose storage tracking changed (cbuf pointer per access)')
    p.set_defaults(func=check)

    p = sub.add_parser('logs', help='rejections in emulator logs')
    p.add_argument('logs', nargs='*')
    p.add_argument('--top', type=int, default=15)
    p.set_defaults(func=logs)

    args = parser.parse_args()
    if getattr(args, 'game', None):
        args.game = [GAMES.get(g.lower(), g.lower()) if g.lower() in GAMES else g.lower() for g in args.game]
    args.func(args)


if __name__ == '__main__':
    main()
