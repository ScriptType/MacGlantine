#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Run bounded TLA+ cases, checking the result as well as TLC's exit status."""

import argparse
import csv
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parent
MODULES = {}
for path in ROOT.glob('*/*.tla'):
    if path.stem in MODULES:
        sys.exit(f'duplicate module {path.stem}: {MODULES[path.stem]} and {path}')
    MODULES[path.stem] = path


class NotFinished(Exception):
    """The checker stopped before delivering a result."""


class Terminated(Exception):
    """Stop the entire run, not just this case."""


def cases():
    lines = (ROOT / 'cases.tsv').read_text().splitlines()
    rows = list(csv.DictReader(lines[1:-1], delimiter='\t', quoting=csv.QUOTE_NONE))
    if not rows or lines[-1] != f'# end {len(rows)}':
        raise ValueError('empty or incomplete case table')
    if {r['model'] for r in rows} != MODULES.keys():
        raise ValueError('models on disk and in the case table differ')
    if len({(r['model'], r['case']) for r in rows}) != len(rows):
        raise ValueError('duplicate case name')
    for r in rows:
        checks = r['invariants'].split() + r['property'].split()
        allowed = checks + ['holds'] + (['Deadlock'] if r['deadlock'] == 'TRUE' else [])
        if (not checks or len(r['property'].split()) > 1 or r['expect'] not in allowed
                or r['tier'] not in ('quick', 'full')
                or r['kind'] not in ('good', 'fault', 'witness', 'limit')
                or (r['kind'] == 'good') != (r['expect'] == 'holds')):
            raise ValueError(f"invalid checks for {r['model']} {r['case']}")
    if {r['model'] for r in rows if r['tier'] == 'quick' and r['kind'] == 'fault'} != MODULES.keys():
        raise ValueError('every module needs a quick fault control')
    return rows


def configure(row, work):
    # Compound constants (functions, tuples and sets of pairs) need TLA+ syntax.
    cfg = ['SPECIFICATION ' + row['spec'], 'CHECK_DEADLOCK ' + row['deadlock']]
    for key, keyword in [('invariants', 'INVARIANTS'), ('property', 'PROPERTY')]:
        if row[key]:
            cfg.append(keyword + ' ' + row[key])
    definitions = []
    for item in row['constants'].split(';'):
        if ':=' in item:
            key, value = item.split(':=', 1)
            cfg.append(f'CONSTANT {key} <- C{key}')
            definitions.append(f'C{key} == {value}')
        else:
            cfg.append('CONSTANT ' + item.replace('=', ' = ', 1))
    (work / 'Case.cfg').write_text('\n'.join(cfg) + '\n')
    model = row['model']
    if not definitions:
        return model
    source = ['---- MODULE Case ----', 'EXTENDS ' + model, *definitions, '====']
    (work / 'Case.tla').write_text('\n'.join(source) + '\n')
    return 'Case'


def check(row, rc, text):
    counts = re.findall(r'^(\d+) states generated, (\d+) distinct states found, '
                        r'(\d+) states left on queue\.$', text, re.M)
    if rc < 0 or rc == 137 or re.search(
            r'OutOfMemory|out of memory|insufficient memory|could not reserve enough space|'
            r'memory allocation failed|Java heap space|GC overhead limit exceeded', text, re.I):
        raise NotFinished(f'memory limit or process termination (rc={rc})')
    if re.search(r'^\s*(?:Exception in thread\b|(?:Caused by: )?(?:[\w$]+\.)+[\w$]*(?:Exception|Error)\b)',
                 text, re.M):
        raise ValueError('uncaught Java exception')
    if len(counts) != 1 or not re.search(r'^Finished in .+', text, re.M):
        raise NotFinished('missing final statistics or finish marker')
    generated, distinct, queued = map(int, counts[0])
    if not 0 < distinct <= generated:
        raise ValueError('empty or inconsistent search')
    errors = re.findall(r'^Error: (.*)$', text, re.M)
    success = 'Model checking completed. No error has been found.' in text
    expected = row['expect']
    if expected == 'holds':
        if rc or errors or not success:
            raise ValueError('search did not complete successfully')
        if queued:
            raise NotFinished(f'{queued} states left to check')
        if row['states'] and distinct != int(row['states']):
            raise ValueError(f"expected {row['states']} distinct states, got {distinct}")
        exercised = set()
        if row['coverage']:
            hits = re.findall(r'^<(\w+) line [^>]+ of module ' + row['model'] +
                              r'>: \d+:(\d+)$', text, re.M)
            exercised = {name for name, count in hits if int(count)}
            if 'End of statistics.' not in text or not set(row['coverage'].split()) <= exercised:
                raise ValueError('missing required action coverage')
        return f'exhausted {distinct} states', exercised

    # TLC prints a second Error: line to introduce the trace. Reject unrelated errors.
    errors = [e for e in errors if e not in ('The behavior up to this point is:',
                                            'The following behavior constitutes a counter-example:')]
    if expected == 'Deadlock':
        matched = rc == 11 and errors == ['Deadlock reached.']
    elif expected == row['property']:
        # Each configuration has just one temporal property, even if TLC omits its name.
        matched = rc == 13 and errors in (['Temporal properties were violated.'],
                                          [f'Temporal property {expected} was violated.'])
    else:
        matched = rc == 12 and errors == [f'Invariant {expected} is violated.']
    numbers = re.findall(r'^State (\d+):', text, re.M)
    if any(n != str(i) for i, n in enumerate(numbers, 1)):
        raise ValueError('counterexample states must be numbered consecutively from 1')
    states = re.findall(r'^State (\d+): <(\w+)', text, re.M)
    if not matched or success or not states:
        raise ValueError(f'expected a counterexample to {expected}, got rc={rc} {errors}')
    if row['depth'] and len(states) != int(row['depth']):
        raise ValueError('wrong counterexample length')
    actions = iter(action for _, action in states)
    if not all(step in actions for step in row['trace'].split()):
        raise ValueError('missing required steps in counterexample')
    return f'expected {row["kind"]}: {expected} ({distinct} distinct states)', set()


def run(row, args, work):
    model = configure(row, work)
    cmd = ['java', f'-Djava.io.tmpdir={work}', '-XX:+UseSerialGC', f'-Xmx{args.heap}m',
           '-cp', str(args.jar), 'tlc2.TLC',
           '-workers', '1', '-fp', '0', '-noGenerateSpecTE', '-config', 'Case.cfg']
    if row['coverage']:
        cmd += ['-coverage', '60']
    result = subprocess.run(cmd + [model + '.tla'], cwd=work, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, timeout=args.timeout)
    try:
        verdict, exercised = check(row, result.returncode, result.stdout)
    except (ValueError, NotFinished):
        print(result.stdout, file=sys.stderr)
        raise
    if args.trace:
        print(result.stdout)
    return verdict, exercised


def execute(selected, args, work):
    passed = failed = unfinished = 0
    coverage = {}
    last = {r['model']: r for r in selected if r['coverage']}
    for row in selected:
        model = row['model']
        print(model, row['case'], end=': ', flush=True)
        start = time.monotonic()
        try:
            verdict, seen = run(row, args, work)
            if row['coverage'] and args.full and args.case is None:
                coverage.setdefault(model, set()).update(seen)
                if row is last[model]:
                    # These models enumerate each action in one Next disjunction.
                    actions = re.search(r'^Next == (.+)$', MODULES[model].read_text(), re.M)
                    if not actions or not set(actions[1].split(r' \/ ')) <= coverage[model]:
                        raise ValueError('not every Next action was exercised')
            print(f'{verdict}; {time.monotonic() - start:.2f}s', flush=True)
        except (NotFinished, subprocess.TimeoutExpired) as error:
            print('not finished:', error, flush=True)
            unfinished += 1
        except ValueError as error:
            print('not as expected:', error, flush=True)
            failed += 1
        except (Terminated, KeyboardInterrupt, OSError) as error:
            print('not finished:', str(error) or 'interrupted', flush=True)
            unfinished += 1
            break
        else:
            passed += 1
    ran = passed + failed + unfinished
    print(f'ran {ran} / as expected {passed} / not as expected {failed} / '
          f'did not finish {unfinished} / not started {len(selected) - ran}')
    return int(bool(failed or unfinished) or passed != len(selected))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', nargs='?', choices=['all', *sorted(MODULES)],
                        help='one model, or all for the full suite; omit for quick checks')
    parser.add_argument('--full', action='store_true', help='include all cases, not only quick checks')
    parser.add_argument('--case', help='one case of the named model')
    parser.add_argument('--list', action='store_true', help='list cases without Java')
    parser.add_argument('--jar', type=Path, default=os.environ.get('TLA2TOOLS'))
    parser.add_argument('--heap', type=int, default=2048, help='Java heap limit in MiB')
    parser.add_argument('--timeout', type=int, default=7200, help='seconds per case')
    parser.add_argument('--trace', action='store_true', help='also print expected traces')
    args = parser.parse_args()
    if args.case and args.model in (None, 'all'):
        parser.error('--case requires one model')
    args.full = args.full or args.model == 'all'
    selected = [r for r in cases() if args.model in (None, 'all', r['model'])
                and (r['case'] == args.case if args.case is not None else args.full or r['tier'] == 'quick')]
    if not selected:
        parser.error('no matching cases')
    if not args.full and args.case is None:
        missing = {r['model'] for r in selected} - {r['model'] for r in selected if r['kind'] == 'good'}
        if missing:
            print('Quick fault only; exhaustive cases require --full:', ', '.join(sorted(missing)),
                  file=sys.stderr, flush=True)
    if args.list:
        print('model case tier kind expected archive_states')
        for row in selected:
            print(row['model'], row['case'], row['tier'], row['kind'], row['expect'],
                  row['archive_states'])
        return
    if args.heap <= 0 or args.timeout <= 0 or not args.jar or not args.jar.is_file():
        parser.error('provide --jar or TLA2TOOLS, and positive limits')
    args.jar = args.jar.resolve()
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        for file in MODULES.values():
            (work / file.name).write_bytes(file.read_bytes())
        return execute(selected, args, work)


def terminate(signum, frame):
    # Raising through subprocess.run kills and waits for its own child before cleanup.
    raise Terminated('received SIGTERM')


if __name__ == '__main__':
    signal.signal(signal.SIGTERM, terminate)
    try:
        sys.exit(main())
    except (OSError, ValueError) as error:
        sys.exit(f'FAIL: {error}')
