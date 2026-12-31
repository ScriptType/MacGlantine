#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright 2026 MacGlantine contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Reads KosmicKrisp's commit record (gpu_record.bin in the log folder): which commit the graphics
chip did not finish, and what stood around it.

  gpurecord.py FILE [--around N] [--queue Q]
  gpurecord.py --selftest

FILE is gpu_record.bin (the last session), gpu_record.bin.old (the one before) or
gpu_record.bin.stall (a copy made when nothing had finished for 2 s, and again at the stop of the
game).
Exit: 0 commits seen, all finished and no finding of the watchdog; 1 unfinished work, a submit that
did not return or any finding of the watchdog, also one the chip came out of; 2 not a record; 3 no
commit in it: says nothing about the chip.

The oldest unfinished commit is the candidate, no proof: Metal does not say how far a commit got.
Not in the record: values behind the indirect address, names of the shaders (pipe = the driver's
shader hash, as in kkgpupipe), work of the driver's own start probes.
Layout: kosmickrisp/overlay/src/kosmickrisp/vulkan/kk_record.h; change both together.
"""
import argparse
import datetime
import struct
import sys

LAYOUT = 1
HEAD = struct.Struct('<8s8I4Q2I2Q')
QUEUE = struct.Struct('<4Q')
ROW = struct.Struct('<12Q2I7H6BI')
FIELDS = ('seq begin handed done gpu_start wait_value signal_value indirect p0 p1 p2 p3 submit '
          'picture wait_event signal_event renders computes draws dispatches indirects queue kind '
          'flags error waits signals pad').split()
KINDS = {1: 'events only', 2: 'commit', 3: 'sparse'}
QUEUES, EVENTS = 8, 512
VERDICTS = {0: 'none', 1: 'an unfinished commit of queue', 2: 'a submit that does not return, queue',
            3: 'a signal that does not come, timeline'}


class Record:
    def __init__(self, data):
        if len(data) < HEAD.size:
            raise ValueError('too short')
        (magic, layout, self.rows, row_size, self.head, self.pid, self.queues, self.events,
         self.closed, self.start_unix, self.start, self.next, self.stepped, self.verdict,
         self.verdict_place, self.verdict_row, self.verdict_ns) = HEAD.unpack_from(data)
        if magic != b'KKRECORD' or layout != LAYOUT or row_size != ROW.size:
            raise ValueError(f'magic {magic!r}, layout {layout}, row {row_size}')
        if len(data) < self.head + self.rows * ROW.size:
            raise ValueError('cut off')
        at = HEAD.size
        self.queue = [QUEUE.unpack_from(data, at + i * QUEUE.size) for i in range(QUEUES)]
        at += QUEUES * QUEUE.size
        self.handed = struct.unpack_from(f'<{EVENTS}Q', data, at)
        self.seen = struct.unpack_from(f'<{EVENTS}Q', data, at + 8 * EVENTS)
        self.row = []
        for i in range(self.rows):
            values = ROW.unpack_from(data, self.head + i * ROW.size)
            if values[0]:
                self.row.append(dict(zip(FIELDS, values)))
        self.row.sort(key=lambda r: r['seq'])

    def unfinished(self, queue):
        """Rows of the queue whose work is not known as done, oldest first (as the watchdog)."""
        rows = [r for r in self.row if r['queue'] == queue]
        done = 0  # everything up to here is done: a later signal was seen
        passed = 0  # waits up to here were passed: a later commit is done
        for r in rows:
            if r['signal_event'] and self.seen[r['signal_event']] >= r['signal_value']:
                done = r['seq']
            if r['kind'] == 2 and r['done']:
                passed = r['seq']
        return [r for r in rows if r['seq'] > done and not r['done'] and
                (r['kind'] == 2 or r['seq'] > passed)]

    def text(self, r, now):
        ms = lambda a, b: f'{(b - a) / 1e6:9.3f}' if a and b else '        -'
        flags = ''.join(n for b, n in ((1, ' drawable'), (2, ' FAILED'), (4, ' no-feedback'))
                        if r['flags'] & b)
        pipes = ' '.join(f'{r[p]:016x}' for p in ('p0', 'p1', 'p2', 'p3') if r[p])
        wait = f"{r['wait_event']}:{r['wait_value']}" if r['waits'] else '-'
        if r['waits'] and r['wait_event'] and self.seen[r['wait_event']] < r['wait_value']:
            wait += f" (highest seen {self.seen[r['wait_event']]})"
        return (f"{r['seq']:>9} submit {r['submit']} picture {r['picture']} "
                f"{KINDS.get(r['kind'], '?')}{flags} | ms before the end {ms(r['begin'], now)} | "
                f"in the driver {ms(r['begin'], r['handed'])} | to done "
                f"{ms(r['handed'], r['done']) if r['done'] else ' NOT DONE'} | waits {wait} "
                f"signals {r['signal_event']}:{r['signal_value']} | render {r['renders']} "
                f"compute {r['computes']} draws {r['draws']} dispatches {r['dispatches']} "
                f"indirect {r['indirects']} last at {r['indirect']:#x}"
                f"{' | error ' + str(r['error']) if r['error'] else ''} | pipes {pipes or '-'}")

    def around(self, rows, middle, count, now):
        at = rows.index(middle)
        return [('  >' if r is middle else '   ') + self.text(r, now)
                for r in rows[max(0, at - count):at + count + 1]]

    def report(self, around, only):
        ns = lambda r: max(r['begin'], r['handed'], r['done'])
        now = max([self.verdict_ns] + [t for r in self.row
                                       for t in (r['begin'], r['handed'], r['done'])])
        when = datetime.datetime.fromtimestamp((self.start_unix + now - self.start) / 1e9)
        out = [f'record of process {self.pid}, last entry about {when:%Y-%m-%d %H:%M:%S} '
               f'(later if the Mac slept), {len(self.row)} rows, {self.next} taken, '
               f'{self.stepped} stepped over',
               f'last finding of the watchdog: {VERDICTS.get(self.verdict, "?")}' +
               (f' {self.verdict_place}, row {self.verdict_row}, '
                f'{(now - self.verdict_ns) / 1e6:.0f} ms before the end; '
                f'{"the game was stopped" if self.closed else "no stop of the game"}'
                if self.verdict else '')]
        bad = self.verdict != 0
        if self.verdict == 3:
            event = self.verdict_place % EVENTS
            out.append(f'  timeline {event}: seen {self.seen[event]}, handed over {self.handed[event]}')
            out += ['   ' + self.text(r, now) for r in self.row if r['signal_event'] == event and
                    r['signal_value'] > self.seen[event]][:around + 1]
        named = next((r for r in self.row if self.verdict and r['seq'] == self.verdict_row), None)
        if named and named['done'] and only in (None, named['queue']):
            out.append(f"  the row it named FINISHED LATER, "
                       f"{(ns(named) - named['handed']) / 1e6:.0f} ms after it was handed over:")
            out += self.around([r for r in self.row if r['queue'] == named['queue']], named, around,
                               now)
        for q in range(min(self.queues, QUEUES)):
            if only is not None and q != only:
                continue
            entered, returned, enter_ns, _ = self.queue[q]
            left = self.unfinished(q)
            commits = [r for r in left if r['kind'] == 2]
            out.append(f'queue {q}: {entered} submits, {len(commits)} unfinished commits, '
                       f'{len(left) - len(commits)} submits without a commit nobody saw finish')
            if entered != returned:
                bad = True
                out.append(f'  a submit is still INSIDE the driver since '
                           f'{(now - enter_ns) / 1e6:.0f} ms')
            if commits:
                bad = True
                oldest = commits[0]
                out.append(f"  OLDEST UNFINISHED COMMIT: row {oldest['seq']}")
                out += self.around([r for r in self.row if r['queue'] == q], oldest, around, now)
        return out, bad


def made(rows, seen=(), entered=1, returned=1, verdict=(0, 0, 0)):
    count = 8
    head = HEAD.pack(b'KKRECORD', LAYOUT, count, ROW.size, 16384, 1, 1, 4, 0, 0, 1,
                     len(rows), 0, *verdict, 0)
    queues = QUEUE.pack(entered, returned, 1, 1) + bytes(QUEUE.size * (QUEUES - 1))
    values = list(seen) + [0] * (EVENTS - len(seen))
    data = bytearray(head + queues + bytes(8 * EVENTS) +
                     struct.pack(f'<{EVENTS}Q', *values))
    data += bytes(16384 - len(data))
    data += bytes(count * ROW.size)
    for i, r in enumerate(rows):
        full = dict.fromkeys(FIELDS, 0) | {'seq': i + 1, 'begin': 10, 'handed': 11, 'kind': 2} | r
        ROW.pack_into(data, 16384 + i * ROW.size, *(full[f] for f in FIELDS))
    return Record(bytes(data))


def selftest():
    done = {'done': 20}
    cases = {
        'all done': (made([done, done]), []),
        'second stands': (made([done, {}, {}]), [2, 3]),
        'late feedback, signal seen': (
            made([{}, {'signal_event': 1, 'signal_value': 5}], seen=(0, 5)), []),
        'signal seen, next stands': (
            made([{'signal_event': 1, 'signal_value': 5}, {'signal_event': 1, 'signal_value': 6}],
                 seen=(0, 5)), [2]),
        'events passed': (made([{'kind': 1}, done]), []),
        'events open': (made([done, {'kind': 1}]), [2]),
    }
    bad = 0
    for name, (record, want) in cases.items():
        got = [r['seq'] for r in record.unfinished(0)]
        print(f"{'ok  ' if got == want else 'FAIL'} {name}: {got}")
        bad += got != want
    for name, record in {'submit inside the driver': made([done], entered=2),
                         'finding: driver, came back': made([done], verdict=(2, 0, 0)),
                         'finding: signal': made([done], verdict=(3, 1, 0)),
                         'finding: row written over': made([done], verdict=(1, 0, 99))}.items():
        ok = record.report(1, None)[1]
        print(f"{'ok  ' if ok else 'FAIL'} {name}")
        bad += not ok
    return 1 if bad else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('file', nargs='?')
    parser.add_argument('--around', type=int, default=6)
    parser.add_argument('--queue', type=int)
    parser.add_argument('--selftest', action='store_true')
    args = parser.parse_args()
    if args.selftest:
        return selftest()
    if not args.file:
        parser.error('FILE is missing')
    try:
        with open(args.file, 'rb') as f:
            record = Record(f.read())
    except (OSError, ValueError) as error:
        print(f'not a commit record of layout {LAYOUT}: {error}', file=sys.stderr)
        return 2
    out, bad = record.report(args.around, args.queue)
    print('\n'.join(out))
    if not bad and not any(r['kind'] == 2 for r in record.row):
        print('NOT EXERCISED: no commit in it')
        return 3
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
