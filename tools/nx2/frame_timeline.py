#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
# SPDX-License-Identifier: GPL-3.0-or-later
"""Per-frame critical path from an EDEN_NX2_FRAME_TIMELINE dump (src/common/nx2_frame_timeline.h), and what each thread did.

`frame_timeline.py DUMP --slow` answers in JSON lines which thread worked, waited or is unexplained in the slow pictures.

usage: frame_timeline.py frame_timeline.bin [--frames N] [--first PRESENT] [--example PRESENT]
                          [--classify] [--jsonl OUT]

A frame is the interval between two consecutive PresentClientBuffer requests of the presenting
guest thread. Starting at the request of frame N, the walk goes back in time to the request of
frame N-1: the presenting thread's run time is guest CPU work; a wait woken by another guest thread
continues on that thread from the wake; a wait answered by an HLE service is split into the
service's phases (the present's fence wait follows the GPU thread); a wake by a GPU syncpoint follows
the GPU thread back to the command that incremented it, through its queue, to the guest thread that
pushed the work; timer wakes are pacing. Every millisecond of a frame lands in one category.

--classify adds what the guest side of the path was stuck on: the critical path's RUN time split by
its core's host thread being blocked in a GPU-thread sync (an ordered CPU read) or a host GPU wait,
its READY time split by what the target core did meanwhile, per-core sync block statistics, the
non-core threads' host GPU waits and how much of the vCPUs' long blocks they cover, and the GPU
thread pushes by kind with their push-to-pop latency. With EDEN_NX2_WAKE_STAMPS it also shows the
blocking host waits per site (Nx2Perf::HostWait): blocked time and the notify-to-running time.
It also shows the vCPUs' cache-lock retries in TryTransferGpuOwnership (XferRetry records): per
outcome, and the retry time on the critical path (inside its RUN time) per frame.

Split GPU thread ('GPU' the front, 'GPUBack' the back): --classify splits the critical waits signalled
by GPUBack by what the back did meanwhile (idle, HostBlock kinds, busy). A per-frame structure
section (fence signal to fence signal) shows the submit-list push times, the back idle, the front
idle and both together by position in the frame, and the back's final busy stretch before the fence.
--jsonl writes these split sections as JSON lines (section, id, values).

Books: what every thread did, in ms per picture. They stand beside the critical path and do not depend on it.
    length = work + recorded waits (slept, spun) + idle + unexplained
- Work is the kernel's CPU time of the thread, never what is left over. Unexplained is the rest, with its sign: positive = a wait
  without a record, or macOS gave a ready thread no CPU; negative = the records or the clock are wrong.
- A thread with more than 0.5 ms unexplained per picture, either sign, is NOT DECIDABLE: do not use its waiting times.
- CPU time inside the dump (CpuStamp records) needs a build with NX2_TIMELINE_WAITS. For an older dump the work comes from the
  `nx2perf thread` lines of the boot's log (--log, or DUMP's folder: X-timeline.bin -> X/log.txt). That sum contains what a core
  spends polling while idle and spinning in waits, so unexplained comes out too low there.
- A wait that spins without a record is CPU time: it counts as work and never shows as unexplained.
- The limit is for the mean. `pictures_over_limit` (--test) and `--slow` show a thread that is unexplained in some pictures only.
- Without either there are no books, and the path calls the time `CPU or a wait without a record`.
- To find the place of an unexplained wait: a boot with EDEN_NX2_PC_SAMPLE=CPUCore_n prints the call chains of that thread
  (one thread per boot, averages, not for timing).
Critical path: inferred from who woke whom; the books do not prove it.
- One table of waits (Dump.waits) serves every part: HostBlock, the two waits of a present, the macro's wait for query results,
  the cache lock retry. A wait inside another one belongs to the outer one.
- A wait for the host GPU is split by the submit and completion records of the tick it waited for: `not submitted yet` (the
  Vulkan worker still had it), `queued behind earlier GPU work`, `GPU time of the awaited work`, `after the GPU was done` (wake-up).
  Assumed: submissions run one after the other. A tick starts at its submit or when the tick before it was done, whichever is
  later; its time contains gaps inside the submission. A tick without a completion record counts as done at the next one.
- A guest wait ended by the fencing thread: only that thread's last chip wait before the wake is chip time on the path. An earlier
  fence inside the same guest wait passed while GPUBack still worked; its time belongs to `wait: ... (from GPUFencingThread)`:
  the commands were still on their way through GPU, GPUBack and the Vulkan worker.
- GPU thread: with CPU stamps its work between two records is measured; without them a gap under 0.85 ms counts as work (a guess).
Not known: what the stamps cost in a game (compare picture length with the timeline on and off); which part of unexplained is a
ready thread without a CPU.
With a log everything but the path is about its perf window only; without one about the last KEEP records.
Memory: the books read their part of the dump as arrays, the path a slice of RECORDS records (about 600 bytes each), so under 2 GB.
`DUMP --test` checks the tool on this dump; exit 1: failed. `waiting_times` in its answer says whether the books close.
"""

import argparse
import bisect
import collections
import json
import os
import re
import struct
import sys
import tempfile

import numpy as np

EV = ['None', 'ThreadRun', 'WaitBegin', 'WaitEnd', 'Signal', 'ThreadName', 'HleBegin', 'HleEnd',
      'HostBlockBegin', 'HostBlockEnd', 'GpfifoSubmit', 'GpuQueuePush', 'GpuCmdBegin', 'GpuCmdEnd',
      'GpuPendingBegin', 'GpuPendingEnd', 'VkFlush', 'VkSubmit', 'VkTickDone', 'FenceQueued',
      'FenceReleased', 'SyncptGuest', 'SyncptHost', 'SyncptPoll', 'PresentEnter', 'PresentWaited',
      'PresentComposited', 'PresentPaced', 'HostPresent', 'OcclReadWaitBegin', 'OcclReadWaitEnd',
      'AcquirePark', 'AcquireResume', 'BackIdleBegin', 'BackIdleEnd', 'HostWake',
      'XferRetryBegin', 'XferRetryEnd', 'CpuStamp']
E = {name: i for i, name in enumerate(EV)}
HOST_BLOCK = ['gpu-thread sync', 'host GPU wait', 'frame fence', 'buffer read (WaitReadTick)', 'query fence']
SYNC, VK_WAIT, READ_TICK = HOST_BLOCK[0], HOST_BLOCK[1], HOST_BLOCK[3]
# Other waits: (begin event, end event) -> name
WAIT_PAIRS = {('PresentEnter', 'PresentWaited'): 'present: frame fence', ('PresentComposited', 'PresentPaced'): 'present: vblank pacing',
              ('OcclReadWaitBegin', 'OcclReadWaitEnd'): 'query results for a macro'}
RETRY = 'cache lock retry'
RECORDS, PIECE, KEEP = 1_000_000, 100_000, 16_000_000  # records for the critical path, read at once, for the books without a log
LIMIT = 0.5  # ms per picture unexplained; more: NOT DECIDABLE
FENCE_WAKE = 1.5  # ms: a chip wait of the fencing thread that ended longer before the wake did not hold the waiter
# Nx2Perf::HostWait (EDEN_NX2_WAKE_STAMPS HostWake records).
HOST_WAIT = ['GPU thread queue pop', 'GPU thread semaphore park', 'back thread sleep',
             'GPU thread ring sleep', 'guest core pushed command', 'Vulkan worker', 'fencing thread']
# XferRetryEnd outcome (xfer_retry_* order).
XFER_OUTCOME = ['transferred', 'query refusal', 'image refusal', 'locks not got', 'buffer cache refusal']
CMD_KIND = ['none', 'submit list', 'flush', 'invalidate', 'flush+invalidate', 'tick', 'run', 'cpu read']
RESULT_TIMED_OUT = 0xEA01
# SleepThread requests up to this many ns are guest poll steps: 'poll, not attributable'.
SHORT_SLEEP_NS = 50_000
SVC = {0x0B: 'SleepThread', 0x18: 'WaitSynchronization', 0x1A: 'ArbitrateLock',
       0x1C: 'WaitProcessWideKeyAtomic', 0x21: 'SendSyncRequest', 0x22: 'SendSyncRequestWithUserBuffer',
       0x23: 'SendAsyncRequestWithUserBuffer', 0x34: 'WaitForAddress', 0x43: 'ReplyAndReceive',
       0x44: 'ReplyAndReceiveWithUserBuffer', 0x11: 'SignalEvent', 0x1B: 'ArbitrateUnlock',
       0x1D: 'SignalProcessWideKey', 0x35: 'SignalToAddress', 0x12: 'ClearEvent', 0x13: 'ResetSignal',
       0x2C: 'MapPhysicalMemory', 0x0A: 'ExitThread'}
IPC_SVCS = {0x21, 0x22, 0x23}
REC = np.dtype([('t', '<u8'), ('a', '<u8'), ('b', '<u8'), ('c', '<u4'), ('ev', '<u2'), ('host', '<u2')])


def svc_name(svc):
    return SVC.get(svc, f'svc{svc:#x}') if svc else 'no svc'


WAIT_NAMES = HOST_BLOCK + list(WAIT_PAIRS.values()) + [RETRY]


class Dump:
    """The dump as arrays, from 1 s before the log's perf window on. All times in ms since its first record; `drop` leaves records
    out (a control)."""

    def __init__(self, path, drop=None, log=None, everything=False):
        with open(path, 'rb') as file:
            assert file.read(8) == b'NX2FTL01', 'not a frame timeline dump'
            numer, denom, calib_t, calib_ns, self.count, self.head = struct.unpack('<6Q', file.read(48))
            file.seek(56 + self.count * REC.itemsize)
            text = file.read().decode('utf8', 'replace')
        self.path = path
        self.host_names, self.guest_names, self.obj_names, self.strings = {}, {}, {}, {}
        for line in text.splitlines():
            parts = line.split(' ', 2)
            if len(parts) < 3:
                parts.append('')
            kind, key, name = parts
            table = {'H': self.host_names, 'G': self.guest_names, 'O': self.obj_names,
                     'S': self.strings}.get(kind)
            if table is not None:
                table[int(key)] = name
        self.core_hosts = {}
        for h, name in self.host_names.items():
            if name.startswith('CPUCore_'):
                self.core_hosts[h] = int(name.split('_')[1])
        # Split GPU thread: 'GPU' is the front stage, 'GPUBack' the back (executes, signals).
        self.gpu_host = next((h for h, n in self.host_names.items() if n == 'GPU'), None)
        self.back_host = next((h for h, n in self.host_names.items() if n == 'GPUBack'), None)
        first = self.records(0, 10000)['t']
        self.t0 = int(first[first > 0].min())
        self.scale = numer / denom / 1e6
        self.calib = self.time(np.array([calib_t], '<u8'))[0], calib_ns  # the same moment here and in the log's mono_ns
        # Read in pieces; the records of one thread are in order, those of different threads only nearly.
        wanted = np.zeros(65536, bool)
        wanted[[1, 8, 9, 24, 33, 34, 36, 37, E['CpuStamp']] + [E[x] for pair in WAIT_PAIRS for x in pair]] = True
        by_host, self.piece_end = collections.defaultdict(list), []
        for at in range(0, self.count, PIECE):
            piece = self.records(at, PIECE)
            self.piece_end.append(float(self.time(piece['t'].max(keepdims=True))[0]))
            if not everything and (self.piece_end[-1] < log_window(self, log)[0] - 1000.0 if log else at < self.count - KEEP):
                continue
            piece = piece[wanted[piece['ev']]]
            if drop is not None:
                piece = piece[~drop(piece)]
            piece = piece[np.argsort(piece['host'], kind='stable')]
            for r in np.split(piece, np.flatnonzero(np.diff(piece['host'])) + 1):
                if len(r):
                    by_host[int(r['host'][0])].append(r)
        self.end = max(self.piece_end)
        self.runs, self.waits, self.cpu, self.back_idle, enters = {}, {}, {}, np.zeros((0, 2)), []
        for h in list(by_host):
            r = np.concatenate(by_host.pop(h))  # one thread, in its order
            ev = r['ev']
            s = r[ev == E['CpuStamp']]
            if len(s):
                self.cpu[h] = self.time(s['t']), s['a'] / 1e6
            if h in self.core_hosts:
                s = r[ev == E['ThreadRun']]
                t = self.time(s['t'])
                self.runs[h] = np.stack([t[:-1], t[1:]], 1)[s['b'][:-1] != 0]
            elif h == self.back_host:
                self.back_idle = self.pairs(r, E['BackIdleBegin'], E['BackIdleEnd'])[0]
            s = r[ev == E['PresentEnter']]
            enters.append(np.stack([self.time(s['t']), s['a'].astype(np.float64)], 1))
            self.waits[h] = self.table(r)
        self.presents = np.concatenate(enters)
        self.presents = self.presents[np.argsort(self.presents[:, 0])]  # (ms, present id)
        self._wait_cpu = {}

    def records(self, at, count):
        return np.fromfile(self.path, REC, min(count, self.count - at), offset=56 + at * REC.itemsize)

    def time(self, t):
        return (t.astype(np.int64) - self.t0) * self.scale

    def pairs(self, r, begin, end, key=None):
        """Begin and end records of one thread that follow each other: (n x 2 times, end records)."""
        r = r[(r['ev'] == begin) | (r['ev'] == end)]
        if key is not None:
            r = r[r['a'] == key]
        at = np.flatnonzero((r['ev'][:-1] == begin) & (r['ev'][1:] == end))
        return np.stack([self.time(r['t'][at]), self.time(r['t'][at + 1])], 1), r[at + 1]

    def table(self, r):
        """Every recorded wait of one thread, none inside another: (n x 2 times, index in WAIT_NAMES, tick or 0)."""
        rows = []
        for kind in range(len(HOST_BLOCK)):
            times, ends = self.pairs(r, E['HostBlockBegin'], E['HostBlockEnd'], kind)
            rows.append((times, np.full(len(times), kind), ends['b'] if kind in (1, 3) else np.zeros(len(times), '<u8')))
        for (begin, end), name in WAIT_PAIRS.items():
            times, ends = self.pairs(r, E[begin], E[end])
            rows.append((times, np.full(len(times), WAIT_NAMES.index(name)), ends['b'] if begin == 'OcclReadWaitBegin' else np.zeros(len(times), '<u8')))
        times, ends = self.pairs(r, E['XferRetryBegin'], E['XferRetryEnd'])
        times[:, 1] = np.minimum(times[:, 1], times[:, 0] + ends['b'] / 1e6)
        rows.append((times, np.full(len(times), WAIT_NAMES.index(RETRY)), np.zeros(len(times), '<u8')))
        times, names, ticks = (np.concatenate(x) for x in zip(*rows))
        order = np.lexsort((-times[:, 1], times[:, 0]))
        times, names, ticks = times[order], names[order], ticks[order]
        keep = times[:, 0] >= np.concatenate([[-1.0], np.maximum.accumulate(times[:, 1])[:-1]]) if len(times) else np.zeros(0, bool)
        return times[keep], names[keep], ticks[keep]

    def hname(self, host):
        return self.host_names.get(host, f'host{host}')

    def cpu_at(self, host, t):
        return np.interp(t, *self.cpu[host])

    def wait_cpu(self, host):
        if host not in self._wait_cpu:
            times = self.waits[host][0]
            self._wait_cpu[host] = cumulative(times, np.diff(self.cpu_at(host, times), axis=1)[:, 0])
        return self._wait_cpu[host]

    def running(self, host):
        """When the thread was not idle; None: its idle time has no records."""
        if host in self.core_hosts:
            return self.runs.get(host)
        if host == self.back_host and len(self.back_idle):
            edges = np.concatenate([[0.0], self.back_idle.reshape(-1), [self.end]]).reshape(-1, 2)
            return edges[edges[:, 1] > edges[:, 0]]
        return None

    def wait_time(self, host, name=None):
        """t -> ms in recorded waits (of one name) before t, as far as the thread was not idle."""
        times, names, _ = self.waits[host]
        if name is not None:
            times = times[names == WAIT_NAMES.index(name)]
        return cumulative(times, np.diff(cumulative(self.running(host))(times), axis=1)[:, 0] if len(times) else None)

    def books(self, host, edges, kernel_ms=None):
        """Between neighbouring edges: arrays (work, slept, spun, idle, unexplained). kernel_ms: CPU time from the log, one interval."""
        runs = self.running(host)
        if runs is None or (host not in self.cpu and kernel_ms is None):
            return None
        run, waits = np.diff(cumulative(runs)(edges)), np.diff(self.wait_time(host)(edges))
        if host in self.cpu:
            spun = np.diff(self.wait_cpu(host)(edges))
            work = np.diff(cumulative(runs, np.diff(self.cpu_at(host, runs), axis=1)[:, 0])(edges)) - spun
        else:
            spun = np.diff(self.wait_time(host, RETRY)(edges))  # the one wait known to spin all the time
            work = kernel_ms - spun
        return work, waits - spun, spun, np.diff(edges) - run, run - waits - work


class Timeline:
    """A slice of the dump in detail, for the critical path: its end, or from present id `first` on."""

    def __init__(self, dump, first=0):
        self.dump = dump
        for name in ('host_names', 'obj_names', 'strings', 'core_hosts', 'gpu_host', 'back_host'):
            setattr(self, name, getattr(dump, name))
        self.guest_names = dict(dump.guest_names)
        start = max(0, dump.count - RECORDS)
        at = dump.presents[dump.presents[:, 1] >= first, 0] if first else ()
        if len(at):  # from 100 ms before that present; the records are nearly in the order of time
            start = min(start, PIECE * int(np.searchsorted(np.maximum.accumulate(dump.piece_end), at[0] - 100.0)))
        recs = dump.records(start, RECORDS)
        recs = recs[recs['ev'] != 0]
        recs = recs[np.argsort(recs['t'], kind='stable')]
        self.ms, self.recs = dump.time(recs['t']), recs
        self.timing_hosts = {h for h, n in self.host_names.items() if n == 'HostTiming'}
        self.late_wakes = 0  # guest waits whose last chip wait ended more than FENCE_WAKE before the wake
        self.build()

    def done_index(self, tick):
        if tick is None:
            return None
        k = bisect.bisect_left(self.done_ticks, (tick, -1))
        return self.done_ticks[k][1] if k < len(self.done_ticks) else None

    def work(self, host, lo, hi):
        """CPU time outside the recorded waits in [lo, hi], None without stamps."""
        if host not in self.dump.cpu:
            return None
        whole, waits = self.dump.cpu_at(host, [lo, hi]), self.dump.wait_cpu(host)([lo, hi])
        return float(whole[1] - whole[0] - waits[1] + waits[0])

    def tname(self, tid):
        name = self.guest_names.get(tid, '')
        return f'{name or "unnamed"}[{tid}]'

    def hname(self, host):
        return self.host_names.get(host, f'host{host}')

    def objname(self, obj, type_ptr):
        if obj in self.obj_names:
            return self.obj_names[obj]
        return f'{self.strings.get(type_ptr, "object")}@{obj:#x}'

    def build(self):
        r, ms = self.recs, self.ms
        ev, a, b, c, host = r['ev'], r['a'], r['b'], r['c'], r['host']
        self.signals = collections.defaultdict(list)  # host -> [(ms, obj, type, tid)]
        self.hle = collections.defaultdict(list)      # host -> [[begin, end, name, cmd, client]]
        open_hle = {}
        self.client_hle = collections.defaultdict(list)  # client tid -> [hle record]
        self.cmds = []          # GPU thread: [begin, end, fence, kind]
        # By fence: with the GPU thread split the front records the begin and the back the end,
        # and the front pops further commands meanwhile.
        open_cmds = {}
        self.pending = []       # GPU thread pending intervals
        pending_start = None
        self.push = {}          # GPU thread fence -> (ms, host, kind)
        self.syncpt_guest = []  # (ms, id, value)
        self.presents = {}      # present id -> dict(phase -> ms), host
        self.vk_done = []       # (ms, tick)
        self.vk_submit = {}     # tick -> ms
        self.vk_flush = {}      # tick -> ms
        self.host_present = []
        self.host_waits = []    # HostWake: (end ms, site, blocked ms, notify-to-running ms or None)
        # XferRetry: host -> [(begin ms, retry end ms, call end ms, outcome)]
        self.xfer_retries = collections.defaultdict(list)
        open_retry = {}
        # Per guest thread state changes: (ms, kind, payload)
        changes = collections.defaultdict(list)
        names_ev = EV
        for i in range(len(r)):
            e = int(ev[i]); t = float(ms[i]); h = int(host[i])
            if e == 1:  # ThreadRun
                core, nxt, prv = int(a[i]), int(b[i]), int(c[i])
                if prv:
                    changes[prv].append((t, 'off', core))
                if nxt:
                    changes[nxt].append((t, 'on', core))
            elif e == 2:  # WaitBegin
                tid = int(a[i]); cc = int(c[i])
                changes[tid].append((t, 'wait', dict(svc=cc & 0xFF, dummy=bool(cc & 0x100),
                                                      x0=int(b[i]), x1=cc >> 16)))
            elif e == 3:  # WaitEnd
                tid = int(a[i]); bb = int(b[i])
                changes[tid].append((t, 'wake', dict(result=bb & 0xFFFFFFFF, wsvc=(bb >> 32) & 0xFF,
                                                      wdummy=bool((bb >> 40) & 1), wtid=int(c[i]),
                                                      whost=h)))
            elif e == 4:
                self.signals[h].append((t, int(a[i]), int(b[i]), int(c[i])))
            elif e == 6:
                rec = [t, None, self.strings.get(int(a[i]), '?'), int(b[i]), int(c[i]), h]
                open_hle[h] = rec
                self.hle[h].append(rec)
                self.client_hle[int(c[i])].append(rec)
            elif e == 7:
                rec = open_hle.pop(h, None)
                if rec is not None:
                    rec[1] = t
            elif e == 12:
                open_cmds[int(a[i])] = [t, None, int(a[i]), int(b[i])]
            elif e == 13:
                cmd = open_cmds.pop(int(a[i]), None)
                if cmd is not None:
                    cmd[1] = t
                    self.cmds.append(cmd)
            elif e == 14:
                pending_start = t
            elif e == 15:
                if pending_start is not None:
                    self.pending.append((pending_start, t))
                pending_start = None
            elif e == 11:
                self.push[int(a[i])] = (t, h, int(b[i]))
            elif e == 21:
                self.syncpt_guest.append((t, int(a[i]), int(b[i])))
            elif e in (24, 25, 26, 27):
                p = self.presents.setdefault(int(a[i]), {'host': h, 'id': int(a[i])})
                p[names_ev[e]] = t
                if e == 24:
                    p['fence'] = (int(b[i]), int(c[i]))
            elif e == 18:
                self.vk_done.append((t, int(a[i])))
            elif e == 17:
                self.vk_submit[int(a[i])] = t
            elif e == 16:
                self.vk_flush[int(a[i])] = t
            elif e == 28:
                self.host_present.append(t)
            elif e == 35:  # HostWake
                self.host_waits.append((t, int(a[i]), int(b[i]) / 1e6,
                                        int(c[i]) / 1e6 if int(c[i]) else None))
            elif e == 36:  # XferRetryBegin
                open_retry[h] = t
            elif e == 37:  # XferRetryEnd
                start = open_retry.pop(h, None)
                if start is not None:
                    self.xfer_retries[h].append((start, min(t, start + int(b[i]) / 1e6), t,
                                                 int(a[i])))
        self.cmds.sort()
        # Split commands overlap (begin on the front, end on the back): busy is their union.
        self.cmd_busy = []
        for begin, end, *_ in self.cmds:
            if self.cmd_busy and begin <= self.cmd_busy[-1][1]:
                self.cmd_busy[-1][1] = max(self.cmd_busy[-1][1], end)
            else:
                self.cmd_busy.append([begin, end])
        lo, hi = float(ms[0]), float(ms[-1])
        part = lambda x: x[(x[:, 1] > lo) & (x[:, 0] < hi)]
        self.back_idle = [tuple(x) for x in part(self.dump.back_idle).tolist()]
        self.back_idle_starts = [x[0] for x in self.back_idle]
        self.waits = {}  # host -> [(begin, end, name, tick or None)]
        for h, (times, names, ticks) in self.dump.waits.items():
            at = (times[:, 1] > lo) & (times[:, 0] < hi)
            self.waits[h] = [(a, b, WAIT_NAMES[k], tick or None) for (a, b), k, tick in zip(times[at].tolist(), names[at].tolist(), ticks[at].tolist())]
        self.wait_starts = {h: [x[0] for x in v] for h, v in self.waits.items()}
        self.xfer_retry_starts = {h: [x[0] for x in v] for h, v in self.xfer_retries.items()}
        for h in self.hle:
            self.hle[h] = [x for x in self.hle[h] if x[1] is not None]
        self.hle_starts = {h: [x[0] for x in v] for h, v in self.hle.items()}
        for tid in self.client_hle:
            self.client_hle[tid] = sorted((x for x in self.client_hle[tid] if x[1] is not None),
                                          key=lambda x: x[0])
        self.client_starts = {tid: [x[0] for x in v] for tid, v in self.client_hle.items()}
        self.sig_times = {h: [x[0] for x in v] for h, v in self.signals.items()}
        self.cmd_starts = [x[0] for x in self.cmds]
        self.gpu_times = ms[host == self.gpu_host].tolist() if self.gpu_host is not None else []
        self.vk_done.sort()
        # One completion record can stand for several ticks (the observer sees the newest): a tick was done at the first record
        # of its own or a later tick.
        self.done_ticks = sorted((tick, i) for i, (_, tick) in enumerate(self.vk_done))
        self.fence_host = next((h for h, n in self.host_names.items() if n == 'GPUFencingThread'), None)
        self.host_of_core = {core: h for h, core in self.core_hosts.items()}
        self.push_list = sorted((v[0], f, v[1], v[2]) for f, v in self.push.items())
        self.push_times = [x[0] for x in self.push_list]
        self.sp_times = [x[0] for x in self.syncpt_guest]
        # Segments per guest thread: [start, end, state, info]; state RUN/READY/WAIT/UNKNOWN.
        self.segs = {}
        self.run_on = collections.defaultdict(list)  # core -> [(start, end, tid)]
        for tid, ch in changes.items():
            segs = []
            on_cpu = None   # unknown until the first event says
            waiting = None
            wait_info = None
            last = ch[0][0]

            def state():
                if waiting:
                    return 'WAIT'
                if on_cpu is None and waiting is None:
                    return 'UNKNOWN'
                if on_cpu:
                    return 'RUN'
                return 'READY' if waiting is False else 'UNKNOWN'

            core = None
            for t, kind, payload in ch:
                if t > last:
                    segs.append([last, t, state(), wait_info if waiting else None, core])
                last = t
                if kind == 'on':
                    on_cpu = True; core = payload
                    if waiting is None:
                        waiting = False
                elif kind == 'off':
                    on_cpu = False
                elif kind == 'wait':
                    waiting = True
                    wait_info = dict(payload)
                    wait_info['start'] = t
                elif kind == 'wake':
                    if waiting and wait_info is not None:
                        wait_info.update(payload)
                        wait_info['end'] = t
                        # Close the wait segment at the wake.
                    waiting = False
                    if on_cpu is None:
                        on_cpu = False
            # Merge consecutive same-state segments (except separate waits).
            merged = []
            for s in segs:
                if merged and merged[-1][2] == s[2] and s[2] != 'WAIT' and merged[-1][1] == s[0]:
                    merged[-1][1] = s[1]
                elif merged and s[2] == 'WAIT' and merged[-1][2] == 'WAIT' and merged[-1][3] is s[3]:
                    merged[-1][1] = s[1]
                else:
                    merged.append(s)
            self.segs[tid] = merged
            for s in merged:
                if s[2] == 'RUN' and s[4] is not None:
                    self.run_on[s[4]].append((s[0], s[1], tid))
        self.seg_starts = {tid: [s[0] for s in v] for tid, v in self.segs.items()}
        for core in self.run_on:
            self.run_on[core].sort()
        self.run_on_starts = {core: [x[0] for x in v] for core, v in self.run_on.items()}
        # HLE service threads run on the cores: name them by the services they handled.
        served = collections.defaultdict(collections.Counter)
        for h, recs in self.hle.items():
            core = self.core_hosts.get(h)
            if core is None:
                continue
            for rec in recs:
                tid = self.running_on_core(core, rec[0])
                if tid is not None:
                    served[tid][rec[2]] += 1
        for tid, names in served.items():
            if not self.guest_names.get(tid) or self.guest_names[tid].startswith('hle-service'):
                self.guest_names[tid] = 'hle:' + '+'.join(n for n, _ in names.most_common(2))

    def seg_at(self, tid, t):
        """Segment of tid with start < t <= end."""
        starts = self.seg_starts.get(tid)
        if not starts:
            return None
        i = bisect.bisect_left(starts, t) - 1
        if i < 0:
            return None
        s = self.segs[tid][i]
        return s if s[1] >= t - 1e-9 else None

    def signal_before(self, host, t, window=2.0):
        times = self.sig_times.get(host)
        if not times:
            return None
        i = bisect.bisect_right(times, t) - 1
        if i >= 0 and t - times[i] <= window:
            return self.signals[host][i]
        return None

    def hle_around(self, host, t):
        starts = self.hle_starts.get(host)
        if not starts:
            return None
        i = bisect.bisect_right(starts, t) - 1
        if i >= 0 and self.hle[host][i][1] >= t:
            return self.hle[host][i]
        return None

    def running_on_core(self, core, t):
        starts = self.run_on_starts.get(core)
        if not starts:
            return None
        i = bisect.bisect_right(starts, t) - 1
        if i >= 0 and self.run_on[core][i][1] >= t:
            return self.run_on[core][i][2]
        return None

    def present_in(self, host, hb, he):
        if not hasattr(self, '_pres_idx'):
            self._pres_idx = sorted((v['PresentEnter'], v['host'], pid) for pid, v in self.presents.items()
                                    if 'PresentEnter' in v)
            self._pres_starts = [x[0] for x in self._pres_idx]
        i = bisect.bisect_left(self._pres_starts, hb)
        # By time only: HLE service threads are guest-core fibers and can change cores.
        if i < len(self._pres_idx) and self._pres_idx[i][0] <= he:
            return self.presents[self._pres_idx[i][2]]
        return None

    def client_hle_in(self, tid, start, end):
        """The first HLE request of client tid that began inside [start, end]."""
        starts = self.client_starts.get(tid)
        if not starts:
            return None
        i = bisect.bisect_left(starts, start - 1e-6)
        if i < len(starts) and starts[i] <= end:
            return self.client_hle[tid][i]
        return None

    def in_pending(self, t):
        if not hasattr(self, '_pend_starts'):
            self._pend_starts = [x[0] for x in self.pending]
        i = bisect.bisect_right(self._pend_starts, t) - 1
        return i >= 0 and self.pending[i][1] >= t

    def waits_in(self, host, lo, hi):
        """The recorded waits of host inside [lo, hi], cut to it, latest first."""
        waits, out = self.waits.get(host, []), []
        k = bisect.bisect_left(self.wait_starts.get(host, []), hi) - 1
        while k >= 0 and waits[k][1] > lo:
            out.append((max(waits[k][0], lo), min(waits[k][1], hi), *waits[k][2:]))
            k -= 1
        return out

    def block_overlap(self, host, lo, hi, name):
        """Time host spent in the recorded wait `name` inside [lo, hi]."""
        return sum(b - a for a, b, x, _ in self.waits_in(host, lo, hi) if x == name)

    def xfer_retry_overlap(self, host, lo, hi):
        """Time host spent retrying the cache locks inside [lo, hi], by XferRetryEnd outcome."""
        lst = self.xfer_retries.get(host, [])
        i = max(0, bisect.bisect_left(self.xfer_retry_starts.get(host, []), lo) - 1)
        out = collections.Counter()
        while i < len(lst) and lst[i][0] < hi:
            r0, r1, _, outcome = lst[i]
            i += 1
            if r1 > lo:
                out[outcome] += min(r1, hi) - max(r0, lo)
        return out

    def cmd_at(self, t):
        i = bisect.bisect_right(self.cmd_starts, t) - 1
        if i >= 0 and self.cmds[i][1] >= t - 1e-9:
            return i
        return None


def cumulative(x, gain=None):
    """t -> the part before t of sorted, separate intervals (n x 2), in ms or in `gain` per interval."""
    if not len(x):
        return lambda t: np.zeros(np.shape(t))
    y = np.zeros(2 * len(x))
    y[1::2] = x[:, 1] - x[:, 0] if gain is None else gain
    edges, y = x.reshape(-1), np.cumsum(y)
    return lambda t: np.interp(t, edges, y)


def overlap(intervals, lo, hi):
    total = 0.0
    for s, e, *_ in intervals:
        if e <= lo or s >= hi:
            continue
        total += min(e, hi) - max(s, lo)
    return total


def sorted_overlap(intervals, starts, lo, hi):
    """overlap() for sorted, disjoint intervals with their start list."""
    i = max(0, bisect.bisect_left(starts, lo) - 1)
    total = 0.0
    while i < len(intervals) and intervals[i][0] < hi:
        s, e = intervals[i][0], intervals[i][1]
        i += 1
        if e > lo:
            total += min(e, hi) - max(s, lo)
    return total


def merge(intervals):
    out = []
    for s, e in sorted(intervals):
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return out


def intersect(a, b):
    """Intersection of two sorted, disjoint interval lists."""
    i = j = 0
    out = []
    while i < len(a) and j < len(b):
        s, e = max(a[i][0], b[j][0]), min(a[i][1], b[j][1])
        if e > s:
            out.append([s, e])
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return out


class Walker:
    def __init__(self, tl, out, steps, poll_id=None, back_waits=None):
        self.tl, self.out, self.steps, self.poll_id = tl, out, steps, poll_id
        # Critical-path waits signalled by the split back thread: (tid, wait start, wake, lo, t).
        self.back_waits = back_waits

    def add(self, cat, dur, note=None):
        if dur == 0:
            return
        self.out[cat] += dur
        if self.steps is not None:
            self.steps.append((cat, dur, note))

    def on_run(self, tid, seg, lo, t):
        """Critical-path RUN interval [lo, t] of tid (seg its segment); --classify hooks it."""

    def on_ready(self, tid, seg, lo, t):
        """Critical-path READY interval [lo, t] of tid; --classify hooks it."""

    def gpu_split(self, lo, hi, label):
        """GPU thread time in [lo, hi]: processing, blocked on the host GPU, pending, idle."""
        tl = self.tl
        if hi <= lo:
            return
        vk = sum(b - a for a, b, *_ in tl.waits_in(tl.gpu_host, lo, hi))
        pend = overlap(tl.pending, lo, hi)
        busy = overlap(tl.cmd_busy, lo, hi)
        busy_net = max(0.0, busy - vk - pend)
        idle = max(0.0, (hi - lo) - busy)
        self.add(f'GPU thread processing ({label})', busy_net)
        self.add(f'host GPU execution (GPU thread blocked, {label})', min(vk, busy))
        self.add(f'GPU thread waits on guest semaphore ({label})', min(pend, busy))
        self.add(f'GPU thread idle ({label})', idle)

    # The GPU thread records something at least every ~0.7 ms while it works (flushes, fences,
    # syncpoints). In its pending-channel loop it sleeps 1 ms between polls when nothing resumes:
    # a gap of 0.85-1.3 ms inside a pending interval is such a sleep, a longer one is idle.
    GAP = 0.85
    SLEEP_GAP = 1.3

    def host_gpu(self, lo, hi, tick, who):
        """A wait for `tick` of the host GPU in [lo, hi]."""
        tl = self.tl
        if hi <= lo:
            return
        submit, k = tl.vk_submit.get(tick), tl.done_index(tick)
        if submit is None or k is None:
            self.add(f'host GPU: tick without submit or completion record ({who})', hi - lo)
            return
        done = min(tl.vk_done[k][0], hi)  # its observer can write the completion after the waiter woke
        start = min(max(submit, tl.vk_done[k - 1][0]) if k > 0 else submit, done)
        cuts = [lo, min(max(submit, lo), hi), min(max(start, lo), hi), min(max(done, lo), hi), hi]
        for name, a, b in zip(('not submitted yet', 'queued behind earlier GPU work', 'GPU time of the awaited work',
                               'after the GPU was done'), cuts, cuts[1:]):
            self.add(f'host GPU: {name} ({who})', b - a)

    def recorded(self, lo, hi, name, tick, who):
        """One entry of the table of waits, cut to [lo, hi]."""
        if tick is not None:
            self.host_gpu(lo, hi, tick, who if name == VK_WAIT else f'{who}, {name}')
        else:
            self.add(f'{who} waits: {name}', hi - lo)

    def other_wait(self, lo, hi, host, label, note):
        """A wait ended by GPUBack or the fencing thread: its parts blocked on the host GPU split, the rest under `label`."""
        tl, rest = self.tl, hi - lo
        waits = tl.waits_in(host, lo, hi)
        if host == tl.fence_host:
            # It passes its fences in their order while GPUBack still records: only the last one held the waiter.
            last = [w for w in waits if w[2] == VK_WAIT][:1]
            waits = [w for w in last if hi - w[1] <= FENCE_WAKE]
            tl.late_wakes += len(last) - len(waits)
        for a, b, name, tick in waits:
            self.recorded(a, b, name, tick, tl.hname(host))
            rest -= b - a
        self.add(label, rest, note)

    def gpu_walk(self, w, floor, back_tid):
        """Back along the GPU thread from a signal it made at w. Blocked on the host GPU, busy (CPU
        time; without stamps a record at most GAP ms earlier), in a pending-channel sleep, or idle; idle ends the GPU part: at the work's push when
        one came in during the idle gap (continue on the pushing guest thread), else on back_tid
        (the waiter) at the start of the gap. Returns (tid, t)."""
        tl = self.tl
        t = w
        while t > floor + 1e-9:
            now = tl.waits_in(tl.gpu_host, max(t - 1e-6, floor), t)
            if now and now[0][1] >= t - 1e-9:
                a, b, name, tick = tl.waits_in(tl.gpu_host, floor, t)[0]
                self.recorded(a, b, name, tick, 'GPU')
                t = a
                continue
            k = bisect.bisect_left(tl.gpu_times, t - 1e-6) - 1
            prev = tl.gpu_times[k] if k >= 0 else floor
            work, p0 = tl.work(tl.gpu_host, max(prev, floor), t), max(prev, floor)
            q = bisect.bisect_right(tl.push_times, t) - 1
            starved = (q >= 0 and tl.push_list[q][0] > prev) or tl.in_pending(prev)
            if (t - prev <= self.GAP) if work is None else (work >= 0.5 * (t - p0) or not starved):
                self.add('GPU thread processing', t - p0 if work is None else work)
                if work is not None:
                    self.add('GPU thread: no CPU time, no record', t - p0 - work)
                t = p0
                continue
            if t - prev <= self.SLEEP_GAP and tl.in_pending(prev):
                p0 = max(prev, floor)
                self.add('GPU thread pending-channel sleep (1 ms poll for a guest semaphore)', t - p0)
                t = p0
                continue
            # Idle gap (prev, t): was it waiting for a push?
            q = bisect.bisect_right(tl.push_times, t) - 1
            if q >= 0 and tl.push_list[q][0] > prev:
                p, fence, phost, kind = tl.push_list[q]
                self.add('GPU thread wake after push', t - max(p, floor))
                if p <= floor:
                    return back_tid, floor
                if phost in tl.core_hosts:
                    tid = tl.running_on_core(tl.core_hosts[phost], p)
                    if tid is not None:
                        if self.steps is not None:
                            self.steps.append(('jump', 0, f'GPU work ({CMD_KIND[kind]}) pushed by {tl.tname(tid)} at {p:.3f}'))
                        return tid, p
                return back_tid, p
            self.add('GPU thread idle/pending poll (no push)', t - max(prev, floor))
            return back_tid, max(prev, floor)
        return back_tid, floor

    def ipc(self, tid, seg, lo, t):
        """An IPC wait answered by an HLE service."""
        tl = self.tl
        start, end = seg[0], seg[1]
        hle = tl.client_hle_in(tid, start, end)
        if hle is None:
            self.add('IPC wait (no HLE record)', t - lo)
            return
        hb, he, name, cmd, _, host = hle
        clip = lambda x: min(max(x, lo), t)
        self.add('IPC request latency', clip(hb) - clip(start))
        self.add('IPC reply latency', clip(end) - clip(he))
        if name == 'nx2:vi2' and cmd == 229:
            pres = tl.present_in(host, hb, he)
            if pres is not None and all(k in pres for k in ('PresentEnter', 'PresentWaited', 'PresentComposited', 'PresentPaced')):
                pe, pw, pc, pp = (pres[k] for k in ('PresentEnter', 'PresentWaited', 'PresentComposited', 'PresentPaced'))
                self.add('present: HLE dispatch', clip(pe) - clip(hb))
                self.gpu_split(clip(pe), clip(pw), 'present fence wait')
                self.add('present: composite request', clip(pc) - clip(pw))
                self.add('present: vblank pacing', clip(pp) - clip(pc))
                self.add('present: stats/reply', clip(he) - clip(pp))
                return
        # Generic service: carve out host blocks.
        inner = clip(he) - clip(hb)
        for a, b, wait, _ in tl.waits_in(host, clip(hb), clip(he)):
            if wait == SYNC:
                self.gpu_split(a, b, f'HLE {name} sync')
            else:
                self.add(f'HLE {name}#{cmd}: {wait}', b - a)
            inner -= b - a
        self.add(f'HLE {name}#{cmd}', max(0.0, inner))

    def walk(self, tid, t, floor, limit=20000):
        tl = self.tl
        n = 0
        while t > floor + 1e-9 and n < limit:
            n += 1
            seg = tl.seg_at(tid, t)
            if seg is None:
                self.add('no data', t - floor)
                return
            start, end, state, info, core = seg
            lo = max(start, floor)
            who = tl.tname(tid)
            if state == 'RUN':
                if t > lo:
                    self.on_run(tid, seg, lo, t)
                rest, host = t - lo, tl.host_of_core.get(core)
                for a, b, name, tick in tl.waits_in(host, lo, t):  # its core stood in the emulator meanwhile
                    self.recorded(a, b, name, tick, 'guest core')
                    rest -= b - a
                work = tl.work(host, lo, t)
                if work is None:
                    self.add(f'guest core, CPU or a wait without a record: {who}', rest, f'{who} ran {rest:.3f} ms')
                else:
                    self.add(f'guest CPU: {who}', work, f'{who} worked {work:.3f} ms')
                    self.add('guest core: no CPU time, no record', rest - work)
                t = lo
                continue
            if state in ('READY', 'UNKNOWN'):
                if state == 'READY' and t > lo:
                    self.on_ready(tid, seg, lo, t)
                self.add('scheduler: runnable, not on a core' if state == 'READY' else 'unknown state', t - lo)
                t = lo
                continue
            # WAIT
            info = info or {}
            svc = info.get('svc', 0)
            wake = info.get('end')
            whost = info.get('whost')
            wtid = info.get('wtid', 0)
            result = info.get('result', 0)
            if wake is None:
                self.add(f'wait without wake ({svc_name(svc)})', t - lo)
                t = lo
                continue
            if svc in IPC_SVCS or (info.get('wdummy') and tl.client_hle_in(tid, start, end)):
                self.ipc(tid, seg, lo, t)
                t = lo
                continue
            sig = tl.signal_before(whost, wake, 0.2) if whost is not None and svc in (0, 0x18) else None
            if sig:
                obj = tl.objname(sig[1], sig[2])
            elif svc in (0x1A, 0x1C):
                obj = f'mutex/condvar (tag {info.get("x1", 0):#x})'
            else:
                obj = f'{svc_name(svc)} {info.get("x0", 0):#x}'
            wname = tl.hname(whost) if whost is not None else '?'
            if svc == 0x0B and 0 < info.get('x0', 0) <= SHORT_SLEEP_NS:
                # A short sleep (x0: the requested ns) is a guest poll step (the job workers poll
                # with 20 us sleeps): its time belongs to whatever the poll waits for, which the
                # timeline does not show.
                self.add('poll, not attributable (SleepThread <= 50 us)', t - lo,
                         f'{who} sleep-polled {info["x0"] / 1000:.0f} us, slept {t - lo:.3f} ms')
                t = lo
                continue
            if svc == 0x0B and self.poll_id is not None:
                # A sleep-poll loop on a syncpoint: did the polled syncpoint move during this sleep?
                k = bisect.bisect_right(tl.sp_times, min(wake, t)) - 1
                while k >= 0 and tl.syncpt_guest[k][0] > start and tl.syncpt_guest[k][1] != self.poll_id:
                    k -= 1
                if k >= 0 and tl.syncpt_guest[k][0] > start:
                    inc = tl.syncpt_guest[k][0]
                    self.add('syncpoint observe latency (0.5 ms poll + 1 ms guest sleep)', t - max(inc, lo))
                    if self.steps is not None:
                        self.steps.append(('note', 0, f'{who} sleep-polled syncpoint {self.poll_id}: incremented by the GPU thread at {inc:.3f}, seen at {t:.3f}'))
                    if inc > lo:
                        tid, t = self.gpu_walk(inc, floor, tid)
                    else:
                        t = lo
                    continue
            if result == RESULT_TIMED_OUT or (whost in tl.timing_hosts and svc == 0x0B):
                self.add(f'timer: {svc_name(svc)} timeout', t - lo, f'{who} slept/timed out {t - lo:.3f} ms')
                t = lo
                continue
            if not info.get('wdummy') and wtid and wtid != tid and whost in tl.core_hosts:
                if self.steps is not None:
                    self.steps.append(('jump', 0, f'{who} waited {wake - lo:.3f} ms in {svc_name(svc)} on {obj}, '
                                                  f'woken by {tl.tname(wtid)} ({svc_name(info.get("wsvc", 0))}) at {wake:.3f}'))
                tid, t = wtid, min(wake, t)
                continue
            if whost == tl.gpu_host:
                if self.steps is not None:
                    self.steps.append(('note', 0, f'{who} waited {t - lo:.3f} ms on {obj}, signalled by the GPU thread at {wake:.3f}'))
                tid, t = self.gpu_walk(min(wake, t), floor, tid)
                continue
            if whost in tl.timing_hosts:
                if sig and 'SyncptNotify' in obj:
                    k = bisect.bisect_right(tl.sp_times, wake) - 1
                    inc = tl.syncpt_guest[k][0] if k >= 0 else lo
                    self.add('syncpoint poll latency (CoreTiming 500 us poll)', min(wake, t) - max(inc, lo))
                    if self.steps is not None:
                        self.steps.append(('note', 0, f'{who} waited {t - lo:.3f} ms on the syncpoint notify event; '
                                                      f'GPU thread incremented at {inc:.3f}, poll signalled at {wake:.3f}'))
                    if inc > lo:
                        tid, t = self.gpu_walk(inc, floor, tid)
                        continue
                    t = lo
                    continue
                self.add(f'timer event: {obj}', t - lo, f'{who} waited {t - lo:.3f} ms on {obj} (CoreTiming)')
                t = lo
                continue
            if whost == tl.back_host and self.back_waits is not None:
                self.back_waits.append((tid, start, wake, lo, t))
            note = f'{who} waited {t - lo:.3f} ms in {svc_name(svc)} on {obj}, signalled by {wname}'
            if whost is not None and whost in (tl.back_host, tl.fence_host):
                self.other_wait(lo, t, whost, f'wait: {obj} (from {wname})', note)
            else:
                self.add(f'wait: {obj} (from {wname})', t - lo, note)
            t = lo
        if n >= limit:
            self.add('walk limit', t - floor)


READY_BUCKETS = [(0.02, 'lt20us'), (0.05, 'lt50us'), (0.1, 'lt100us'), (0.25, 'lt250us'),
                 (0.5, 'lt500us'), (1.0, 'lt1ms'), (float('inf'), 'ge1ms')]


class ClassifyWalker(Walker):
    """Walker that also sorts the path's RUN and READY time by the host side of its core."""

    def __init__(self, tl, out, steps, poll_id, acc, back_waits=None):
        super().__init__(tl, out, steps, poll_id, back_waits)
        self.acc = acc

    def on_run(self, tid, seg, lo, t):
        tl, acc = self.tl, self.acc
        host = acc['host_of_core'].get(seg[4])
        acc['run']['RUN total'] += t - lo
        acc['run']['  blocked in GPU-thread sync'] += tl.block_overlap(host, lo, t, SYNC)
        acc['run']['  blocked in host GPU wait'] += tl.block_overlap(host, lo, t, VK_WAIT)
        retry = tl.xfer_retry_overlap(host, lo, t)
        acc['run']['  in transfer cache-lock retry'] += sum(retry.values())
        acc['xfer_path'].update(retry)

    def on_ready(self, tid, seg, lo, t):
        tl, acc = self.tl, self.acc
        dur = t - lo
        acc['ready_n'] += 1
        acc['ready_hist'][next(name for limit, name in READY_BUCKETS if dur < limit)] += dur
        acc['ready_thr'][tl.guest_names.get(tid, '?')] += dur
        # The core it runs on next: what kept that core from running it.
        segs = tl.segs[tid]
        i = bisect.bisect_left(tl.seg_starts[tid], seg[0])
        core = next((s[4] for s in segs[i + 1:i + 4] if s[2] == 'RUN'), None)
        ready = acc['ready']
        if core is None:
            ready['no next core'] += dur
            return
        host = acc['host_of_core'].get(core)
        runs, starts = tl.run_on[core], tl.run_on_starts[core]
        j = max(0, bisect.bisect_left(starts, lo) - 2)
        other = 0.0
        while j < len(runs) and runs[j][0] < t:
            a, e, x = runs[j]
            j += 1
            if e <= lo or x == tid:
                continue
            d = min(e, t) - max(a, lo)
            other += d
            acc['ready_who'][tl.guest_names.get(x, '?')] += d
        sync = tl.block_overlap(host, lo, t, SYNC)
        vk = tl.block_overlap(host, lo, t, VK_WAIT)
        ready['core runs another guest thread'] += other
        ready['  of which that core blocked in GPU-thread sync'] += min(sync, other)
        ready['  of which that core blocked in host GPU wait'] += min(vk, other)
        ready['core has no running thread (idle/switching)'] += max(0.0, dur - other)
        ready['  of which host block (sync) while no thread'] += max(0.0, min(sync, dur) - min(sync, other))


def new_classify_acc(tl):
    return {'host_of_core': {c: h for h, c in tl.core_hosts.items()}, 'ready_n': 0,
            'run': collections.Counter(), 'ready': collections.Counter(),
            'ready_hist': collections.Counter(), 'ready_thr': collections.Counter(),
            'ready_who': collections.Counter(), 'push_kinds': collections.Counter(),
            'xfer_path': collections.Counter()}


def cmd_kind(kind):
    return CMD_KIND[kind] if kind < len(CMD_KIND) else str(kind)


def classify_steps(acc, steps):
    """Critical-path 'GPU thread wake after push' time by the kind of the pushed command."""
    for i, st in enumerate(steps):
        if st[0] != 'GPU thread wake after push':
            continue
        nxt = steps[i + 1] if i + 1 < len(steps) else None
        kind = 'waiter/unknown'
        if nxt and nxt[0] == 'jump' and nxt[2] and '(' in nxt[2]:
            kind = nxt[2].split('(')[1].split(')')[0]
        acc['push_kinds'][kind] += st[1]


def print_classify(tl, acc, frames, ready_total):
    n = len(frames)
    w0, w1 = frames[0][1], frames[-1][2]
    pct = lambda d: f'{np.percentile(d, 50) * 1000:.0f}/{np.percentile(d, 95) * 1000:.0f}'
    print('\nclassify: critical path by host state (ms/frame)')
    print(f'  READY {ready_total / n:.2f} in {acc["ready_n"] / n:.1f} segments')
    for k, v in acc['ready'].items():
        print(f'    {k:<55} {v / n:.3f}')
    print('  READY by segment length:',
          {name: round(acc['ready_hist'][name] / n, 3) for _, name in READY_BUCKETS})
    print('  READY, other thread on the target core:',
          [(k, round(v / n, 3)) for k, v in acc['ready_who'].most_common(8)])
    print('  READY, waiting thread:', [(k, round(v / n, 3)) for k, v in acc['ready_thr'].most_common(8)])
    for k, v in acc['run'].items():
        print(f'  {k:<40} {v / n:.3f}')
    print('  GPU thread wake after push by pushed kind:',
          {k: round(v / n, 3) for k, v in acc['push_kinds'].most_common()})

    print('\nclassify: vCPU host blocks in GPU-thread sync (window)')
    for core in sorted(acc['host_of_core']):
        host = acc['host_of_core'][core]
        d = [b1 - b0 for b0, b1, k, _ in tl.waits.get(host, []) if k == SYNC and b0 >= w0 and b1 <= w1]
        if d:
            print(f'  core {core}: {len(d) / n:.1f}/frame {sum(d) / n:.3f} ms/frame '
                  f'{100 * sum(d) / (w1 - w0):.1f} % of wall, mean {1000 * sum(d) / len(d):.0f} us, '
                  f'p50/p95 {pct(d)} us')

    # Host GPU waits of the non-vCPU threads (the back's is the macro readback) and how much of
    # the vCPUs' sync blocks they cover: no thread serves the ordered reads while they last.
    waits = sorted((b0, b1, tl.hname(h)) for h, v in tl.waits.items() if h not in tl.core_hosts
                   for b0, b1, k, _ in v if k == VK_WAIT and b0 >= w0 and b1 <= w1)
    by_host = collections.defaultdict(list)
    for b0, b1, name in waits:
        by_host[name].append(b1 - b0)
    print('\nclassify: host GPU waits of non-vCPU threads')
    for name, d in by_host.items():
        long = [x for x in d if x > 1.0]
        print(f'  {name}: {len(d) / n:.2f}/frame {sum(d) / n:.3f} ms/frame, mean {1000 * sum(d) / len(d):.0f} us, '
              f'p50/p95 {pct(d)} us; >1 ms {len(long) / n:.2f}/frame {sum(long) / n:.3f} ms/frame')
    # The fencing thread waits on every submission; only the threads that serve commands count.
    long_waits = [(b0, b1) for b0, b1, name in waits if b1 - b0 > 1.0 and name != 'GPUFencingThread']
    lw_starts = [x[0] for x in long_waits]

    def covered(lo, hi):
        i = max(0, bisect.bisect_left(lw_starts, lo) - 1)
        total = 0.0
        while i < len(long_waits) and long_waits[i][0] < hi:
            b0, b1 = long_waits[i]
            i += 1
            if b1 > lo:
                total += min(b1, hi) - max(b0, lo)
        return total

    tot, cnt = collections.Counter(), collections.Counter()
    for host in tl.core_hosts:
        for b0, b1, k, _ in tl.waits.get(host, []):
            if k != SYNC or b0 < w0 or b1 > w1:
                continue
            d = b1 - b0
            cls = 'long(>1ms)' if d > 1.0 else 'mid(0.3-1ms)' if d > 0.3 else 'short(<0.3ms)'
            o = covered(b0, b1)
            tot[cls] += d
            cnt[cls] += 1
            tot[cls + ' under a long non-vCPU host GPU wait'] += o
            if d > 1.0 and o > 0.5 * d:
                cnt['long with >50% under it'] += 1
    print('  vCPU GPU-thread-sync blocks, all cores (ms/frame):')
    for k in sorted(tot):
        print(f'    {k:<60} {tot[k] / n:.3f}')
    print('    counts/frame:', {k: round(v / n, 2) for k, v in sorted(cnt.items())})

    pushes = [x for x in tl.push_list if w0 <= x[0] <= w1]
    kinds = collections.Counter(cmd_kind(x[3]) for x in pushes)
    print('\nclassify: GPU thread pushes per frame by kind:', {k: round(v / n, 2) for k, v in kinds.most_common()})
    begin_by_fence = {c[2]: c[0] for c in tl.cmds}
    lat = collections.defaultdict(list)
    for p, fence, _, kind in pushes:
        if fence in begin_by_fence:
            lat[cmd_kind(kind)].append(begin_by_fence[fence] - p)
    for k, d in lat.items():
        print(f'  push->pop latency {k}: {len(d) / n:.1f}/frame mean {1000 * sum(d) / len(d):.0f} us, '
              f'p50/p95 {pct(d)} us, {sum(d) / n:.3f} ms/frame')

    # EDEN_NX2_WAKE_STAMPS: blocking host waits by site, ended inside the window.
    waits = [x for x in tl.host_waits if w0 <= x[0] <= w1]
    if waits:
        print('\nclassify: blocking host waits by site (EDEN_NX2_WAKE_STAMPS; blocked, notify->running)')
        for site in sorted({x[1] for x in waits}):
            name = HOST_WAIT[site] if site < len(HOST_WAIT) else f'site {site}'
            blocked = [x[2] for x in waits if x[1] == site]
            woken = [x[3] for x in waits if x[1] == site and x[3] is not None]
            line = (f'  {name}: {len(blocked) / n:.1f}/frame, blocked {sum(blocked) / n:.3f} ms/frame '
                    f'mean {1000 * sum(blocked) / len(blocked):.0f} us p50/p95 {pct(blocked)} us')
            if woken:
                line += (f'; notified {len(woken) / n:.1f}/frame, notify->running '
                         f'{sum(woken) / n:.3f} ms/frame mean {1000 * sum(woken) / len(woken):.1f} us '
                         f'p50/p95 {pct(woken)} us')
            print(line)

    # TryTransferGpuOwnership cache-lock retries (XferRetry records), begun inside the window.
    retries = [x for h in tl.core_hosts for x in tl.xfer_retries.get(h, []) if w0 <= x[0] <= w1]
    if retries:
        def outcome_name(o):
            return XFER_OUTCOME[o] if o < len(XFER_OUTCOME) else f'outcome {o}'
        path = acc['xfer_path']
        print(f'\nclassify: vCPU transfer cache-lock retries: {len(retries) / n:.1f}/frame, '
              f'retrying {sum(x[1] - x[0] for x in retries) / n:.3f} ms/frame, '
              f'on the critical path {sum(path.values()) / n:.3f} ms/frame')
        for o in sorted({x[3] for x in retries}):
            d = [x[1] - x[0] for x in retries if x[3] == o]
            print(f'  {outcome_name(o)}: {len(d) / n:.1f}/frame, retrying {sum(d) / n:.3f} ms/frame '
                  f'mean {1000 * sum(d) / len(d):.1f} us p50/p95 {pct(d)} us; '
                  f'critical path {path.get(o, 0.0) / n:.3f} ms/frame')


def print_split_wait(tl, frame_back_waits, emit):
    """The critical-path waits signalled by the split back thread, by what the back did meanwhile."""
    n = len(frame_back_waits)
    blocks = collections.Counter()
    total = idle = 0.0
    count = 0
    for waits in frame_back_waits:
        for _, _, _, lo, t in waits:
            count += 1
            total += t - lo
            idle += sorted_overlap(tl.back_idle, tl.back_idle_starts, lo, t)
            for a, b, name, _ in tl.waits_in(tl.back_host, lo, t):
                blocks[name] += b - a
    busy = max(0.0, total - idle - sum(blocks.values()))
    print(f'\nclassify: critical waits signalled by GPUBack (split back stage), by back state (ms/frame)')
    print(f'  total {total / n:.3f} in {count / n:.2f} waits/frame')
    rows = [('back_idle', 'back idle (BackIdleBegin..End: nothing published)', idle)]
    rows += [(f'back_wait_{name}', f'back waits: {name}', dur) for name, dur in blocks.items()]
    rows.append(('back_busy', 'back busy (not idle, not host-blocked)', busy))
    emit('split_wait', 'total', ms_per_frame=total / n, waits_per_frame=count / n)
    for key, label, v in rows:
        print(f'    {label:<52} {v / n:.3f}')
        emit('split_wait', key, ms_per_frame=v / n)


def bin_overlap(intervals, starts, f0, f1, bins=5):
    """Time of sorted, disjoint intervals inside [f0, f1], split into equal position bins."""
    out = np.zeros(bins)
    width = (f1 - f0) / bins
    i = max(0, bisect.bisect_left(starts, f0) - 1)
    while i < len(intervals) and intervals[i][0] < f1:
        s, e = max(intervals[i][0], f0), min(intervals[i][1], f1)
        i += 1
        for b in range(min(bins - 1, int((s - f0) / width)), min(bins - 1, int((e - f0) / width)) + 1):
            out[b] += max(0.0, min(e, f0 + (b + 1) * width) - max(s, f0 + b * width))
    return out


def last_idle_end(intervals, starts, f0, f1, min_len):
    """End of the last interval of at least min_len ms inside (f0, f1), or f0."""
    i = bisect.bisect_left(starts, f1) - 1
    while i >= 0 and intervals[i][1] > f0:
        if intervals[i][1] - intervals[i][0] >= min_len:
            return min(intervals[i][1], f1)
        i -= 1
    return f0


def print_split_structure(tl, frames, frame_back_waits, emit):
    """Per-frame structure of the split GPU thread between two fence signals. The fence waiter is
    the guest thread with the most critical-path wait time signalled by GPUBack; the fence of a
    frame is the wake of the waiter's longest GPUBack-signalled wait ending in it. Fence pairs more
    than 1.5 median periods apart span a frame in which the waiter did not block: skipped."""
    by_tid = collections.Counter()
    for waits in frame_back_waits:
        for tid, _, _, lo, t in waits:
            by_tid[tid] += t - lo
    if not by_tid:
        return
    waiter = by_tid.most_common(1)[0][0]
    waits = [(sg[3]['end'], sg[0]) for sg in tl.segs[waiter] if sg[2] == 'WAIT' and sg[3]
             and sg[3].get('whost') == tl.back_host and 'end' in sg[3]]
    wakes = [x[0] for x in waits]
    fences = []
    for _, s0, s1 in frames:
        i, j = bisect.bisect_right(wakes, s0), bisect.bisect_right(wakes, s1)
        best = max(waits[i:j], key=lambda x: x[0] - x[1], default=None)
        fences.append((best[1], best[0]) if best else None)
    pairs = [(a, b) for a, b in zip(fences, fences[1:]) if a and b and b[1] > a[1]]
    if not pairs:
        return
    limit = 1.5 * np.median([b[1] - a[1] for a, b in pairs])
    pairs = [(a, b) for a, b in pairs if b[1] - a[1] <= limit]
    n = len(pairs)
    sites = lambda *s: merge([(e - b, e) for e, site, b, _ in tl.host_waits if site in s])
    back = merge(tl.back_idle)
    front = sites(0, 1)    # GPU thread queue pop + semaphore park: the front has nothing to do
    ring = sites(3)        # the front waits for ring space / its target on the back
    both = intersect(back, front)
    back_ring = intersect(back, ring)
    lists = {'back_idle': back, 'front_idle': front, 'both_idle': both, 'back_idle_front_ring': back_ring}
    starts = {k: [x[0] for x in v] for k, v in lists.items()}
    submits = [x[0] for x in tl.push_list if x[3] == 1]
    acc = collections.defaultdict(list)
    q = {k: np.zeros(5) for k in lists}
    for (_, f0), (w1, f1) in pairs:
        acc['period'].append(f1 - f0)
        acc['guest_phase'].append(w1 - f0)
        acc['fence_wait'].append(f1 - w1)
        i, j = bisect.bisect_right(submits, f0), bisect.bisect_right(submits, f1)
        acc['submits'].append(j - i)
        if j > i:
            acc['first_submit'].append(submits[i] - f0)
            acc['last_submit'].append(submits[j - 1] - f0)
            acc['wait_after_last_submit'].append(w1 - submits[j - 1])
        for k in lists:
            q[k] += bin_overlap(lists[k], starts[k], f0, f1)
        acc['final_busy_any'].append(f1 - last_idle_end(back, starts['back_idle'], f0, f1, 0.0))
        acc['final_busy_30us'].append(f1 - last_idle_end(back, starts['back_idle'], f0, f1, 0.03))
    print(f'\nsplit GPU thread per-frame structure ({n} of {len(frames)} frames, fence signal to fence '
          f'signal; fence = wake of {tl.tname(waiter)}\'s longest wait signalled by GPUBack per frame)')
    emit('split_frame', 'frames', count=n, of=len(frames), waiter=tl.tname(waiter))
    labels = {'period': 'fence-to-fence period',
              'guest_phase': 'fence n-1 signal -> waiter starts waiting for fence n',
              'fence_wait': 'waiter blocked until fence n',
              'submits': 'submit-list pushes per frame',
              'first_submit': 'first submit-list push after fence n-1',
              'last_submit': 'last submit-list push after fence n-1',
              'wait_after_last_submit': 'wait start minus last push (<0: pushed while waiting)',
              'final_busy_any': 'back final busy stretch before fence n (no idle at all)',
              'final_busy_30us': 'back final busy stretch before fence n (no idle >= 30 us)'}
    print(f'  {"ms":<58} {"mean":>7} {"p10":>7} {"p50":>7} {"p90":>7}')
    for k, label in labels.items():
        a = np.array(acc[k])
        if not len(a):
            continue
        st = dict(mean=a.mean(), p10=np.percentile(a, 10), p50=np.median(a), p90=np.percentile(a, 90))
        print(f'  {label:<58} {st["mean"]:7.3f} {st["p10"]:7.3f} {st["p50"]:7.3f} {st["p90"]:7.3f}')
        emit('split_frame', k, **st)
    print('  idle by frame position, ms/frame (total | quintiles, 0 = right after fence n-1):')
    names = {'back_idle': 'back idle (BackIdleBegin..End)',
             'front_idle': 'front idle (queue pop + semaphore park)',
             'both_idle': 'front and back idle together',
             'back_idle_front_ring': 'back idle while front ring-sleeps'}
    for k, label in names.items():
        v = q[k] / n
        print(f'    {label:<42} {v.sum():6.3f} | ' + ' '.join(f'{x:.3f}' for x in v))
        emit('split_frame', k, ms_per_frame=v.sum(), quintiles=[round(x, 4) for x in v])
    # Who runs while both stages are idle: what the pipeline waits for then.
    lo, hi = pairs[0][0][1], pairs[-1][1][1]
    run = collections.Counter()
    for s, e in both:
        if e - s <= 0.02 or s < lo or e > hi:
            continue
        m = (s + e) / 2
        for tid in tl.segs:
            seg = tl.seg_at(tid, m)
            if seg is not None and seg[2] == 'RUN':
                run[tl.guest_names.get(tid, '?')] += e - s
    if run:
        top = [(k, round(v / n, 3)) for k, v in run.most_common(6)]
        print('  guest threads running while both idle (spans > 20 us, ms/frame):', top)
        emit('split_frame', 'both_idle_running', ms_per_frame=dict(top))


ANSI = re.compile(rb'\x1b\[[0-9;]*m')


def default_log(dump):
    path = dump.replace('-timeline.bin', '/log.txt')
    return path if path != dump and os.path.exists(path) else None


def read_log(path):
    """The perf window of a boot's log: dict(begin, end: mono ns; cpu: thread name -> ms), None without one."""
    if path is None:
        return None
    text = ANSI.sub(b'', open(path, 'rb').read()).decode(errors='replace')
    begin, end = (re.findall(rf'nx2perf window_{x}[^\n]*?mono_ns=(\d+)', text) for x in ('begin', 'end'))
    cpu = collections.Counter()
    for name, us in re.findall(r'nx2perf thread name=(\S+) tid=\d+ cpu_us=(\d+)', text):
        cpu[name] += int(us) / 1e3
    return dict(begin=int(begin[-1]), end=int(end[-1]), cpu=cpu) if begin and end and cpu else None


def log_window(dump, log):
    return [dump.calib[0] + (log[x] - dump.calib[1]) / 1e6 for x in ('begin', 'end')]


def pictures(dump, log):
    """When the pictures begin: those of the log's perf window, if the dump holds it, else all that were read."""
    at = dump.presents[:, 0]
    if log is not None:
        lo, hi = log_window(dump, log)
        if 0 <= lo and hi <= dump.end:
            return at[(at >= lo) & (at <= hi)]
    return at


def all_books(dump, log):
    """[(host, pictures, sums, share of pictures over the limit or None)], sums = work, slept, spun, idle, unexplained in ms per picture.
    With stamps: the pictures one by one. Without: one sum over the window of the log."""
    rows, at = [], pictures(dump, log)
    for host in sorted(dump.core_hosts, key=dump.core_hosts.get) + [dump.back_host]:
        if host in dump.cpu and len(at) > 1:
            parts, n = dump.books(host, at), len(at) - 1
        elif log is not None and not dump.cpu:
            edges = np.array(log_window(dump, log))
            inside = 0 <= edges[0] and edges[1] <= dump.end  # else it is not the log of this dump
            parts, n = dump.books(host, edges, log['cpu'].get(dump.hname(host), 0.0)), int(np.sum((at >= edges[0]) & (at < edges[1]))) * inside
        else:
            continue
        if parts is not None and n:
            over = float(np.mean(np.abs(parts[4]) > LIMIT)) if host in dump.cpu else None
            rows.append((host, n, [float(np.sum(x)) / n for x in parts], over))
    return rows


def no_books(dump, rows):
    """GPU threads the books say nothing about: no records of their idle time, or no CPU time."""
    judged = {row[0] for row in rows}
    return [name for h, name in dump.host_names.items() if name in ('GPU', 'GPUBack', 'VulkanWorker', 'GPUFencingThread') and h not in judged]


def print_books(dump, rows):
    if not rows:
        print('\nbooks: none. The dump has no CPU stamps, and no log whose window lies inside the dump. Waiting times: NOT DECIDABLE')
        return
    print(f'\nbooks (ms per picture, {rows[0][1]} pictures; work = CPU time from '
          f'{"the stamps in the dump" if dump.cpu else "the log, with polling while idle in it"})')
    print(f'  {"thread":<18}{"length":>8}{"work":>8}{"slept":>8}{"spun":>8}{"idle":>8}{"unexplained":>13}')
    for host, n, sums, over in rows:
        verdict = 'ok' if abs(sums[4]) <= LIMIT else 'NOT DECIDABLE'
        print(f'  {dump.hname(host):<18}{sum(sums):8.2f}' + ''.join(f'{x:8.2f}' for x in sums[:4]) + f'{sums[4]:+13.2f}  {verdict}'
              + (f', {100 * over:.0f} % of the pictures over the limit' if over is not None else ''))
    print(f'  no books (never judged): {", ".join(no_books(dump, rows))}')
    if not dump.cpu:
        print('  spun: without stamps only the cache lock retry is known; the rest is inside work')


def print_slow(dump, log, percent):
    """JSON lines: the slowest pictures against the others, per thread, in ms per picture; the verdict first."""
    at = pictures(dump, log)
    if not dump.cpu or len(at) < 21:
        print(json.dumps(dict(verdict='NOT DECIDABLE', why='no CPU stamps in the dump (a build with NX2_TIMELINE_WAITS writes them)'
                              if not dump.cpu else 'under 20 pictures')))
        return 1
    length = np.diff(at)
    slow = np.zeros(len(length), bool)
    slow[np.argsort(-length)[:max(1, round(len(length) * percent / 100))]] = True
    mean = lambda x: [round(float(x[slow].mean()), 2), round(float(x[~slow].mean()), 2)]
    lines, bad = [], []
    for host in sorted(dump.core_hosts, key=dump.core_hosts.get) + [h for h in dump.cpu if h not in dump.core_hosts]:
        name = dump.hname(host)
        parts = dump.books(host, at)
        if host not in dump.cpu:
            bad.append(name)
            lines.append(dict(thread=name, verdict='NOT DECIDABLE', why='no CPU stamps'))
        elif parts is None:  # no records of its idle time
            work = np.diff(dump.cpu_at(host, at))
            lines.append(dict(thread=name, work=mean(work), waiting_or_idle_not_split=mean(length - work)))
        else:
            row = dict(thread=name, verdict='ok', **{k: mean(x) for k, x in zip(('work', 'slept', 'spun', 'idle', 'unexplained'), parts)})
            row['unexplained_share_slow'] = round(float(np.abs(parts[4][slow]).sum() / length[slow].sum()), 3)
            row['waits'] = {w: m for w in WAIT_NAMES if max(m := mean(np.diff(dump.wait_time(host, w)(at)))) >= 0.05}
            if max(map(abs, row['unexplained'])) > LIMIT:
                row['verdict'] = 'NOT DECIDABLE'
                bad.append(name)
            lines.append(row)
    kernel = ('no log', -1.0) if log is None else worst_cpu_difference(dump, log)
    print(json.dumps(dict(verdict='NOT DECIDABLE' if bad or abs(kernel[1]) > 0.02 else 'ok', threads_not_decidable=bad, pictures=[int(slow.sum()), int((~slow).sum())],
                          length=mean(length), values='[slow pictures, the others], ms per picture', cpu_against_log=kernel,
                          slow_presents=dump.presents[np.searchsorted(dump.presents[:, 0], at[1:]), 1][slow].astype(int).tolist()[:20])))
    for line in sorted(lines, key=lambda x: x.get('work', [0, 0])[1] - x.get('work', [0, 0])[0]):  # most added work first
        print(json.dumps(line))
    return 0


def made_up():
    """A made-up dump with CPU stamps, read back by Timeline. ms, and the CPU time of the thread at each stamp:
    core 0: thread 1 runs 0-10 (sync 1-2, of it 0.2 spun; query fence 2.5-3; a wait of 0.5 without a record; buffer read for tick 1 4-9.5
    with a scheduler wait inside), idle 10-20 (0.3 polled), runs a service 20-22 (frame fence 20.5-21, pacing 21.2-21.6).
    GPU thread: woken by a push, works 1, waits for tick 2 12-19, works 1. Fencing thread: waits for tick 2, 12-19, wakes thread 1."""
    ms, records = 1_000_000, []
    def put(t, name, host, a=0, b=0, c=0, cpu=None):
        records.append((int(t * ms) + 1, a, b, c, E[name], host))
        if cpu is not None:
            records.append((int(t * ms) + 1, int(cpu * ms), 0, 0, E['CpuStamp'], host))
    def wait(host, kind, tick, lo, hi, cpu_lo, cpu_hi):
        put(lo, 'HostBlockBegin', host, kind, tick, 0, cpu_lo)
        put(hi, 'HostBlockEnd', host, kind, tick, 0, cpu_hi)
    put(0, 'ThreadRun', 10, 0, 1, 0, 0)
    wait(10, 0, 0, 1, 2, 1.0, 1.2)
    wait(10, 4, 7, 2.5, 3, 1.7, 1.7)
    wait(10, 3, 1, 4, 9.5, 2.2, 2.2)
    wait(10, 1, 1, 5, 9, 2.2, 2.2)
    put(10, 'WaitBegin', 10, 1, 0, 0x34)
    put(10, 'ThreadRun', 10, 0, 0, 1, 2.7)
    put(10.5, 'GpuQueuePush', 10, 5, 1)
    put(11, 'GpuCmdBegin', 1, 5, 1, 0, 0.1)
    wait(1, 1, 2, 12, 19, 1.1, 1.1)
    put(20, 'GpuCmdEnd', 1, 5, 1, 0, 2.1)
    wait(9, 1, 1, 10.2, 11.5, 0, 0)  # an earlier fence inside the same guest wait: not chip time of the path
    wait(9, 1, 2, 12, 19, 0, 0)
    put(20, 'WaitEnd', 9, 1)
    put(20, 'ThreadRun', 10, 0, 1, 0, 3.0)
    put(20.1, 'HleBegin', 10, 77, 5, 2)
    for t, name, cpu in ((20.5, 'PresentEnter', 3.5), (21, 'PresentWaited', 3.5), (21.2, 'PresentComposited', 3.7), (21.6, 'PresentPaced', 3.7)):
        put(t, name, 10, 1, 0, 0, cpu)
    put(21.9, 'HleEnd', 10, 77, 5, 2)
    put(22, 'ThreadRun', 10, 0, 0, 1, 4.1)
    for tick, t in ((1, 5), (2, 6), (3, 7), (4, 12)):
        put(t, 'VkSubmit', 11, tick)
    for t, tick in ((10, 1), (20, 3), (30, 4)):  # tick 2 has no completion record of its own
        put(t, 'VkTickDone', 12, tick)
    text = 'H 1 GPU\nH 2 GPUBack\nH 9 GPUFencingThread\nH 10 CPUCore_0\nH 11 VulkanWorker\nH 12 VkSemaphore\nG 1 game\nG 2 client\nS 77 svc\n'
    records.sort(key=lambda x: x[0])
    with tempfile.NamedTemporaryFile(suffix='.bin') as file:
        file.write(b'NX2FTL01' + struct.pack('<6Q', 1, 1, 0, 0, len(records), len(records)))
        file.write(np.array(records, REC).tobytes() + text.encode())
        file.flush()
        return Timeline(Dump(file.name))


def planted():
    """Every name and amount in the made-up dump; false as soon as one differs."""
    tl = made_up()
    def rows(run):
        out = collections.Counter()
        run(Walker(tl, out, None, None, []))
        return {k: round(v, 5) for k, v in out.items() if round(v, 5)}
    parts = ('not submitted yet', 'queued behind earlier GPU work', 'GPU time of the awaited work', 'after the GPU was done')
    gpu = lambda who, *ms: {f'host GPU: {x} ({who})': v for x, v in zip(parts, ms) if v}
    books = [round(float(x[0]), 5) for x in tl.dump.books(10, np.array([0.0, 22.0]))]
    return (books == [3.6, 7.7, 0.2, 10, 0.5]
            and rows(lambda w: w.host_gpu(4.0, 21.0, 2, 'x')) == gpu('x', 2, 4, 10, 1)
            and rows(lambda w: w.host_gpu(4.0, 31.0, 4, 'x')) == gpu('x', 8, 8, 10, 1)
            and rows(lambda w: w.host_gpu(4.0, 21.0, 5, 'x')) == {'host GPU: tick without submit or completion record (x)': 17}
            and rows(lambda w: w.walk(1, 20.0, 0.0)) == {
                'guest CPU: game[1]': 2.5, 'guest core: no CPU time, no record': 0.5, 'guest core waits: gpu-thread sync': 1,
                'guest core waits: query fence': 0.5, **gpu('guest core, buffer read (WaitReadTick)', 1, 0, 4.5),
                **gpu('GPUFencingThread', 0, 0, 7), 'wait: WaitForAddress 0x0 (from GPUFencingThread)': 3}
            and rows(lambda w: w.other_wait(10.0, 21.0, 9, 'late wake', None)) == {'late wake': 11} and tl.late_wakes == 1
            and rows(lambda w: w.gpu_walk(20.0, 0.0, 1)) == {'GPU thread processing': 2, **gpu('GPU', 0, 0, 7), 'GPU thread wake after push': 0.5}
            and rows(lambda w: w.ipc(2, (20.0, 22.0), 20.0, 22.0)) == {
                'IPC request latency': 0.1, 'IPC reply latency': 0.1, 'HLE svc#5': 0.9, 'HLE svc#5: present: frame fence': 0.5,
                'HLE svc#5: present: vblank pacing': 0.4})


FAULTS = [  # (what is broken, the text, its replacement): planted() must notice each
    ('names of the parts rotated', "zip(('not submitted yet', 'queued behind earlier GPU work'", "zip(('queued behind earlier GPU work', 'not submitted yet'"),
    ('waits of a guest core left out', "for a, b, name, tick in tl.waits_in(host, lo, t):  # its core", "for a, b, name, tick in []:  # its core"),
    ('waits of the far thread not split', 'if whost is not None and whost in (tl.back_host, tl.fence_host):', 'if False:'),
    ('an earlier fence counted with the last one', 'if w[2] == VK_WAIT][:1]', 'if w[2] == VK_WAIT]'),
    ('a chip wait long before the wake counted', 'if hi - w[1] <= FENCE_WAKE]', 'if True]'),
]


def missed_faults():
    source = open(__file__).read()
    cut, end, missed = source.index('FAULTS = ['), source.index('def missed_faults'), []
    for what, old, new in FAULTS:
        if source[:cut].count(old) + source[end:].count(old) != 1:
            missed.append(f'{what}: the text to break is not there exactly once')
            continue
        space = {'__name__': 'broken', '__file__': __file__}
        exec(compile(source[:cut].replace(old, new) + source[cut:end] + source[end:].replace(old, new), 'broken', 'exec'), space)
        if space['planted']():
            missed.append(what)
    return missed


def longest_wait(dump, rows, log):
    """The kind of wait, present waits aside, in which the threads of the books slept longest."""
    at = pictures(dump, log)[[0, -1]] if dump.cpu else np.array(log_window(dump, log))
    total = {name: sum(float(np.diff(dump.wait_time(row[0], name)(at))[0]) for row in rows) for name in WAIT_NAMES
             if name != RETRY and not name.startswith('present')}
    return max(total, key=total.get)


def without(path, rows, log, name):
    """The books again without the records of one wait: (ok, text). Work must stay, unexplained must rise by the time slept in it."""
    events = [E[x] for pair, x_name in WAIT_PAIRS.items() if x_name.startswith(name) for x in pair if x != 'PresentEnter']
    less = Dump(path, (lambda r: np.isin(r['ev'], events)) if events else (lambda r: np.isin(r['ev'], (8, 9)) & (r['a'] == HOST_BLOCK.index(name))), log)
    ok, moved = True, 0.0
    for (host, n, old, _), (_, _, new, _) in zip(rows, all_books(less, log)):
        gone = old[1] + old[2] - new[1] - new[2]
        moved += gone
        # Spinning in a deleted wait is CPU time without a wait: it becomes work.
        ok &= abs(new[0] - old[0] - (old[2] - new[2])) < 0.01 and abs(new[4] - old[4] - (old[1] - new[1])) < 0.01
    text = f'without the records of "{name}": {moved:.2f} ms per picture (all threads) go to unexplained, none to work'
    return ok, text if moved > 0.05 else text + ' (NOT EXERCISED: hardly any in this dump)'


def worst_cpu_difference(dump, log):
    """(text, share): CPU time by the stamps in the log's window against the log; threads with 50 ms and more."""
    lo, hi = log_window(dump, log)
    if lo < 0 or hi > dump.end:
        return 'the window of the log is not inside the dump: a larger EDEN_NX2_FRAME_TIMELINE_EVENTS or a shorter window', -1.0
    found = {dump.hname(h): float(np.diff(dump.cpu_at(h, [lo, hi]))[0]) / log['cpu'][dump.hname(h)] - 1
             for h in dump.cpu if log['cpu'].get(dump.hname(h), 0) >= 50}
    return max(((k, round(v, 4)) for k, v in found.items()), key=lambda x: abs(x[1]), default=('no thread', -1.0))


def run_test(path, tl, adds_up, rows, log):
    dump = tl.dump
    # Independent of the split: a wait must end when the tick it waited for was done. Only ticks with a completion record of their own.
    own = {tick: t for t, tick in reversed(tl.vk_done)}
    gap = [abs(own[x[3]] - x[1]) for v in tl.waits.values() for x in v if x[2] == VK_WAIT and x[3] in own]
    near = sum(g < 0.2 for g in gap) / len(gap) if gap else 0.0
    tl.__dict__.clear()  # the path is checked; the dumps read below need its memory
    missed = missed_faults()
    checks = [(f'{len(gap)} waits for the GPU end within 0.2 ms of the completion record of their own tick: {near:.1%}, at least 90 %', near >= 0.9),
              ('rows of the path add up to the picture lengths', adds_up),
              ('made-up dump: names and amounts', planted()),
              (f'{len(FAULTS)} broken copies are noticed' + (f'; missed: {missed}' if missed else ''), not missed)]
    if rows:
        for name in (longest_wait(dump, rows, log), 'present'):
            ok, text = without(path, rows, log, name)
            checks.append((text, ok))
    open_points = [f'{dump.hname(host)}: {sums[4]:+.2f} ms unexplained' for host, _, sums, _ in rows if abs(sums[4]) > LIMIT]
    if not dump.cpu:
        open_points.append('no CPU stamps in the dump: polling while idle is not separated')
    elif log is None:
        open_points.append('no log: the CPU time is not compared with the kernel\'s sum')
    else:
        thread, worst = worst_cpu_difference(dump, log)
        checks.append((f'CPU time per thread against the log: largest difference {worst:+.1%} ({thread}), at most 2 %', abs(worst) <= 0.02))
    ok = all(good for _, good in checks)
    print(json.dumps(dict(verdict='PASS' if ok else 'FAIL', waiting_times='NOT DECIDABLE' if open_points or not ok else 'usable', open=open_points,
                          no_books=no_books(dump, rows), pictures_over_limit={dump.hname(h): round(x, 3) for h, _, _, x in rows if x},
                          not_exercised=[c for c, _ in checks if 'NOT EXERCISED' in c],
                          checks=[dict(check=c, ok=bool(good)) for c, good in checks])))
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('dump')
    ap.add_argument('--frames', type=int, default=600)
    ap.add_argument('--first', type=int, default=0, help='first present id of the window')
    ap.add_argument('--example', type=int, default=0, help='present id to print the chain of')
    ap.add_argument('--exclude', default='PlayReport', help='thread name part never used as presenter')
    ap.add_argument('--classify', action='store_true', help='also classify the path by host state')
    ap.add_argument('--log', help="the boot's log.txt (CPU time per thread); default: the folder named like the dump")
    ap.add_argument('--slow', nargs='?', const=5.0, type=float, metavar='PERCENT', help='what the threads did in the slowest PERCENT of the pictures (5)')
    ap.add_argument('--test', action='store_true', help='check the tool on this dump; exit 1: failed')
    ap.add_argument('--jsonl', help='also write the split GPU thread sections as JSON lines here')
    args = ap.parse_args()
    log = read_log(args.log or default_log(args.dump))
    dump = Dump(args.dump, None, log, bool(args.first))
    if args.slow:
        sys.exit(print_slow(dump, log, args.slow))
    tl = Timeline(dump, args.first)
    span = tl.ms[-1] - tl.ms[0]
    print(f'path: {len(tl.recs)} of {dump.count} records ({dump.head} recorded), {span / 1000:.2f} s; '
          f'{len(tl.guest_names)} guest threads named, {len(tl.host_names)} host threads')

    # Presenting thread and frame boundaries: the IPC send of each PresentClientBuffer.
    present_hle = []
    for h, recs in tl.hle.items():
        for rec in recs:
            if rec[2] == 'nx2:vi2' and rec[3] == 229:
                present_hle.append(rec)
    present_hle.sort()
    if not present_hle:
        sys.exit('no PresentClientBuffer in the dump')
    presenter = collections.Counter(rec[4] for rec in present_hle).most_common(1)[0][0]
    print(f'presenting thread: {tl.tname(presenter)}')
    sends = []
    for rec in present_hle:
        if rec[4] != presenter:
            continue
        seg = tl.seg_at(presenter, rec[0])
        send = seg[0] if seg is not None and seg[2] == 'WAIT' else rec[0]
        pres = tl.present_in(rec[5], rec[0], rec[1])
        pid = pres['id'] if pres else None
        sends.append((send, pid, rec))
    sends.sort()
    frames = []
    for (s0, p0, _), (s1, p1, _) in zip(sends, sends[1:]):
        if p1 is None or (args.first and p1 < args.first):
            continue
        if tl.seg_at(presenter, s0) is None:
            continue
        frames.append((p1, s0, s1))
    frames = frames[:args.frames] if args.first else frames[-args.frames:]
    print(f'{len(frames)} frames analysed (presents {frames[0][0]}..{frames[-1][0]})')

    # The syncpoint a sleep-polling presenter waits for: the one last incremented before its
    # sleep loops end (OoT: the GPU's end-of-frame syncpoint).
    exits = collections.Counter()
    segs = tl.segs.get(presenter, [])
    for i, sg in enumerate(segs[:-1]):
        info = sg[3] or {}
        if sg[2] == 'WAIT' and info.get('svc') == 0x0B:
            nxt = next((x for x in segs[i + 1:] if x[2] == 'WAIT'), None)
            if nxt is not None and (nxt[3] or {}).get('svc') != 0x0B:
                k = bisect.bisect_right(tl.sp_times, sg[1]) - 1
                if k >= 0 and tl.syncpt_guest[k][0] > sg[0]:
                    exits[tl.syncpt_guest[k][1]] += 1
    poll_id = exits.most_common(1)[0][0] if exits else None
    print(f'presenter sleep-polls syncpoint {poll_id} ({dict(exits.most_common(3))} loop exits)')
    totals = collections.Counter()
    per_frame = []
    examples = {}
    acc = new_classify_acc(tl) if args.classify else None
    frame_back_waits = []
    for pid, s0, s1 in frames:
        out = collections.Counter()
        steps = []
        back_waits = []
        frame_back_waits.append(back_waits)
        if acc is not None:
            ClassifyWalker(tl, out, steps, poll_id, acc, back_waits).walk(presenter, s1, s0)
            classify_steps(acc, steps)
        else:
            Walker(tl, out, steps, poll_id, back_waits).walk(presenter, s1, s0)
        per_frame.append((pid, s1 - s0, out))
        examples[pid] = steps
        totals.update(out)
    rows = all_books(dump, log)
    print_books(dump, rows)
    n = len(frames)
    periods = np.array([p for _, p, _ in per_frame])
    print(f'frame period: mean {periods.mean():.2f} ms, median {np.median(periods):.2f} ms, '
          f'p95 {np.percentile(periods, 95):.2f} ms')
    covered = sum(totals.values()) / n
    print(f'\ncritical path per frame, inferred (mean ms; attributed {covered:.2f} of {periods.mean():.2f} ms)')
    off = max(abs(sum(out.values()) - period) for _, period, out in per_frame)
    left = sum(out.get(c, 0.0) for _, _, out in per_frame for c in ('no data', 'unknown state', 'walk limit'))
    print(f'rows add up: {"yes" if off < 0.001 else "NO"} (largest difference {off:.6f} ms in {n} pictures; '
          f'not explained {left / n:.2f} ms per picture)')
    ticks = [x[3] for v in tl.waits.values() for x in v if x[2] == VK_WAIT]
    own = {tick for _, tick in tl.vk_done}
    if ticks:
        print(f'GPU waits: {100 * sum(t not in own for t in ticks) / len(ticks):.0f} % of {len(ticks)} end at the completion record of a later '
              f'submission; there "GPU time of the awaited work" also holds other work')
    if tl.late_wakes:
        print(f'{tl.late_wakes} waits ended by the fencing thread came more than {FENCE_WAKE} ms after its last chip wait: that chip time is in '
              f'"wait: ... (from GPUFencingThread)"')
    if args.test:
        sys.exit(run_test(args.dump, tl, off < 0.001, rows, log))
    groups = collections.Counter()
    for cat, v in totals.items():
        groups[cat] += v
    for cat, v in groups.most_common(40):
        share = [out.get(cat, 0.0) for _, _, out in per_frame]
        print(f'  {v / n:7.2f} ms  {100 * v / n / periods.mean():5.1f} %  (p95 {np.percentile(share, 95):6.2f})  {cat}')

    # Presenter state budget per frame (not the critical path: all of its time).
    budget = collections.Counter()
    for pid, s0, s1 in frames:
        for seg in tl.segs.get(presenter, []):
            lo, hi = max(seg[0], s0), min(seg[1], s1)
            if hi <= lo:
                continue
            if seg[2] == 'WAIT':
                info = seg[3] or {}
                key = f'wait {svc_name(info.get("svc", 0))}'
            else:
                key = seg[2].lower()
            budget[key] += hi - lo
    print(f'\npresenting thread time per frame (mean ms)')
    for k, v in budget.most_common(15):
        print(f'  {v / n:7.2f}  {k}')

    # Whole-run utilisation inside the frames.
    lo, hi = frames[0][1], frames[-1][2]
    gpu_busy = overlap(tl.cmd_busy, lo, hi) / (hi - lo)
    done = [(t, k) for t, k in tl.vk_done if lo <= t <= hi]
    print(f'\nGPU thread busy {100 * gpu_busy:.1f} % of the window; {len(done)} host GPU ticks completed')
    guest_run = collections.Counter()
    for tid, segs in tl.segs.items():
        guest_run[tid] = overlap([s for s in segs if s[2] == 'RUN'], lo, hi)
    print('guest threads by run time (ms per frame):')
    for tid, v in guest_run.most_common(10):
        print(f'  {v / n:7.2f}  {tl.tname(tid)}')

    if acc is not None:
        print_classify(tl, acc, frames, totals['scheduler: runnable, not on a core'])

    rows = []
    emit = lambda section, key, **v: rows.append(dict(section=section, id=key, **v))
    if tl.back_host is not None:
        if acc is not None:
            print_split_wait(tl, frame_back_waits, emit)
        print_split_structure(tl, frames, frame_back_waits, emit)
    if args.jsonl:
        with open(args.jsonl, 'w') as f:
            for row in rows:
                f.write(json.dumps(row) + '\n')

    # Example chain: the given present, or the frame with the median period.
    if args.example and args.example in examples:
        pid = args.example
    else:
        order = sorted(per_frame, key=lambda x: x[1])
        pid = order[len(order) // 2][0]
    period = next(p for q, p, _ in per_frame if q == pid)
    print(f'\nexample: present {pid}, period {period:.2f} ms (latest first)')
    for cat, dur, note in examples[pid]:
        if cat in ('jump', 'note'):
            print(f'    -> {note}')
        elif dur >= 0.05:
            print(f'  {dur:7.3f} ms  {cat}' + (f'   [{note}]' if note else ''))


if __name__ == '__main__':
    main()
