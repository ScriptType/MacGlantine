#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
# SPDX-License-Identifier: GPL-3.0-or-later
"""Per-frame critical path from an EDEN_NX2_FRAME_TIMELINE dump (src/common/nx2_frame_timeline.h).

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
"""

import argparse
import bisect
import collections
import json
import struct
import sys

import numpy as np

EV = ['None', 'ThreadRun', 'WaitBegin', 'WaitEnd', 'Signal', 'ThreadName', 'HleBegin', 'HleEnd',
      'HostBlockBegin', 'HostBlockEnd', 'GpfifoSubmit', 'GpuQueuePush', 'GpuCmdBegin', 'GpuCmdEnd',
      'GpuPendingBegin', 'GpuPendingEnd', 'VkFlush', 'VkSubmit', 'VkTickDone', 'FenceQueued',
      'FenceReleased', 'SyncptGuest', 'SyncptHost', 'SyncptPoll', 'PresentEnter', 'PresentWaited',
      'PresentComposited', 'PresentPaced', 'HostPresent', 'OcclReadWaitBegin', 'OcclReadWaitEnd',
      'AcquirePark', 'AcquireResume', 'BackIdleBegin', 'BackIdleEnd', 'HostWake',
      'XferRetryBegin', 'XferRetryEnd']
E = {name: i for i, name in enumerate(EV)}
HOST_BLOCK = ['gpu-thread sync', 'host GPU wait', 'frame fence']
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


class Timeline:
    def __init__(self, path):
        data = open(path, 'rb').read()
        assert data[:8] == b'NX2FTL01', 'not a frame timeline dump'
        numer, denom, calib_t, calib_ns, count, head = struct.unpack_from('<6Q', data, 8)
        off = 8 + 48
        recs = np.frombuffer(data, REC, count, off)
        text = data[off + count * REC.itemsize:].decode('utf8', 'replace')
        self.count, self.head = count, head
        order = np.argsort(recs['t'], kind='stable')
        recs = recs[order]
        recs = recs[recs['ev'] != 0]
        self.t0 = int(recs['t'][0])
        # ms since the first record
        self.ms = (recs['t'].astype(np.float64) - self.t0) * numer / denom / 1e6
        self.recs = recs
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
        self.timing_hosts = {h for h, n in self.host_names.items() if n == 'HostTiming'}
        self.build()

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
        self.blocks = collections.defaultdict(list)   # host -> [(begin, end, kind)]
        open_block = {}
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
        self.back_idle = []     # split back thread: [(begin, end)] with nothing published to run
        idle_start = None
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
            elif e == 8:
                open_block[(h, int(a[i]))] = t
            elif e == 9:
                start = open_block.pop((h, int(a[i])), None)
                if start is not None:
                    self.blocks[h].append((start, t, int(a[i])))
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
            elif e == 33:  # BackIdleBegin
                idle_start = t
            elif e == 34:  # BackIdleEnd
                if idle_start is not None:
                    self.back_idle.append((idle_start, t))
                idle_start = None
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
        self.back_idle_starts = [x[0] for x in self.back_idle]
        # Split commands overlap (begin on the front, end on the back): busy is their union.
        self.cmd_busy = []
        for begin, end, *_ in self.cmds:
            if self.cmd_busy and begin <= self.cmd_busy[-1][1]:
                self.cmd_busy[-1][1] = max(self.cmd_busy[-1][1], end)
            else:
                self.cmd_busy.append([begin, end])
        for h in self.blocks:
            self.blocks[h].sort()
        self.block_starts = {h: [x[0] for x in v] for h, v in self.blocks.items()}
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
        self.gpu_blocks = sorted(x for x in self.blocks.get(self.gpu_host, []) if x[2] == 1)
        self.gpu_block_starts = [x[0] for x in self.gpu_blocks]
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

    def block_overlap(self, host, lo, hi, kind):
        """Time host spent in HostBlock kind inside [lo, hi]."""
        lst = self.blocks.get(host, [])
        # Blocks of one host are sequential except a sync around a host GPU wait: two entries of
        # slack cover a block that began before lo.
        i = max(0, bisect.bisect_left(self.block_starts.get(host, []), lo) - 2)
        total = 0.0
        while i < len(lst) and lst[i][0] < hi:
            b0, b1, k = lst[i]
            i += 1
            if b1 > lo and k == kind:
                total += min(b1, hi) - max(b0, lo)
        return total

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
        if dur <= 0:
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
        vk = overlap(tl.gpu_blocks, lo, hi)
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

    def gpu_walk(self, w, floor, back_tid):
        """Back along the GPU thread from a signal it made at w. Blocked on the host GPU, busy (a
        record at most GAP ms earlier), in a pending-channel sleep, or idle; idle ends the GPU part: at the work's push when
        one came in during the idle gap (continue on the pushing guest thread), else on back_tid
        (the waiter) at the start of the gap. Returns (tid, t)."""
        tl = self.tl
        t = w
        while t > floor + 1e-9:
            k = bisect.bisect_left(tl.gpu_block_starts, t) - 1
            if k >= 0 and tl.gpu_blocks[k][1] >= t - 1e-9:
                b0 = max(tl.gpu_blocks[k][0], floor)
                self.add('GPU thread blocked on host GPU (MasterSemaphore wait)', t - b0)
                t = b0
                continue
            k = bisect.bisect_left(tl.gpu_times, t - 1e-6) - 1
            prev = tl.gpu_times[k] if k >= 0 else floor
            if t - prev <= self.GAP:
                p0 = max(prev, floor)
                self.add('GPU thread processing', t - p0)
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
        blocks = [x for x in tl.blocks.get(host, []) if x[1] > hb and x[0] < he]
        inner = clip(he) - clip(hb)
        for kind in (0, 1, 2):
            dur = overlap([x for x in blocks if x[2] == kind], clip(hb), clip(he))
            if dur > 0:
                if kind == 0:
                    self.gpu_split(clip(hb), clip(he), f'HLE {name} sync')
                else:
                    self.add(f'HLE {name}#{cmd}: {HOST_BLOCK[kind]}', dur)
                inner -= dur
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
                self.add(f'guest CPU: {who}', t - lo, f'{who} ran {t - lo:.3f} ms')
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
            self.add(f'wait: {obj} (from {wname})', t - lo,
                     f'{who} waited {t - lo:.3f} ms in {svc_name(svc)} on {obj}, signalled by {wname}')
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
        acc['run']['  blocked in GPU-thread sync'] += tl.block_overlap(host, lo, t, 0)
        acc['run']['  blocked in host GPU wait'] += tl.block_overlap(host, lo, t, 1)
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
        sync = tl.block_overlap(host, lo, t, 0)
        vk = tl.block_overlap(host, lo, t, 1)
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
        d = [b1 - b0 for b0, b1, k in tl.blocks.get(host, []) if k == 0 and b0 >= w0 and b1 <= w1]
        if d:
            print(f'  core {core}: {len(d) / n:.1f}/frame {sum(d) / n:.3f} ms/frame '
                  f'{100 * sum(d) / (w1 - w0):.1f} % of wall, mean {1000 * sum(d) / len(d):.0f} us, '
                  f'p50/p95 {pct(d)} us')

    # Host GPU waits of the non-vCPU threads (the back's is the macro readback) and how much of
    # the vCPUs' sync blocks they cover: no thread serves the ordered reads while they last.
    waits = sorted((b0, b1, tl.hname(h)) for h, v in tl.blocks.items() if h not in tl.core_hosts
                   for b0, b1, k in v if k == 1 and b0 >= w0 and b1 <= w1)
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
        for b0, b1, k in tl.blocks.get(host, []):
            if k != 0 or b0 < w0 or b1 > w1:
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
            for kind in range(len(HOST_BLOCK)):
                blocks[kind] += tl.block_overlap(tl.back_host, lo, t, kind)
    busy = max(0.0, total - idle - sum(blocks.values()))
    print(f'\nclassify: critical waits signalled by GPUBack (split back stage), by back state (ms/frame)')
    print(f'  total {total / n:.3f} in {count / n:.2f} waits/frame')
    rows = [('back_idle', 'back idle (BackIdleBegin..End: nothing published)', idle)]
    rows += [(f'back_host_block_{kind}', f'back host block: {HOST_BLOCK[kind]}', blocks[kind])
             for kind in range(len(HOST_BLOCK))]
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('dump')
    ap.add_argument('--frames', type=int, default=600)
    ap.add_argument('--first', type=int, default=0, help='first present id of the window')
    ap.add_argument('--example', type=int, default=0, help='present id to print the chain of')
    ap.add_argument('--exclude', default='PlayReport', help='thread name part never used as presenter')
    ap.add_argument('--classify', action='store_true', help='also classify the path by host state')
    ap.add_argument('--jsonl', help='also write the split GPU thread sections as JSON lines here')
    args = ap.parse_args()
    tl = Timeline(args.dump)
    span = tl.ms[-1] - tl.ms[0]
    print(f'{len(tl.recs)} records ({tl.head} recorded) over {span / 1000:.2f} s; '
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
    n = len(frames)
    periods = np.array([p for _, p, _ in per_frame])
    print(f'frame period: mean {periods.mean():.2f} ms, median {np.median(periods):.2f} ms, '
          f'p95 {np.percentile(periods, 95):.2f} ms')
    covered = sum(totals.values()) / n
    print(f'\ncritical path per frame (mean ms; attributed {covered:.2f} of {periods.mean():.2f} ms)')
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
