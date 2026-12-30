#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright 2026 MacGlantine Project
# SPDX-License-Identifier: GPL-3.0-or-later
"""One JSON table per diagnosis boot, EDEN_NX2_BOOK=paper. Pictures are 1-based, both ends included.

coh_paper.py RUN GAME FIRST LAST --min-draws N --tools DIR --binary APP --threads PATH [--prices JSON]
coh_paper.py --cuts RUN PICTURE: pass classes and ten largest interrupted target sets (P9).
coh_paper.py --draws RUN PICTURE: ten individual draws, six runners-up, charges, state and first failure.
For a full counterfactual run, set EDEN_NX2_BOOK=paper:a, paper:ab, paper:word, paper:exact:LIMITS or
paper:bounds:LIMITS. Replace LIMITS with this script's --limits exact|bounds output. The renderer is unchanged.
The caller names the playing range from the recorded scene. Earlier pictures are loading, later ones are separate.
No claim that the driver can attribute a live copy-pass time to the hypothetical moves. Its aggregate and the model
are printed separately. Without isolated, positive prices from this scene, costs are estimates only, not STOP A.
"""
import argparse
import collections
import json
import math
import struct
from pathlib import Path
import re
import subprocess
import sys

WAYS = ('rectangle', 'image_bytes', 'buffer_image', 'image_buffer', 'memory_view', 'buffer_buffer', 'save_view', 'report_view')
REASONS = ('read', 'partial', 'guess')
FILL = ('draw.a','draw.b','draw.c','compute.a','compute.b','compute.c')
PAGES = ('empty', 'one', 'mixed', 'several', 'guessed_buffer', 'lost')
KEYS = '''p up shift heard live peak bytes pending_runs due_max report_due lost reads buffers shaders operations windows redirected dma copies
reports early direct releases ahead guesses guessed_bytes brought whole clears covered dead queries unmaps unmap_loss unmap_bytes ghosts ghost_bytes
saves saved landed cancelled tick_landed openings forced unsafe due given waits first_wait waiting_bytes cuts steps rectangles segments padding via_save
kept fallback_memory fallback_save fallback_view gaps scale_change stores inked unheard mixed_taken mixed_written merge_before merge_after takes clean
writes sure guessed_skipped unknown_value open_reports refused_gone refused_writer refused_output_bytes no_room room_lost_bytes all_busy left_behind no_mask_room lost_bytes
rows_joined rows_split notes settled page0 page1 page2 page3 page4 page5'''.split()
P3 = """invalid_rule today_dropped today_unknown words word_unknown word_removed clipped clipped_bytes dead_capped missing_entry missing_place no_copy no_holder
 detail_capped max_holders guessed_shader guessed_shader_bytes spill_holders blocked_note blocked_save blocked_guess blocked_image blocked_buffer blocked_other""".split()
# Measured end maxima (not proofs).
# Formula groups a..e: only bindings for which prototype 3 produced a formula. Never shorten 2806 b5,b6 or 777b b3.
END = {'2806feb27a465313': {3:4423680}, '2d2fb37097f5656c': {6:1105920}, '3bb3bf3d81a0e4e6': {6:552960},
       '4ba643dd1b706446': {2:552960,3:2211840}, '777b54a91f73e9a6': {}, 'a6bb4953ace18ddd': {2:138240,3:552960},
       'bda3d55cfa105320': {0:4300800}, 'd3f383e55fa31060': {6:552960}, 'd63c1782c5f4f301': {2:138240},
       'ddef0408a3101a39': {2:69120,3:276480}}
# us/decimal MB of a batch, measured. Non-image legs are named proxies.
# Direct: Ocarina maps. Bytes: cut pair. To/from buffer: 1080p. Memory and buffer: large map. Not a game timing.
UPPER = 9.6
LOWER = 5.7
ANCHORS = dict(zip(WAYS, (53/4.07,36/3.69,38/8.29,38/8.29,935/134.22,935/134.22,36/3.69,935/134.22)))
ANCHORS.update(merge=36/3.69, cut=6.1)  # us/cut, measured; all other units us/MB


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def uint(s):
    require(re.fullmatch(r'[0-9]+', s), f'not an unsigned count: {s}')
    return int(s)


def fields(line):
    parts = line.split()
    require(parts and parts[-1] == 'complete', 'truncated paper row')
    d = {}
    for field in parts[:-1]:
        key, sep, value = field.partition('=')
        require(key and sep and key not in d, f'duplicate or malformed field {field}')
        d[key] = value
    return d


DRAW_FIELDS = ("bytes image_bytes largest address format width height slot vertex fragment count topology "
               "indexed first instances flags blend mask outputs kind source old_gate why_a why_b").split()


DETAILS = ("moves image_moves excluded vertex_address bound_size stride attribute_index attribute_format "
           "vx vy vw vh left top right bottom matrix_mask matrix_cbuf matrix_offset").split()


def draw_detail(value):
    items = value.split(',')
    require(len(items) in (len(DRAW_FIELDS)+len(DETAILS),len(DRAW_FIELDS)+len(DETAILS)+16), 'invalid draw detail')
    d = dict(zip(DRAW_FIELDS, items))
    for key in DRAW_FIELDS[:20]:
        if key in ('vertex','fragment','address'):
            require(re.fullmatch('[a-f0-9]{1,16}', d[key]), 'invalid draw identity')
        else:
            d[key] = uint(d[key])
    for key,v in zip(DETAILS, items[len(DRAW_FIELDS):]):
        if key in ('vertex_address','attribute_format'):
            require(re.fullmatch('[a-f0-9]{1,16}',v), 'bad vertex stream')
            d[key] = v
        elif key in ('vx','vy','vw','vh'):
            d[key] = float(v) if math.isfinite(float(v)) else v
        else:
            d[key] = uint(v)
    words = items[len(DRAW_FIELDS)+len(DETAILS):]
    require(len(words) == (16 if d['matrix_mask'] else 0) and d['matrix_mask'] <= 65535, 'incomplete matrix')
    if words:
        require(all(re.fullmatch('[a-f0-9]{8}',w) for w in words), 'invalid matrix word')
        values = [struct.unpack('>f',bytes.fromhex(w))[0] for w in words]
        d['matrix'] = [None if not (d['matrix_mask'] >> i & 1) else x if math.isfinite(x) else words[i]
                       for i,x in enumerate(values)]
    d['discard'] = bool(d['flags'] & 64)
    d['scissor_enabled'] = bool(d['flags'] & 8)
    d['slot_blend'] = bool(d['blend'] >> d['slot'] & 1) if d['slot'] < 8 else None
    require(d['image_moves'] <= d['moves'] <= d['bytes'] and d['moves'] > 0, 'invalid operation counts')
    require(d['image_bytes'] <= d['bytes'] and 0 < d['largest'] <= d['bytes'], 'invalid draw bytes')
    require(d['kind'] == (0 if d['why_a']=='none' else 1 if d['why_b']=='none' else 2), 'wrong draw class')
    return d


def dearest(path, first, last):
    # Keep one occurrence per pipeline/target/slot/state, not the same draw of ten adjacent frames.
    best = {}
    for line in path.open(errors='replace'):
        m = re.search(r'coh_paper p=(\d+) ', line)
        if not m or not first <= int(m[1]) <= last: continue
        for k, value in re.findall(r' draw\.(\d+)=([^ ]+)',line):
            d = draw_detail(value)
            ident = (k,) if first == last else tuple(d[key] for key in DRAW_FIELDS[3:])
            if ident not in best or d['bytes'] > best[ident]['bytes']:
                best[ident] = dict(d, picture=int(m[1]), operation=int(k))
    return sorted(best.values(), key=lambda d: -d['bytes'])[:16 if first == last else 10]


CUTS = ('beginning','anyway','before','true')


BIND_KINDS = ('uniform','vertex','index','storage','other','mixed')


def cut_detail(value):
    fields = 'serial kind draws end reason bytes written used vertex fragment compute width height colors formats depth samples clear'.split()
    v = value.split(',')
    require(len(v) == len(fields), 'invalid cut row')
    d = dict(zip(fields, v))
    for key in fields:
        if key in ('vertex','fragment','compute','formats'):
            require(re.fullmatch('[a-f0-9]{1,16}', d[key]), 'invalid cut identity')
        elif key in ('reason','end'):
            require(re.fullmatch('[a-z_]+', d[key]), 'invalid cut reason')
        else:
            d[key] = uint(d[key])
    require(d['serial'] and d['bytes'] and d['kind'] < 4 and d['colors'] <= 8 and
            max(d['written'],d['used'],d['depth'],d['clear']) <= 1, 'invalid cut flags')
    expect = 0 if not d['draws'] else 1 if d['end']!='none' else 3 if d['written'] or d['used'] else 2
    require(d['kind']==expect, 'cut evidence contradicts classification')
    d['kind'] = CUTS[d['kind']]
    if expect==3:
        require(d['width'] and d['height'] and d['samples'], 'missing pass targets')
        d['formats'] = [x for x in int(d['formats'],16).to_bytes(8,'little') if x!=255]
        require(len(d['formats'])==d['colors'], 'color attachment mismatch')
        d['attachment_samples'] = d['width']*d['height']*d['samples']*(d['colors']+d['depth'])
    return d


def parse(row):
    require(set(KEYS) <= row.keys(), f'missing {set(KEYS) - row.keys()}')
    r: collections.Counter[str] = collections.Counter({key:uint(row.pop(key)) for key in KEYS})
    if 'rule' in row:
        rule = row.pop('rule')
        require(rule in ('base','a','ab','word','exact','bounds'), 'unknown rule')
        r['rule.'+rule] = 1
        for k in P3: r[k] = uint(row.pop(k))
        require(not r['invalid_rule'], 'invalid limits')
        require(sum(r[k] for k in P3 if k.startswith('blocked_')) == r['forced'], 'unexplained blocked opening')
    for i, name in enumerate(PAGES):
        r['page.'+name] = r.pop('page'+str(i))
    if 'forced_copies' in row:
        r['forced_copies'],r['forced_bytes'] = uint(row.pop('forced_copies')),uint(row.pop('forced_bytes'))
        require(r['forced_copies'] <= r['forced'] and r['forced_copies'] <= r['forced_bytes'] <= 4096*r['forced_copies'], 'invalid forced save')
    if 'uniform_unread' in row:
        r['uniform_unread.n'],r['uniform_unread.bytes'] = map(uint,row.pop('uniform_unread').split(','))
    if 'streamed_places' in row:
        r['streamed_places'] = uint(row.pop('streamed_places'))
    if 'as_today_places' in row:
        r['as_today_places'] = uint(row.pop('as_today_places'))
        r['cuts.as_today'] = sum(',as_today,' in v for k,v in row.items() if k.startswith('cut.'))
        require(r['cuts.as_today']<=r['as_today_places'], 'unaccounted same upload')
    if 'breaks' in row:
        totals = list(map(uint,row.pop('breaks').split(',')))
        require(len(totals)==4 and sum(totals)==r['cuts'], 'cut total differs')
        kinds = [cut_detail(row.pop('cut.'+str(i+1)))['kind'] for i in range(r['cuts'])]
        observed = collections.Counter(kinds)
        if 'true_places' in row:
            r['true_places'] = uint(row.pop('true_places'))
            places = []
            for i,kind in enumerate(kinds,1):
                if kind!='true': continue
                places.append(uint(row.pop(f'places.{i}')))
                if 'streamed_places' in r:
                    counts = list(map(uint,row.pop(f'binds.{i}').split(',')))
                    require(len(counts)==len(BIND_KINDS) and sum(counts)==places[-1], 'wrong binding count')
                    for key,n in zip(BIND_KINDS,counts): r['true_bind.'+key] += n
            require(all(places) and sum(places)==r['true_places'], 'missing break places')
        for name, count in zip(CUTS,totals):
            require(observed[name]==count, 'missing or misclassified cut')
            r['cuts.'+name] = count
    for k, v in row.items():
        if k in ('input_reads','input_reused','input_open','exact_bindings','exact_bytes','untouched_bytes','refused_waits','refused_wait_bytes','refused_uncertain'):
            r[k] = uint(v)
        elif re.fullmatch(r'(?:ask|reject)\.[a-z_]+', k):
            r[k+'.n'], r[k+'.bytes'] = map(uint, v.split(','))
        elif re.fullmatch(r'(?:dear|denied)\.\d+', k):
            parts = v.split(',')
            require(len(parts)==(8 if k.startswith('denied.') else 5), 'invalid read detail')
            if parts[2]=='wait':
                r['denied.n'] += 1
                r['denied.bytes'] += uint(parts[5])
        elif m := re.fullmatch('m([0-7])([0-2])', k):
            way, why = WAYS[int(m[1])], REASONS[int(m[2])]
            calls, size = map(uint, v.split(','))
            require(0 < calls <= size, 'empty move')
            for label in ('moves', 'moves.'+way, 'moves.'+why, 'moves.'+way+'.'+why):
                r[label+'.n'] += calls
                r[label+'.bytes'] += size
        elif m := re.fullmatch('t([0-7])([0-3])', k):
            way, why = WAYS[int(m[1])], (REASONS+('unknown',))[int(m[2])]
            calls, size = map(uint,v.split(','))
            require(0 < calls <= size, 'empty actual copy')
            for label in ('today','today.'+way,'today.'+why,'today.'+way+'.'+why):
                r[label+'.n'] += calls
                r[label+'.bytes'] += size
        elif re.fullmatch(r'draw\.\d+', k):
            detail = draw_detail(v)
            r['top_draw_bytes'] += detail['bytes']
            r['top_draws'] += 1
        elif m := re.fullmatch('fill([0-5])',k):
            name = 'fill.'+FILL[int(m[1])]
            r[name+'.draws'],r[name+'.targets'],r[name+'.extent'] = map(uint,v.split(','))
        elif m := re.fullmatch('c([0-5])([0-7])',k):
            name = 'fill.'+FILL[int(m[1])]
            calls,size = map(uint,v.split(','))
            r[name+'.n'] += calls
            r[name+'.bytes'] += size
            r[name+'.'+WAYS[int(m[2])]+'.bytes'] += size
            r[name+'.'+WAYS[int(m[2])]+'.n'] += calls
        elif re.fullmatch(r'w[\da-f]{16}\.0\.\d+',k):
            name = 'binding.'+k[1:]
            r[name+'.words'],r[name+'.word_bytes'],r[name+'.word_saved'] = map(uint,v.split(','))
        elif re.fullmatch(r'reason\.[a-z_]+|dependency\.\d+\.(?:save|image|buffer|shader|refused)\.[a-f0-9]+\.[a-f0-9]+\.(?:enter|lookup|take)', k):
            r[k+'.n'], r[k+'.bytes'] = map(uint, v.split(','))
        elif re.fullmatch(r'wait\.\d+',k):
            r[k+'.n'],r[k+'.bytes'] = map(uint,v.split(','))
        elif m := re.fullmatch(r'b([\da-f]{16})\.(\d+)\.(\d+)', k):
            program, stage, index = m[1], int(m[2]), int(m[3])
            head, *spans = v.split(';')
            calls, size, fetched, end = map(uint, head.split(','))
            require(0 < calls and fetched <= size and end <= size, f'invalid binding {k}')
            name = 'binding.'+k[1:]
            r[name+'.calls'], r[name+'.reach'], r[name+'.brought'] = calls, size, fetched
            counted = saved = 0
            for span in spans:
                offset, n, times = map(uint, span.split(','))
                require(times and n and offset+n <= end, f'invalid span {k}')
                counted += times*n
                bound = END.get(program, {}).get(index)
                if bound is not None:
                    saved += times * min(n, max(0, offset+n-bound))
            if stage == 5:
                require(counted == fetched or r['gaps'] or r['detail_capped'], f'uncounted span {k}')
                exact = fetched if program == '777b54a91f73e9a6' and index in (0,1,2,4) else 0
                r['exact_written_local'] += exact
                r['bounds_a_e_local'] += saved
                r[name+'.exact_written'], r[name+'.bounds_a_e'] = exact, saved
        elif m := re.fullmatch(r'r\.([a-z_]+)\.(\d+)\.(\d+)\.(\d+)', k):
            calls, size = map(uint, v.split(','))
            require(calls and size == calls*int(m[4]), 'refusal accounting')
            r[k+'.n'], r[k+'.bytes'] = calls, size
        else:
            raise ValueError(f'unknown field {k}')
    if any(k.startswith('rule.') for k in r):
        if not r['detail_capped']:
            for field,suffix in (('waits','.n'),('waiting_bytes','.bytes')):
                require(r[field] == sum(v for k,v in r.items() if k.startswith('wait.') and k.endswith(suffix)), 'missing wait site')
        if 'refused_waits' in row:
            for field,suffix in (('refused_waits','.n'),('refused_wait_bytes','.bytes')):
                require(r[field] == sum(v for k,v in r.items() if k.startswith('reject.') and k.endswith(suffix)), 'missing refusal reason')
                require(r['detail_capped'] or r['denied'+suffix]==r[field], 'missing refusal')
        if 'input_reads' in row:
            for suffix in ('.n','.bytes'):
                require(sum(v for k,v in r.items() if k.startswith('reason.') and k.endswith(suffix)) ==
                        sum(r['fill.'+name+'.image_bytes'+suffix] for name in FILL[:3]), 'unattributed draw bytes')
                if not r['detail_capped']:
                    require(sum(v for k,v in r.items() if k.startswith('dependency.') and k.endswith(suffix)) ==
                            r['waits' if suffix == '.n' else 'waiting_bytes'], 'missing wait source')
        require(r['top_draws'] <= 16 and r['top_draw_bytes'] <= r['moves.partial.bytes'], 'impossible top draws')
        require(r['word_removed'] <= r['brought'], 'impossible word savings')
        for way in WAYS:
            require(sum(r['fill.'+name+'.'+way+'.bytes'] for name in FILL) <= r['moves.'+way+'.partial.bytes'], 'coverage exceeds partial moves')
        for k in list(r):
            if k.startswith(('moves.','today.')):
                key = k.split('.',1)[1]
                r['extra.'+key] = r['moves.'+key] - r['today.'+key]
        if r['rule.base']:
            for mode in ('a','ab'):
                spared = sum(r['fill.'+name+'.bytes'] for name in FILL if name[-1] in mode)
                r[mode+'.W2.bytes'] = r['moves.bytes'] - spared
                r[mode+'.extra.bytes'] = r['extra.bytes'] - spared
            r['word.local.bytes'] = r['moves.bytes'] - r['word_removed']
            r['exact.local.bytes'] = r['moves.bytes'] - r['exact_written_local']
            r['bounds.local.bytes'] = r['exact.local.bytes'] - r['bounds_a_e_local']
    require(r['moves.guess.bytes'] == r['brought'], 'guessed charge differs')
    return r


def log(path, *, allow_torn=False):
    missing = []
    rows, terminal, shadow, drill = [], None, None, False
    for raw in path.open(errors='replace'):
        if 'coh_book drill:' in raw:
            require('BLIND' not in raw and 'planted faults found' in raw, 'drill failed')
            drill = True
        if 'coh_book verdict ' in raw:
            shadow = raw.split('coh_book verdict ', 1)[1].split(':', 1)[0].strip()
        if 'coh_paper ' not in raw:
            continue
        require(terminal is None, 'duplicate terminal or data after terminal')
        text = re.sub(r'\x1b\[[0-9;]*m', '', raw.split('coh_paper ', 1)[1])
        # Only the single-picture diagnostic can use a run with a damaged row.
        # Keep the hole at its actual position; never shift or invent a picture.
        if allow_torn and (m := re.match(r'p=(\d+) ', text)) and not text.rstrip().endswith(' complete'):
            require(int(m[1]) == len(rows)+1, 'missing, duplicated or reordered picture')
            missing.append(int(m[1]))
            rows.append(None)
            continue
        d = fields(text)
        if 'end' in d:
            terminal = {k:uint(v) for k,v in d.items()}
            continue
        r = parse(d)
        require(r['p'] == len(rows)+1, 'missing, duplicated or reordered picture')
        require(r['up'] == 1 and not r['shift'] and not r['scale_change'], 'price resolution is 1x only')
        rows.append(r)
    if not rows or not terminal or terminal['end'] != len(rows):
        raise ValueError('incomplete run')
    observed = sum(r['heard'] for r in rows if r is not None)+terminal['tail_stores']
    require(terminal['told'] == terminal['served'] and
            (observed <= terminal['served'] if missing else observed == terminal['served']), 'store lost')
    if missing:
        terminal['missing_pictures'] = missing
        terminal['missing_count'] = len(missing)
        terminal['unobserved_stores'] = terminal['served'] - observed
    require(drill and shadow, 'missing drill or shadow verdict')
    return rows, terminal, shadow


def gpu(path, start, stop):
    # As in passread2.py: timed coverage, copy aggregate and draw evidence. No per-way claim from this aggregate.
    kk, draws = {}, {}
    for raw in path.open(errors='replace'):
        if (at := raw.find('kkperf mono_ns=')) >= 0:
            d = {k:int(v) for k,v in re.findall(r'(\w+)=(\d+)', raw[at:])}
            if start <= d['presents'] <= stop:
                kk.setdefault(d['presents'], d)
                if len(kk) == 3: del kk[sorted(kk)[1]]
        if (at := raw.find('nx2perf frame present=')) >= 0:
            d = dict(re.findall(r'(\w+)=(\d+)', raw[at:]))
            if start <= int(d['present']) <= stop:
                draws[int(d['present'])] = int(d['draws'])
    result = dict(source=str(path), window=[start,stop], draw_frames=len(draws), draws=sum(draws.values()) / max(1,len(draws)))
    if len(kk) < 2:
        return result
    first, last = min(kk),max(kk)
    a,b = kk[first],kk[last]
    need = {'gpu_ns_compute_copy','count_compute_copy','copy_image_bytes','render_enc','compute_enc'}
    if not need <= a.keys() & b.keys():
        return result
    delta = {k:b[k]-a[k] for k in a.keys() & b.keys()}
    require(all(delta[k] >= 0 for k in need), 'driver counter went backwards')
    timed = sum(v for k,v in delta.items() if k.startswith('count_'))
    passes = delta['render_enc'] + delta['compute_enc']
    require(passes and timed >= .95*passes and last-first >= .95*(stop-start), 'insufficient GPU timing coverage')
    n = last-first
    if len(draws) < .95*(stop-start+1) and 'draws' in delta:
        result.update(draw_frames=n, draws=delta['draws']/n, draw_source='driver counters; not guest draw counts')
    return dict(result, measured=[first,last], timed=timed, passes=passes, render_per_frame=delta['render_enc']/n,
                copy_us_per_frame=delta['gpu_ns_compute_copy']/1000/n, copy_passes_per_frame=delta['count_compute_copy']/n,
                copy_image_bytes_per_frame=delta['copy_image_bytes']/n, caveat='Barrier per pass; not the game time; copy kinds are not identified.')


def prices(path, game, start, stop):
    if path is None:
        return ANCHORS.copy(), 'MOVE k10 1x batch proxies + PROBE cut; NOT per-game measured prices'
    data = json.loads(path.read_text())
    require(data['game'] == game and data['window'] == [start,stop] and data['scale'] == 1, 'price scene or scale mismatch')
    rates = {}
    for k in ANCHORS:
        row = data['measurements'][k]
        require(row['tool'] and row['command'] and row['source'], f'no source {k}')
        ns, units = row['gpu_ns'],row['cuts' if k=='cut' else 'bytes']
        require(type(ns) is int and type(units) is int and min(ns, units) > 0, f'zero or invalid price {k}')
        rates[k] = ns/units * (.001 if k=='cut' else 1000)
    return rates, data


def cost(r, rates):
    require(all(math.isfinite(x) and x > 0 for x in rates.values()), 'non-positive price')
    us = sum(r['moves.'+way+'.bytes']*rates[way] for way in WAYS)/1e6
    guessed = sum(r['moves.'+way+'.guess.bytes']*rates[way] for way in WAYS)/1e6
    merge = (r['merge_before'] + r['merge_after'])*rates['merge']/1e6
    cuts = r['cuts']*rates['cut']
    if 'cuts.true' in r: r['ms.true_breaks_proxy'] = r.get('true_places', r['cuts.true'])*rates['cut']/1000
    if any(k.startswith('rule.') for k in r):
        old = sum(r['today.'+way+'.bytes']*rates[way] for way in WAYS)/1e6
        for name, value in (('today',old),('extra',us+merge-old),('extra_with_all_cuts',us+merge+cuts-old)):
            r['ms.'+name] = value/1000
            r['m1_low_ms.'+name] = LOWER*value/1000
            r['m1_high_ms.'+name] = UPPER*value/1000
        for mode in ('a','ab') if r['rule.base'] else ():
            saving = sum(r['fill.'+name+'.'+way+'.bytes']*rates[way] for name in FILL if name[-1] in mode for way in WAYS)/1e6
            r[mode+'.W2.ms'] = (us+merge-saving)/1000
            r[mode+'.extra.ms'] = (us+merge-old-saving)/1000
            r[mode+'.m1_high_extra.ms'] = UPPER*r[mode+'.extra.ms']
    for key, v in (('moves',us),('breaks',cuts),('merge',merge),('w4',guessed+merge),('all',us+merge+cuts)):
        r['ms.'+key] = v/1000
        r['m1_low_ms.'+key] = LOWER*v/1000
        r['m1_high_ms.'+key] = UPPER*v/1000


def table(rows):
    if not rows:
        return None
    # Zero in pictures without this key, without making one dense vector per rare binding/format.
    columns = collections.defaultdict(list)
    peak_at = {}
    for r in rows:
        for k, x in r.items():
            if k in ('p','up','shift'): continue
            column = columns[k]
            if x:
                if k not in peak_at or peak_at[k][0] < x: peak_at[k] = (x,r['p'])
                column.append(x)
    result = {}
    n = len(rows)
    for k, xs in sorted(columns.items()):
        xs.sort()
        zeroes = n-len(xs)
        neg = sum(x < 0 for x in xs)
        at = lambda i: xs[i] if i < neg else 0 if i < neg+zeroes else xs[i-zeroes]
        if zeroes and k in peak_at and peak_at[k][0] < 0:
            peak_at[k] = (0,next(r['p'] for r in rows if not r.get(k)))
        result[k] = [sum(xs)/n, (at((n-1)//2)+at(n//2))/2, at(math.ceil(.99*n)-1), *peak_at.get(k,(0,None))]
    return dict(window=[rows[0]['p'],rows[-1]['p']], count=len(rows), columns=['mean','median','p99','max','first_max_picture'], values=result)


def cpu(a, rows):
    calls = lambda k: sum(r[k] for r in rows) / len(rows)
    result = {}
    def run(*args):
        cmd = [sys.executable,'-IB',str(a.tools/'cpucount.py'),*map(str,args)]
        p = subprocess.run(cmd,capture_output=True,text=True,timeout=120)
        row = json.loads(p.stdout.splitlines()[0])
        require(not p.returncode and row.get('verdict') != 'ERROR', f'{cmd}: {row}')
        return dict(command=cmd, output=row)
    if not a.tools:
        return result
    if a.threads:
        for name in a.thread:
            result[name] = run('threads',a.threads,'--thread',name,'--from',a.first,'--to',a.last)
    if a.binary:
        for group, fn, field, thread in (('book','4Book6StoredEyy$', 'heard','store threads'), ('book','4Book4TakeE','takes','recorder'),
                                         ('book','4Book8AcceptedE','operations','recorder'),('diagnosis','4Feed12_GLOBAL__N_15Paper4TakeE','steps','recorder'),
                                         ('diagnosis','4Feed12_GLOBAL__N_15Paper6AcceptE','operations','recorder')):
            evidence = run('fn',a.binary,'^__ZN11VideoCommon7CohBook'+fn)
            result[group+'.'+fn] = dict(evidence, thread_group=thread, calls_per_frame=calls(field),
                                        insns_per_frame_lower_bound=calls(field)*evidence['output']['insns'])
    return result


def report(a):
    path = a.run/'log.txt' if a.run.is_dir() else a.run
    rows, terminal, shadow = log(path)
    require(1 <= a.first <= a.last <= len(rows), 'playing window outside the run')
    require(a.min_draws > 0, 'need a positive playing draw floor')
    rates,source = prices(a.prices,a.game,a.first,a.last)
    for r in rows:
        cost(r,rates)
    play = rows[a.first-1:a.last]
    stop,missing = [],[]
    counts = collections.Counter()
    for r in rows:
        counts.update(r)
    rules = [k for k in counts if k.startswith('rule.') and counts[k]]
    if not rules: missing.append('today baseline absent (P3 required)')
    else:
        require(len(rules)==1 and counts[rules[0]] == len(rows), 'inconsistent paper rules')
        if not any(r['today.n'] for r in play): missing.append('no actual copies in play')
        if counts['today.unknown.n']: missing.append('unknown actual copy reason')
        if counts['forced'] and 'forced_bytes' not in counts: missing.append('paper refused openings: intervening CPU stores not observed')
        if counts['detail_capped'] or counts['dead_capped']: missing.append('detail capped')
        if counts['today_unknown'] or counts['today_dropped']: missing.append('unattributed/dropped actual copy')
    for k in ('reads','buffers','shaders','reports','windows','dma','copies','moves.n','mixed_taken','mixed_written','heard'):
        if not counts[k]: missing.append(k)
    for k in ('gaps','no_room','room_lost_bytes','all_busy','left_behind','no_mask_room','lost','lost_bytes'):
        if counts[k]: stop.append(k)
    if counts['refused_waits']: stop.append('refused moves may need memory')
    if counts['waits'] and not counts['refused_waits']: stop.append('CPU shader would need GPU bytes')
    if shadow != 'RIGHT': missing.append('step3:'+shadow)
    if not a.prices: missing.append('per-game measured rates')
    if not (a.tools and a.binary and a.threads): missing.append('CPU instructions')
    g = gpu(path,a.first,a.last)
    if g['draw_frames'] < len(play)*.95 or g['draws'] < a.min_draws or not any(r['operations'] and r['reads'] for r in play): missing.append('playing evidence')
    if not g.get('copy_us_per_frame'): missing.append('timed GPU copies')
    if not any(r['moves.n'] for r in play): missing.append('playing moves')
    if len(play)<100: missing.append('fewer than 100 playing frames')
    measured = cpu(a,play)
    if a.tools:
        check = [sys.executable,'-IB',str(a.tools/'selftests.py'),str(path.parent)]
        ret = subprocess.run(check,capture_output=True,text=True,timeout=120)
        measured['selftests'] = dict(command=check,rc=ret.returncode,output=ret.stdout[-800:])
        if ret.returncode: missing.append('self-tests')
    else: missing.append('self-tests')
    playing_counts = collections.Counter()
    for r in play: playing_counts.update(r)
    tables = {'loading':table(rows[:a.first-1]),'playing':table(play),'after':table(rows[a.last:])}
    return dict(verdict='STOP' if stop else 'INCOMPLETE' if missing else 'MEASURED_FOR_REVIEW', stop=stop, missing=missing,
                game=a.game, path=str(path), command=sys.argv, terminal=terminal, gpu=g, cpu=measured,
                rates_us_per_MB_except_cut=rates, price_source=source, m1_estimate_factors=[LOWER,UPPER],
                rule=rules[0] if rules else 'P1', thresholds_ms={'M1 extra':1.0,'W4':.3},
                comparison='today / moves / extra by path and reason. Extra is paper minus today. Unclassified baseline has its own unknown column.',
                limits=['Not a verdict about the game. Compare in the recorded playing scene only.',
                        'Base-run A and A+B, word, exact and bounds reductions are local. Dedicated rule runs replay the ownership consequences.',
                        'a..e use measured XC1 end maxima on the 12 formula-capable bindings, not live proof of every offset.',
                        'Counts from the existing upload, alias copy and join notifications are guest bytes, not driver command or physical bus counts.',
                        'Dead = a partial prefetch overwritten in its destination before another observed use; not a rule.',
                        'Store class guessed_buffer uses the last acceptance of the sole buffer holder.',
                        'Each cut is an open-pass serial reached, not a measured additional pass; waits are potential shader dependencies or refused moves through memory.',
                        'G/M saves without a real ticket retire at the witnessed GPU tick; bytes is Book storage, not RSS.'],
                growth={k:[rows[0][k],rows[-1][k],max(r[k] for r in rows)] for k in ('bytes','live','pending_runs','due_max')},
                wait_sites=[(r['p'],r['first_wait'],r['waiting_bytes'],r['waits']) for r in rows if r['waits']],
                upscaler={p:sum(playing_counts[k] for k in playing_counts if k.startswith('binding.'+p+'.5.') and k.endswith('.brought')) for p in END},
                dearest=dearest(path,a.first,a.last) if playing_counts['top_draws'] else [],
                tables=tables)


def main():
    if len(sys.argv)==3 and sys.argv[1]=='--limits' and sys.argv[2] in ('bounds','exact'):
        limits = {('777b54a91f73e9a6',i):0 for i in (0,1,2,4)}
        if sys.argv[2]=='bounds': limits.update({(p,i):end for p,slots in END.items() for i,end in slots.items()})
        print(','.join(f'{p}.{i}={end}' for (p,i),end in sorted(limits.items())))
        return 0
    if len(sys.argv)==4 and sys.argv[1] in ('--draws','--cuts'):
        path = Path(sys.argv[2])
        if path.is_dir(): path /= 'log.txt'
        try:
            rows, terminal, shadow = log(path, allow_torn=True)
            picture = int(sys.argv[3])
            require(1 <= picture <= len(rows), 'picture outside run')
            require(rows[picture-1] is not None, f'picture {picture} is torn and unavailable')
            draws = dearest(path, picture, picture)
            with path.open(errors='replace') as source:
                raw = next((line for line in source if f'coh_paper p={picture} ' in line), '')
            details = re.findall(r' (?:dear|denied)\.\d+=[^ ]+',raw)
            if sys.argv[1]=='--cuts':
                row = rows[picture-1]
                require('cuts.true' in row, 'P9 pass details required')
                cuts = [cut_detail(c) for c in re.findall(r' cut\.\d+=([^ ]+)',raw)]
                require(len(cuts)==row['cuts'], 'incomplete cut list')
                if 'true_places' in row:
                    places = {int(i):int(n) for i,n in re.findall(r' places\.(\d+)=(\d+)',raw)}
                    for i,c in enumerate(cuts,1): c['places'] = places.get(i,0)
                if 'streamed_places' in row:
                    for i,v in re.findall(r' binds\.(\d+)=([0-9,]+)',raw):
                        cuts[int(i)-1]['by_bind'] = dict(zip(BIND_KINDS,map(int,v.split(','))))
                ranked = sorted((c for c in cuts if c['kind']=='true'),
                                key=lambda c:(c['attachment_samples'],c['bytes']),reverse=True)
                counts = {k:row['cuts.'+k] for k in CUTS}
                if 'as_today_places' in row:
                    counts['as_today'] = row['cuts.as_today']
                    counts['anyway'] -= counts['as_today']
                    for c in cuts:
                        if c['end']=='as_today': c['kind'] = 'as_today'
                print(json.dumps(dict(picture=picture, counts=counts, as_today_places=row.get('as_today_places'),
                    streamed_places=row.get('streamed_places'),true_places=row.get('true_places'),rank_by='attachment samples, not time',dearest=ranked[:10],cuts=cuts)))
                return 0
            require(draws or details, 'no charged draw details: P4 required; empty is not proof')
            row = rows[picture-1]
            print(json.dumps(dict(picture=picture, terminal=terminal, shadow=shadow, dearest=draws[:10], reads=details,
                                  runners_up=draws[10:], totals={k:v for k,v in row.items() if k.startswith(('fill.', 'reason.'))}),
                             allow_nan=False))
            return 0
        except (OSError,ValueError,TypeError,KeyError,IndexError) as e:
            print(json.dumps(dict(verdict='INVALID',reason=str(e))))
            return 2
    p = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('run',type=Path); p.add_argument('game'); p.add_argument('first',type=int); p.add_argument('last',type=int)
    p.add_argument('--min-draws',type=int,required=True)
    for path in ('prices','tools','binary','threads'): p.add_argument('--'+path,type=Path)
    p.add_argument('--thread',action='append')
    a = p.parse_args(); a.thread = a.thread or ['GPUBack']
    try:
        r = report(a)
        print(json.dumps(r,allow_nan=False))
        return 0 if r['verdict']=='MEASURED_FOR_REVIEW' else 1
    except (OSError,ValueError,TypeError,KeyError,IndexError,subprocess.SubprocessError) as e:
        print(json.dumps(dict(verdict='INVALID',reason=str(e))))
        return 2


if __name__ == '__main__':
    sys.exit(main())
