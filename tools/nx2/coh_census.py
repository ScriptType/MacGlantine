#!/usr/bin/env python3
"""coh_census.py FILE [FILE...] [--top N] [--image VA] [--json] [--from P] [--to P]

Summarises an EDEN_NX2_COH_CENSUS file (src/video_core/nx2_coh_census.h): the links (an image
and a buffer-side site over the same guest bytes), the events per pair by class, the content
probes and the direct_tex_conflict hits. One compact table each; --json prints one object.

Classes: sr stale-read candidate, sw partial write through a stale view, br read made coherent
by a bridge, ob overwritten before use, ux unknown extent, ss stale source of a copy, wb
write-back over newer bytes, fi flush-order inversion, ev last holder deleted, me a write the
fabric did not emit, xe an emit that came with a materialisation and no write (EDEN_NX2_COH).
Counts: n/Npure (the acting view holds no newer write of its own) /Nun (rests on a guess: an
unproven extent, or a CPU read fault's invalidation taken as a store).
Direction: b = the buffer side acted (the image is the other view), i = the image side acted,
x = two images over the same bytes, m = no image involved. Other: r guest memory, b buffer
copy, i image.
"GPU state lost": bytes the GPU wrote through a buffer copy, never written back, then replaced
by an upload from guest memory (up) or claimed by an inexact CPU store (inv).
"""
import argparse, collections, json, sys

KINDS = {0: 'none', 1: 'ubo', 2: 'ssbo', 3: 'texbuf', 4: 'imgbuf', 5: 'tex', 6: 'img', 7: 'vertex',
         8: 'index', 9: 'indirect', 10: 'attach', 11: 'copy', 12: 'fill', 13: 'clear',
         14: 'upload', 15: 'download', 16: 'cpu', 17: 'helper', 18: 'inline', 19: 'blit'}
CLASSES = ['sr', 'sw', 'br', 'ob', 'ux', 'ss', 'wb', 'fi', 'ev', 'me', 'xe']
STORES = {0: 'trap', 1: 'deferred', 2: 'inline', 3: 'flush', 4: 'cached', 5: 'read', 6: 'unmap', 9: 'void', 10: 'host',
          11: 'collected', 12: 'section end',
          7: 'other', 8: 'report'}


def load(path, first, last):
    d = {'imgs': {}, 'sites': {}, 'links': {}, 'pairs': {}, 'probes': [], 'dtc': [], 'gsl': [],
         'ms': [], 'sinfo': {},
         'k': collections.Counter(), 'presents': 0, 'p0': None, 'p1': None, 'bad': 0}
    with open(path, errors='replace') as f:
        for line in f:
            try:
                r = json.loads(line)
            except ValueError:
                d['bad'] += 1
                continue
            t = r.get('t')
            if t == 'reset':
                # A new emulation session in the same process: the tables start over (sites and
                # shader reach stay valid)
                d.update({'imgs': {}, 'links': {}, 'pairs': {}, 'probes': [], 'dtc': [], 'gsl': [],
                          'ms': [], 'k': collections.Counter(), 'presents': 0, 'p0': None, 'p1': None})
                d['resets'] = d.get('resets', 0) + 1
            elif t == 'end':
                d['end'] = r
            elif t == 'img':
                d['imgs'][r['i']] = r
            elif t == 'site':
                d['sites'][r['s']] = r
            elif t == 'link':
                d['links'][(r['i'], r['s'])] = r
            elif t == 'probe':
                d['probes'].append(r)
            elif t == 'dtc':
                d['dtc'].append(r)
            elif t == 'sinfo':
                d['sinfo'][(r['sh'], r['st'], r['ix'])] = r
            elif t == 'gsl':
                d['gsl'].append(r)
            elif t == 'ms':
                d['ms'].append(r)
            elif t == 'p':
                p = r['p']
                if (first is not None and p < first) or (last is not None and p > last):
                    continue
                d['presents'] += 1
                d['p0'] = p if d['p0'] is None else d['p0']
                d['p1'] = p
                for k, v in r['k'].items():
                    if k in ('cells', 'imgs', 'bm'):
                        d['k'][k] = v
                    elif k == 'ret':
                        d['k']['retires'] += v[0]
                        d['k']['retired_bytes'] += v[1]
                    elif k == 'gsl':
                        # Four values (builds before the split by path): up, inv. Eight: up by a
                        # compared CPU copy, up by a staging copy, inv, up after a read fault
                        names = (('gsl_up', 'gsl_up_bytes', 'gsl_inv', 'gsl_inv_bytes') if len(v) == 4
                                 else ('gsl_up_mapped', 'gsl_up_mapped_bytes', 'gsl_up_staging',
                                       'gsl_up_staging_bytes', 'gsl_inv', 'gsl_inv_bytes',
                                       'gsl_up_unprot', 'gsl_up_unprot_bytes'))
                        for i, name in enumerate(names):
                            d['k'][name] += v[i]
                        if len(v) == 8:
                            d['k']['gsl_up'] += v[0] + v[2] + v[6]
                            d['k']['gsl_up_bytes'] += v[1] + v[3] + v[7]
                    elif isinstance(v, list):
                        for i, x in enumerate(v):
                            d['k'][f'{k}{i}'] += x
                    else:
                        d['k'][k] += v
                for e in r['ev']:
                    key = (e['i'], e['pt'], e['d'])
                    a = d['pairs'].get(key)
                    if a is None:
                        a = d['pairs'][key] = {'id': e['id'], 'i': e['i'], 'pt': e['pt'], 'd': e['d'],
                                               'o': e['o'], 'n': collections.Counter(),
                                               'pu': collections.Counter(),
                                               'un': collections.Counter(),
                                               'by': collections.Counter(), 'pres': set(),
                                               'rs': e['rs'], 'ws': e['ws'], 'br': set(),
                                               'first': p}
                    a['n'][e['c']] += e['n']
                    a['pu'][e['c']] += e.get('pu', 0)
                    a['un'][e['c']] += e.get('un', 0)
                    a['by'][e['c']] += e['by']
                    a['pres'].add(p)
                    a['rs'], a['ws'], a['last'] = e['rs'], e['ws'], p
                    if 'br' in e:
                        a['br'].add(e['br'])
    return d


def site_text(d, s):
    r = d['sites'].get(s)
    if r is None:
        return f's{s}' if s else '-'
    kind = KINDS.get(r['k'], str(r['k']))
    if r['k'] in (16, 18):
        return f"{kind}:{STORES.get(r['ix'], r['ix'])}"
    if r['k'] >= 10:
        return f"{kind}{r['ix']}" if r['ix'] else kind
    sh = r['sh'][:8] if r['sh'].strip('0') else '-'
    return f"{kind}{r['ix']}@st{r['st']}:{sh}"


REJECTS = {0x10000: 'special', 0x10001: 'candidates', 0x10002: 'loaded', 0x10003: 'untracked',
           0x10004: 'stage', 0x10005: 'size', 0x10006: 'immediate', 0x10007: 'loop'}


def reach_text(d, s):
    """What the shader's analysis knows of a storage site's reach ("sinfo")."""
    r = d['sites'].get(s)
    q = d['sinfo'].get((r['sh'], r['st'], r['ix'])) if r and r['k'] == 2 else None
    if q is None:
        return ''

    def rej(x):
        v = int(x, 16)
        return REJECTS.get(v, f'op{v - 1}' if 0 < v < 0x10000 else str(v))
    wb = f"prog{q['wb']}" if q['wb'] else (rej(q['wbr']) if q['wbr'] != '0' else '-')
    rb = f"prog{q['rb']}" if q['rb'] else (rej(q['rbr']) if q['rbr'] != '0' else '-')
    return (f" [shader reach: const {q['static']}B written {q['wsize']}B all {q['asize']}B; "
            f"computed: write {wb} read {rb}]")


def img_text(d, i):
    r = d['imgs'].get(i)
    if r is None:
        return '-' if not i else f'i{i}'
    return f"i{i} {r['va']} {r['w']}x{r['h']}" + (f"x{r['d']}" if r['d'] > 1 else '') + \
        f" f{r['fmt']} l{r['lv']}/{r['ly']} {r['sz']}B"


def party_text(d, pt):
    return img_text(d, int(pt[1:])) if pt[0] == 'i' else site_text(d, int(pt[1:]))


def probe_verdict(r):
    # "at":"pre": taken before the reader's own preparation (its uploads and repairs come after)
    at = f" [{r['at']}-prepare]" if 'at' in r else ''
    # The image dumped is not the one the pair names (two images start at that address)
    if 'want_id' in r and 'id' in r and r['want_id'] != r['id']:
        at += f" [OTHER IMAGE: id {r['id']}, pair's {r['want_id']}]"
    if r.get('cmp') == 'ii':
        return (f"other {r['other']} bytes {r.get('cmp_bytes', r.get('bytes'))} "
                f"img!=other {r['img_img']} nz {r['nz_img']}/{r['nz_other']}{at}")
    if r.get('cmp') != 'ok':
        why = f" ({r['why']})" if 'why' in r else ''
        return r.get('cmp', '?') + why + at
    b = r.get('cmp_bytes', r.get('bytes'))
    return (f"bytes {b} img!=buf {r['img_buf']} img!=ram {r['img_ram']} buf!=ram {r['buf_ram']}"
            f" nz {r['nz_img']}/{r['nz_buf']}/{r['nz_ram']} from_buffer {r.get('from_buffer', '?')}"
            f"{at}")


FABRIC_KINDS = ('cpu', 'inline', 'bind', 'recorded', 'dma', 'unprotect', 'report', 'reprotect',
                'clear')
OP_KINDS = {0: 'draw', 1: 'dispatch', 2: 'clear'}


def gop_summary(path, d, top):
    """The match by guest operation: the "cov" line's denominators and the "gop" lines by class."""
    cov = None
    lines = []
    with open(path) as f:
        for line in f:
            if line.startswith('{"t":"cov"'):
                cov = json.loads(line)
            elif line.startswith('{"t":"gop"'):
                lines.append(json.loads(line))
    if cov is None:
        return
    kinds = lambda key: ' '.join(f"{FABRIC_KINDS[i]}={n}" for i, n in enumerate(cov[key][:9]) if n)
    print(f"-- match by guest operation: {cov['gops']} operations ({cov.get('empty_ops', 0)} with a "
          f"zero count); writes {cov['w']}: matched {cov['w_matched']}, of unproven extent without "
          f"an emit {cov['w_unproven']}, missing emit (ome) {cov['ome']} {cov['ome_by'] or ''}")
    print(f"   emits by kind: {kinds('e')}; matched: {kinds('e_matched')}; possible (not certain, "
          f"no write): {kinds('e_possible') or 'none'}; extra (oxe) {cov['oxe']}: "
          f"{kinds('e_extra') or 'none'}; for untracked images {cov['e_untracked']}")
    print(f"   covered in part (omp) {cov.get('omp', 0)} ({cov.get('omp_bytes', 0)} B uncovered); of the "
          f"unproven writes {cov.get('w_unproven_helper', 0)} are helper passes or copies; emits "
          f"outside their operation {cov.get('e_wrong_op', 0)}; covered in part under a computed "
          f"write bound (not counted) {cov.get('omp_bounded', 0)}, under a copy out of an image "
          f"whose footprint is not known (not counted) {cov.get('omp_extent', 0)}")
    print(f"   clears deferred {cov['clr_waiting']}: realised {cov['clr_realised']}, never recorded "
          f"{cov['clr_unrealised']}, recorded without an emit {cov['clr_no_emit']}; zero-on-load "
          f"{cov['zol']}; clear alias fills {cov['alias_fill']}")
    if 'rep_waiting' in cov:
        print(f"   reports into a window resolved later {cov['rep_waiting']}: copied {cov['rep_realised']}, "
              f"never copied {cov['rep_unrealised_end']}; snapshot copies named {cov['staged_taken']}; "
              f"operation notes off the recording thread {cov['gop_off_recorder']}")
    if 'cpu_stores' in cov:
        by = ' '.join(f"{STORES.get(i, i)}={n}" for i, n in enumerate(cov['mp_by']) if n)
        print(f"   CPU store events (all guest memory) {cov['cpu_stores']}: pages published "
              f"{cov['cpu_published']}, taken back (did not happen) {cov['cpu_void']}, still pending "
              f"at the end {cov['cpu_pending_end']}; guest memory consumed while one was pending "
              f"{cov['cpu_consumed_pending']}, of those never published (mp) {cov['mp']} {by} "
              f"(judged at the end {cov.get('mp_final', 0)}); still pending under an open write epoch "
              f"(not counted) {cov.get('mp_open', 0)}, only by collected host stores never gathered "
              f"(listed) {cov.get('mp_collected', 0)}; host stores whose section ended without their "
              f"publish (msd) {cov.get('sec_dropped', 0)}; pending pages read by an access of "
              f"unproven extent {cov.get('cpu_consumed_unproven', 0)} (not judged); candidates "
              f"dropped {cov.get('cpu_cand_dropped', 0)}")
    seen = collections.Counter()
    first = {}
    for r in lines:
        site = d['sites'].get(r['s']) if r['c'] in ('ome', 'omp') else None
        key = (r['c'], r['v'], OP_KINDS.get(r['ok'], r['ok']),
               site_text(d, r['s']) if site else
               STORES.get(r['k'], r['k']) if r['c'] in ('mp', 'mpo', 'mpc', 'msd') else  # (the store's kind)
               FABRIC_KINDS[r['k']] if r['k'] < 9 else r['k'])
        seen[key] += 1
        first.setdefault(key, r)
    for key, n in seen.most_common(top):
        r = first[key]
        print(f"   {key[0]} view {key[1]} in a {key[2]} op, {key[3]}: {n} lines, first op {r['op']} "
              f"p{r['p']} image {r['i']} at {r['ph']}+{r['n']} | other side: {r.get('o', '')}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument('files', nargs='+')
    ap.add_argument('--top', type=int, default=40)
    ap.add_argument('--image', help='only pairs and links of the image at this GPU address (hex)')
    ap.add_argument('--json', action='store_true')
    ap.add_argument('--from', dest='first', type=int)
    ap.add_argument('--to', dest='last', type=int)
    ap.add_argument('--all', action='store_true', help='also pairs with only br/ob events')
    a = ap.parse_args()
    for path in a.files:
        d = load(path, a.first, a.last)
        want = None
        if a.image:
            want = {i for i, r in d['imgs'].items() if r['va'] == a.image.lower().removeprefix('0x')}
        pairs = [p for p in d['pairs'].values() if want is None or p['i'] in want]
        hot = ('sr', 'sw', 'ux', 'ss', 'wb', 'fi', 'ev', 'me', 'xe')
        pairs.sort(key=lambda p: (-sum(p['n'][c] for c in hot), -sum(p['n'].values())))
        links = [l for l in d['links'].values() if want is None or l['i'] in want]
        if a.json:
            out = {'file': path, 'presents': d['presents'], 'range': [d['p0'], d['p1']],
                   'k': dict(d['k']), 'images': len(d['imgs']), 'sites': len(d['sites']),
                   'links': [dict(l, image=img_text(d, l['i']), site=site_text(d, l['s']),
                                  shader_reach=reach_text(d, l['s']).strip())
                             for l in links],
                   'pairs': [{'id': p['id'], 'image': img_text(d, p['i']),
                              'party': party_text(d, p['pt']), 'd': p['d'], 'o': p['o'],
                              'n': dict(p['n']), 'pure': dict(p['pu']), 'unproven': dict(p['un']),
                              'by': dict(p['by']),
                              'presents': len(p['pres']),
                              'first': p['first'], 'last': p.get('last'),
                              'reader': site_text(d, p['rs']), 'writer': site_text(d, p['ws']),
                              'br': sorted(p['br'])} for p in pairs],
                   'probes': d['probes'], 'dtc': d['dtc'], 'gsl': d['gsl'], 'ms': d['ms']}
            print(json.dumps(out))
            continue
        k = d['k']
        n = max(d['presents'], 1)
        print(f"== {path}: presents {d['presents']} ({d['p0']}..{d['p1']}) images {len(d['imgs'])} "
              f"sites {len(d['sites'])} links {len(d['links'])} pairs {len(d['pairs'])} "
              f"probes {len(d['probes'])} dtc {len(d['dtc'])} bad_lines {d['bad']}")
        print('per present: ' + ' '.join(f"{x}={k[x] / n:.1f}" for x in (
            'pass', 'draw', 'disp', 'copy', 'fill', 'clear', 'hdraw', 'hdisp', 'mi', 'mb', 'mr', 'rd',
            'st', 'land', 'up', 'upok') if x in k))
        print('totals: ' + ' '.join(f"{x}={k[x]}" for x in (
            'unp', 'ovf', 'scat', 'nosnap', 'smiss', 'ifill', 'ms', 'candrop', 'retires', 'retired_bytes', 'gsl_up', 'gsl_up_bytes',
            'gsl_up_mapped', 'gsl_up_mapped_bytes', 'gsl_up_staging', 'gsl_up_staging_bytes',
            'gsl_up_unprot', 'gsl_up_unprot_bytes', 'gsl_inv', 'gsl_inv_bytes', 'cells', 'imgs',
            'bm') if x in k))
        if d.get('resets'):
            print(f"!! {d['resets']} session reset(s) in this file: only the last session is shown")
        if d.get('end') and (d['end']['me_pending'] or d['end']['xe_pending']):
            print(f"!! at the end: {d['end']['me_pending']} missing-emit and {d['end']['xe_pending']} "
                  f"extra-emit candidates were still unsettled (not in the tables)")
        if k.get('ovf'):
            print(f"!! WARNING: ovf={k['ovf']}: cells with more images than the oracle has slots; "
                  f"events of the images left out are MISSING from every table below")
        by_class = collections.Counter()
        for p in d['pairs'].values():
            for c, v in p['n'].items():
                by_class[(c, p['d'])] += v
        print('events by class/direction: ' + ' '.join(
            f"{c}_{dr}={v}" for (c, dr), v in sorted(by_class.items())))
        print(f"-- links ({len(links)}): id image | site view da off bound reach w first_present")
        for l in sorted(links, key=lambda l: (l['i'], l['s']))[:a.top]:
            print(f"{l['id']} {img_text(d, l['i'])} | {site_text(d, l['s'])} {l['v']} {l['da']} "
                  f"off {l['off']} bound {l['bound']} reach {l['reach']} w{l['w']} p{l['p']}"
                  f"{reach_text(d, l['s'])}")
        shown = [p for p in pairs if a.all or any(p['n'][c] for c in hot)]
        print(f"-- pairs with events ({len(shown)} of {len(pairs)}; --all for br/ob only): id dir/other image | "
              f"party | class=count(presents) | reader writer | bridges")
        for p in shown[:a.top]:
            cls = ' '.join(f"{c}={p['n'][c]}" + (f"/{p['pu'][c]}pure" if c in ('sr', 'sw', 'ux') else '')
                           + (f"/{p['un'][c]}un" if p['un'][c] else '')
                           for c in CLASSES if p['n'][c])
            print(f"{p['id']} {p['d']}/{p['o']} {img_text(d, p['i'])} | {party_text(d, p['pt'])} | "
                  f"{cls} ({len(p['pres'])}p {p['first']}..{p.get('last')}) | "
                  f"{site_text(d, p['rs'])} <- {site_text(d, p['ws'])} | {','.join(sorted(p['br'])) or '-'}")
        print(f"-- probes ({len(d['probes'])}): pair present class image | verdict")
        for r in d['probes'][:a.top]:
            if want is not None and r['i'] not in want:
                continue
            print(f"{r['pair']} p{r['p']} (asked p{r['asked']}) {CLASSES[r['c']]} {img_text(d, r['i'])} "
                  f"reader {site_text(d, r['s'])} | {probe_verdict(r)}")
        if d['gsl'] or k.get('gsl_up') or k.get('gsl_inv'):
            print(f"-- GPU state lost: up {k.get('gsl_up', 0)} ({k.get('gsl_up_bytes', 0)} B) "
                  f"inv {k.get('gsl_inv', 0)} ({k.get('gsl_inv_bytes', 0)} B); first lines: "
                  f"how da bytes write_seq writer store_kind present (x repeats)")
            seen = collections.Counter()
            first = {}
            for r in d['gsl']:
                key = (r['how'], r['da'], r['n'], r['ws'], r['sk'])
                seen[key] += 1
                first.setdefault(key, r)
            for key, r in list(first.items())[:a.top]:
                via = (f"store {STORES.get(r['sk'], r['sk'])}" if r['how'] == 'inv'
                       else ('via staging copy' if r['sk'] else 'via mapped copy'))
                print(f"{r['how']} {r['da']} {r['n']}B wseq {r['wseq']} writer {site_text(d, r['ws'])} "
                      f"{via} p{r['p']} x{seen[key]}")
        if d['ms']:
            print(f"-- stale DMA mirrors ({len(d['ms'])} lines): " + ' '.join(
                f"{r['da']}+{r['n']}<-{r['src']}@p{r['p']}" for r in d['ms'][:8]))
        gop_summary(path, d, a.top)
        print(f"-- direct_tex_conflict ({len(d['dtc'])} lines): present n at da size shaders | images")
        for r in d['dtc'][:a.top]:
            imgs = '; '.join(f"{i['va']} {i['w']}x{i['h']} f{i['fmt']} {i['sz']}B fl {i['fl']} tick {i['tick']}"
                             for i in r['imgs'])
            sh = r['sh'] if isinstance(r['sh'], str) else ','.join(f"st{st}:{h[:8]}" for st, h in r['sh'])
            print(f"p{r['p']} n{r['n']} {r['at']} {r['da']} {r['size']} {sh} | {imgs}")


if __name__ == '__main__':
    main()
