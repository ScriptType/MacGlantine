#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright 2026 MacGlantine contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Check that a MacGlantine .app runs on any Apple Silicon Mac (M1+) with macOS >= MIN_OS and no
developer tools: every Mach-O is arm64 (not arm64e), minos <= MIN_OS, loads only bundle or system
libraries, own code uses no ISA beyond M1, no build-host paths, KosmicKrisp ICD bundled with a
relative library_path, valid signature with the hypervisor entitlement, LSMinimumSystemVersion = MIN_OS.
With Sparkle (official builds): the framework's layout and the updater keys of the Info.plist.

usage: distcheck.py <app> [--min-os 27.0] [--no-isa] [--expect-id ID] [--expect-feed URL] [--expect-key KEY]
       exit 1 if any check FAILs
"""
import argparse, base64, json, plistlib, re, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument('app')
ap.add_argument('--min-os', default='27.0')
ap.add_argument('--no-isa', action='store_true', help='skip the disassembly scan (slow on big binaries)')
ap.add_argument('--expect-id', help='CFBundleIdentifier must be exactly this (official release: app.glantine)')
ap.add_argument('--expect-feed', help='official release: SUFeedURL must be exactly this')
ap.add_argument('--expect-key', help='official release: SUPublicEDKey must be exactly this')
a = ap.parse_args()
app = Path(a.app).resolve()
C = app / 'Contents'
def ver(s):   # '27' == '27.0' == '27.0.0'
    t = tuple(int(x) for x in s.split('.'))
    return t + (0,) * (3 - len(t))
MIN = ver(a.min_os)
SYS = ('/System/Library/', '/usr/lib/')
HOST = re.compile(rb'/Volumes/|/opt/homebrew|/usr/local/|/Applications/Xcode|/Users/|/Library/Developer/')
# Own code (built with -mcpu=apple-m1): ISA beyond M1 is a hard failure. Third-party libs (ffmpeg,
# dav1d, x264, ...) dispatch at runtime, so hits there are informational.
OWN = {'glantine', 'glantine-cli', 'libvulkan_kosmickrisp.dylib'}
# Mnemonics of features the M1 lacks: BF16/I8MM (M2), WFxT/MOPS/CSSC/RCPC3/SME (M4/M5).
BEYOND_M1 = re.compile(r'\t(bfcvtn?2?|bfdot|bfmmla|bfmlal[bt]|smmla|ummla|usmmla|usdot|sudot|wfet|wfit|'
                       r'smstart|smstop|zero\s+\{za|ld1[bhwdq]\s+\{?za|cpyf?[pme]\w*|set[pme]\w*|'
                       r'ldiapp|stilp|ldapr\s+\w+, \[\w+\], #|(abs|cnt|ctz|smax|smin|umax|umin)\s+[wx]\d)\b')

rows = []  # (status, check, detail)
def res(status, check, detail=''):
    rows.append((status, check, detail))

def run(*cmd):
    return subprocess.run(cmd, capture_output=True, text=True).stdout

def is_macho(p):
    try:
        with open(p, 'rb') as f:
            m = f.read(4)
    except OSError:
        return False
    return m in (b'\xcf\xfa\xed\xfe', b'\xca\xfe\xba\xbe', b'\xbe\xba\xfe\xca')

if not (C / 'Info.plist').is_file():
    sys.exit(f'{app}: not an app bundle')
files = [p for p in C.rglob('*') if p.is_file() and not p.is_symlink()]
machos = [p for p in files if is_macho(p)]
main_exe = C / 'MacOS' / plistlib.loads((C / 'Info.plist').read_bytes())['CFBundleExecutable']
rel = lambda p: str(Path(p).relative_to(C)) if str(p).startswith(str(C)) else str(p)

def info(p):
    lc = run('otool', '-l', str(p))
    hv = run('otool', '-hv', str(p))
    d = dict(path=p, archs=run('lipo', '-archs', str(p)).split(), id=run('otool', '-D', str(p)).splitlines()[1:2],
             deps=[], rpaths=re.findall(r'cmd LC_RPATH\n.*\n\s+path (.*) \(offset', lc),
             minos=re.findall(r'minos (\S+)', lc) + re.findall(r'cmd LC_VERSION_MIN_MACOSX\n.*\n\s+version (\S+)', lc),
             sdk=re.findall(r'\bsdk (\S+)', lc),
             arm64e=any(l.split()[1:3] == ['ARM64', 'E'] for l in hv.splitlines() if l.startswith('MH_MAGIC')))
    for blk in re.split(r'Load command \d+\n', lc):
        m = re.search(r'cmd (LC_LOAD_DYLIB|LC_LOAD_WEAK_DYLIB|LC_REEXPORT_DYLIB|LC_LAZY_LOAD_DYLIB|LC_LOAD_UPWARD_DYLIB)\n.*\n\s+name (.*) \(offset', blk)
        if m:
            d['deps'].append((m.group(2), m.group(1) == 'LC_LOAD_WEAK_DYLIB'))
    with open(p, 'rb') as f:
        data = f.read()
    d['host'] = sorted({m.group(0).decode() + data[m.end():m.end() + 40].split(b'\0')[0].decode('latin1')
                        for m in HOST.finditer(data)})
    return d

with ThreadPoolExecutor(8) as ex:
    infos = {d['path']: d for d in ex.map(info, machos)}


# --- architecture -------------------------------------------------------------------------------
bad = [f'{rel(p)} [{" ".join(d["archs"])}]' for p, d in infos.items() if 'arm64' not in d['archs']]
e = [rel(p) for p, d in infos.items() if d['arm64e']]
res('FAIL' if bad or e else 'PASS', 'arch arm64 (not arm64e)',
    '; '.join(bad + [f'{x} is arm64e' for x in e]) or f'{len(infos)} Mach-O files')

# --- minimum OS ---------------------------------------------------------------------------------
over = sorted((max(map(ver, d['minos'])), rel(p)) for p, d in infos.items() if d['minos'] and max(map(ver, d['minos'])) > MIN)
nominos = [rel(p) for p, d in infos.items() if not d['minos']]
res('FAIL' if over else 'PASS', f'LC_BUILD_VERSION minos <= {a.min_os}',
    (f'{len(over)} over: ' + ', '.join(f'{Path(r).name}={".".join(map(str, v))}' for v, r in over[:12])
     + (' ...' if len(over) > 12 else '')) if over else f'max {".".join(map(str, max(max(map(ver, d["minos"])) for d in infos.values() if d["minos"])))}')
if nominos:
    res('WARN', 'Mach-O without LC_BUILD_VERSION', ', '.join(nominos))
# Own code is built for exactly the minimum (a stale emulator or KosmicKrisp build for an older target fails here)
own_off = [f'{p.name}={",".join(d["minos"]) or "none"}' for p, d in infos.items() if p.name in OWN and (not d['minos'] or any(ver(v) != MIN for v in d['minos']))]
res('FAIL' if own_off else 'PASS', f'own code minos = {a.min_os}', ', '.join(own_off) or ', '.join(sorted(p.name for p in infos if p.name in OWN)))
pl = plistlib.loads((C / 'Info.plist').read_bytes())
lsmin = pl.get('LSMinimumSystemVersion')
res('PASS' if lsmin and ver(lsmin) == MIN else 'FAIL', f'Info.plist LSMinimumSystemVersion = {a.min_os}', str(lsmin))

# --- dependencies -------------------------------------------------------------------------------
exe_dir = main_exe.parent
def resolve(dep, d):
    if dep.startswith(SYS):
        return 'sys'
    cands = []
    if dep.startswith('@executable_path/'):
        cands = [exe_dir / dep[len('@executable_path/'):]]
    elif dep.startswith('@loader_path/'):
        cands = [d['path'].parent / dep[len('@loader_path/'):]]
    elif dep.startswith('@rpath/'):
        for r in d['rpaths'] + infos.get(main_exe, {'rpaths': []})['rpaths']:
            r = r.replace('@loader_path', str(d['path'].parent)).replace('@executable_path', str(exe_dir))
            cands.append(Path(r) / dep[len('@rpath/'):])
    else:
        return None
    for c in cands:
        c = c.resolve()
        if c.is_file() and str(c).startswith(str(C)):
            return c
    return None
missing = []
for p, d in infos.items():
    for dep, weak in d['deps']:
        if resolve(dep, d) is None and not weak:
            missing.append(f'{rel(p)} -> {dep}')
res('FAIL' if missing else 'PASS', 'deps inside bundle or system',
    '; '.join(missing[:15]) + (f' ... ({len(missing)})' if len(missing) > 15 else ''))
# Every symbol imported from a bundled library must be exported by it (catches a bundled lib of
# another version than the one linked against, e.g. bottles replaced for the min OS).
def leaf(path):
    n = Path(path).name
    return n[:-len('.dylib')] if n.endswith('.dylib') else n
bundled = {leaf(p): p for p in infos if p.suffix == '.dylib' or '.framework/' in str(p)}
def exports(p):
    return p, set(re.findall(r'^\s+(?:0x[0-9A-F]+|\[re-export\])\s+(\S+)', run('dyld_info', '-exports', str(p)), re.M))
def imports(p):
    return p, re.findall(r'^\s+0x[0-9A-F]+\s+(\S+)\s+(\[weak-import\]\s+)?\(from ([^)]+)\)', run('dyld_info', '-imports', str(p)), re.M)
with ThreadPoolExecutor(8) as ex:
    exp = dict(ex.map(exports, bundled.values()))
    imp = dict(ex.map(imports, infos))
unbound = []
for p, syms in imp.items():
    for sym, weak, lib in syms:
        t = bundled.get(lib)
        if t is not None and not weak and sym not in exp[t]:
            unbound.append(f'{rel(p)}: {sym} from {lib}')
res('FAIL' if unbound else 'PASS', 'imports exported by bundled libs',
    '; '.join(unbound[:8]) + (f' ... ({len(unbound)})' if len(unbound) > 8 else ''))
outside_rp = [f'{rel(p)}: {r}' for p, d in infos.items() for r in d['rpaths'] if not r.startswith(('@loader_path', '@executable_path'))]
res('FAIL' if outside_rp else 'PASS', 'LC_RPATH only bundle-relative', '; '.join(outside_rp))

# --- ISA beyond M1 ------------------------------------------------------------------------------
if not a.no_isa:
    def isa(p):
        out = subprocess.run(['objdump', '-d', '--no-show-raw-insn', '--mattr=+all', str(p)],
                             capture_output=True, text=True).stdout
        hits = {}
        for m in BEYOND_M1.finditer(out):
            k = m.group(1).split()[0]
            hits[k] = hits.get(k, 0) + 1
        return p, hits
    targets = [p for p in infos if p.name in OWN]
    others = [p for p in infos if p.name not in OWN]
    with ThreadPoolExecutor(8) as ex:
        own = list(ex.map(isa, targets))
        third = [(p, h) for p, h in ex.map(isa, others) if h]
    own_hits = [(p, h) for p, h in own if h]
    res('FAIL' if own_hits else 'PASS', 'own code: no ISA beyond M1',
        '; '.join(f'{p.name}: {h}' for p, h in own_hits) or ', '.join(p.name for p in targets) + ' clean')
    if third:
        res('INFO', 'third-party ISA beyond M1 (runtime-dispatched?)',
            '; '.join(f'{p.name}: {sum(h.values())}' for p, h in third))

# --- build-host paths ---------------------------------------------------------------------------
own_host = [(p, d['host']) for p, d in infos.items() if d['host'] and p.name in OWN]
third_host = [(p, d['host']) for p, d in infos.items() if d['host'] and p.name not in OWN]
text_host = []
for p in files:
    if p.suffix in ('.json', '.plist', '.conf', '.txt', '.ini') and HOST.search(p.read_bytes()):
        text_host.append(rel(p))
res('FAIL' if own_host or text_host else 'PASS', 'no host paths in own code / config',
    '; '.join([f'{p.name}: {len(h)} e.g. {h[0]}' for p, h in own_host] + [f'{t} (text)' for t in text_host]))
if third_host:
    res('INFO', 'host paths in third-party libs (compiled-in defaults)',
        f'{len(third_host)} files, e.g. ' + '; '.join(f'{p.name}: {h[0]}' for p, h in third_host[:4]))

# --- Vulkan loader + KosmicKrisp ICD ------------------------------------------------------------
loader = C / 'Frameworks/libvulkan.1.dylib'
res('PASS' if loader.is_file() and loader in infos else 'FAIL', 'Vulkan loader Frameworks/libvulkan.1.dylib',
    'present' if loader.is_file() else 'missing: no game starts (there is no other driver)')
mvk = sorted(str(f.relative_to(C)) for f in C.rglob('libMoltenVK*'))
res('FAIL' if mvk else 'PASS', 'no MoltenVK in the bundle', ', '.join(mvk) if mvk else 'none')
icds = sorted((C / 'Resources/vulkan/icd.d').glob('*.json'))
if not icds:
    res('FAIL', 'KosmicKrisp ICD in Resources/vulkan/icd.d', 'no ICD JSON')
for j in icds:
    try:
        lp = json.loads(j.read_text())['ICD']['library_path']
    except (ValueError, KeyError) as ex:
        res('FAIL', f'ICD {j.name}', f'unreadable: {ex}'); continue
    lib = (j.parent / lp).resolve()
    ok = not lp.startswith('/') and lib.is_file() and str(lib).startswith(str(C)) and lib in infos
    res('PASS' if ok else 'FAIL', f'ICD {j.name} relative library_path', f'{lp} -> {rel(lib) if ok else "not in bundle"}')

# --- signature + entitlements -------------------------------------------------------------------
v = subprocess.run(['codesign', '--verify', '--deep', '--strict', str(app)], capture_output=True, text=True)
res('PASS' if v.returncode == 0 else 'FAIL', 'codesign --verify --deep --strict', (v.stderr.strip().splitlines() or ['ok'])[-1])
dv = subprocess.run(['codesign', '-dvv', str(app)], capture_output=True, text=True).stderr
ent = subprocess.run(['codesign', '-d', '--entitlements', '-', '--xml', str(main_exe)], capture_output=True).stdout
try:
    ents = plistlib.loads(ent) if ent.strip() else {}
except Exception:
    ents = {}
res('PASS' if ents.get('com.apple.security.hypervisor') is True else 'FAIL', 'entitlement com.apple.security.hypervisor',
    ', '.join(k for k, v in ents.items() if v) or 'none')
fl = re.search(r'flags=\S+', dv)
runtime = bool(fl) and 'runtime' in fl.group(0)
if runtime and not ents.get('com.apple.security.cs.disable-library-validation'):
    res('FAIL', 'hardened runtime needs disable-library-validation', 'ad-hoc dylibs would be rejected')
adhoc = 'Signature=adhoc' in dv
team = re.search(r'TeamIdentifier=(\S+)', dv)
res('INFO', 'signing', ('ad-hoc' if adhoc else f'team {team.group(1) if team else "?"}')
    + (', hardened runtime' if runtime else '') + '; not notarized: Gatekeeper blocks a downloaded copy'
    ' (System Settings > Privacy & Security > Open Anyway, or xattr -dr com.apple.quarantine)')

if a.expect_id:
    bid = pl.get('CFBundleIdentifier')
    res('PASS' if bid == a.expect_id else 'FAIL', f'CFBundleIdentifier = {a.expect_id}', str(bid))

# --- in-app updates (Sparkle) -------------------------------------------------------------------
# The updater is there when the executable links Sparkle; the framework must be there exactly then.
sp = C / 'Frameworks/Sparkle.framework'
linked = any('Sparkle.framework/' in dep for dep, _ in infos.get(main_exe, {'deps': []})['deps'])
if linked != sp.exists():
    res('FAIL', 'Sparkle linked = Sparkle.framework bundled',
        'the executable links Sparkle, no framework' if linked else 'stale framework, the executable does not link it')
if linked or sp.exists() or a.expect_feed or a.expect_key or 'SUFeedURL' in pl:
    links = ['Versions/Current', 'Sparkle', 'Resources', 'Autoupdate', 'Updater.app']
    broken = [x for x in links if not (sp / x).is_symlink() or not (sp / x).exists()]
    broken += [x for x in ('Versions/B/Autoupdate', 'Versions/B/Updater.app/Contents/MacOS/Updater')
               if not (sp / x).is_file() or not (sp / x).stat().st_mode & 0o111]
    broken += [f'{x} present' for x in ('Versions/B/XPCServices', 'XPCServices') if (sp / x).exists() or (sp / x).is_symlink()]
    res('FAIL' if broken else 'PASS', 'Sparkle.framework layout', '; '.join(broken) or 'symlinks, helpers, no XPC services')
    feed, key = pl.get('SUFeedURL', ''), pl.get('SUPublicEDKey', '')
    want = {'SUVerifyUpdateBeforeExtraction': True, 'SURequireSignedFeed': True,
            'SUSignedFeedFailureExpirationInterval': 0, 'SUAllowsAutomaticUpdates': False}
    wrong = [f'{k}={pl.get(k)!r}' for k, v in want.items() if pl.get(k) != v or type(pl.get(k)) is not type(v)]
    if not feed.startswith('https://'):
        wrong.append(f'SUFeedURL={feed!r}')
    try:
        if len(base64.b64decode(key, validate=True)) != 32:
            wrong.append('SUPublicEDKey is not 32 bytes')
    except ValueError:
        wrong.append(f'SUPublicEDKey={key!r}')
    if pl.get('SUEnableAutomaticChecks', True) is not True:
        wrong.append(f'SUEnableAutomaticChecks={pl.get("SUEnableAutomaticChecks")!r}')
    if a.expect_feed and feed != a.expect_feed:
        wrong.append(f'SUFeedURL {feed!r} != expected')
    if a.expect_key and key != a.expect_key:
        wrong.append(f'SUPublicEDKey {key!r} != expected')
    res('FAIL' if wrong else 'PASS', 'Sparkle Info.plist keys', '; '.join(wrong) or feed)
    short, build = pl.get('CFBundleShortVersionString'), pl.get('CFBundleVersion')
    res('PASS' if short and short == build else 'FAIL', 'CFBundleVersion = CFBundleShortVersionString',
        f'{build} / {short}')
    res('INFO', 'update checks', 'daily from the first start (SUEnableAutomaticChecks)'
        if 'SUEnableAutomaticChecks' in pl else 'Sparkle asks at the second start')

# --- report -------------------------------------------------------------------------------------
w = max(len(r[1]) for r in rows)
print(f'distcheck {app}  (min macOS {a.min_os}, {len(infos)} Mach-O)')
for s, c, d in rows:
    print(f'  {s:4}  {c:<{w}}  {d}')
fails = sum(r[0] == 'FAIL' for r in rows)
print(f'RESULT {"FAIL" if fails else "PASS"} ({fails} failing)')
sys.exit(1 if fails else 0)
