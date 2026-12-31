#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Compare reviewed source windows with a checkout. Does not launch TLC."""

import argparse
import hashlib
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parent


def definition(line, name):
    # Match the convention used when recording the reviewed overload sets.
    code = line.split('//')[0].strip()
    match = re.search(rf'(?<![.>\w])~?{re.escape(name)}\b(?!\s*[.,;)\]])', code)
    if not match or re.match(r'(if|while|for|return|else|switch|case|const auto|auto|\}|using|friend)\b', code):
        return False
    return not (code.endswith(';') or '[&' in code or re.match(r'\s*\(\[(?!\[)', code[match.end():])
                or re.search(r'[=(!?+]|&&|\|\||->', code[:match.start()]))


def visible_lines(lines):
    # Mask comments and literals only for discovery. Preserve columns and line numbers.
    hidden = re.compile(r'//[^\n]*|/\*.*?(?:\*/|\Z)|R"([^\s()\\]{0,16})\(.*?\)\1"|'
                        r'''"(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])' ''', re.S | re.X)
    code = hidden.sub(lambda m: re.sub(r'[^\n]', ' ', m[0]), ''.join(lines)).splitlines(keepends=True)
    depth = 0
    disabled = None
    for i, line in enumerate(code):
        directive = re.match(r'\s*#\s*(if|ifdef|ifndef|elif|else|endif)\b(.*)', line)
        if directive:
            op, condition = directive.groups()
            if op in ('if', 'ifdef', 'ifndef'):
                depth += 1
            elif depth == disabled:
                disabled = None
            if op == 'endif':
                depth -= 1
            elif op in ('if', 'elif') and disabled is None and condition.strip() in ('0', '(0)'):
                disabled = depth
        if disabled is not None:
            code[i] = ''
    return code


def hashes(lines, name, mode, visible=None):
    if visible is None:
        visible = visible_lines(lines)
    word = re.compile(rf'\b{re.escape(name)}\b')
    found = set()
    for start, line in enumerate(visible):
        if not word.search(line):
            continue
        if mode == 'all' and not (definition(line, name) or re.match(r'(class|struct) ', line)):
            continue
        indent = line[:len(line) - len(line.lstrip())]
        for end in range(start, min(start + 16, len(lines))):
            code = visible[end]
            if '{' in code:
                break
            if ';' in code:
                end = len(lines)
                break
        else:
            continue
        if end == len(lines):
            continue
        if '}' not in code.split('{', 1)[1] or not re.search(r'\}\s*;?\s*$', code):
            close = re.compile('^' + indent + r'\}\s*;?\s*$')
            end += 1
            while end < len(lines) and not close.match(visible[end]):
                end += 1
        if end < len(lines):
            body = ''.join(lines[start:end + 1])
            found.add(hashlib.sha256(body.encode()).hexdigest())
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=ROOT.parents[1] / 'src',
                        help='alternative src directory')
    args = parser.parse_args()
    rows = (ROOT / 'bindings.tsv').read_text().splitlines()
    if len(rows) < 4 or rows[-1] != f'# end {len(rows) - 3}':
        sys.exit('empty or incomplete binding table')
    seen = set()
    changes = 0
    current = None
    for row in rows[2:-1]:
        rel, name, groups, mode, digests = row.split('\t')
        expected = set(digests.split())
        if (mode not in ('all', 'listed') or not expected or (rel, name) in seen
                or any(not re.fullmatch('[a-f0-9]{64}', h) for h in expected)):
            sys.exit(f'invalid binding: {rel}:{name}')
        seen.add((rel, name))
        if current != rel:
            path = args.source / rel
            text = path.read_text() if path.is_file() else ''
            if re.search(r'/(?:\\[ \t]*\n)+[*/]', text):
                sys.exit(f'{rel}: ambiguous comment opener across a line splice')
            lines = text.splitlines(keepends=True)
            visible = visible_lines(lines)
            current = rel
        actual = hashes(lines, name, mode, visible)
        if not expected <= actual or (mode == 'all' and expected != actual):
            changes += 1
            print(f'{rel}:{name} [{groups}]', 'changed' if actual else 'missing')
            print('  reviewed:', digests)
            if actual:
                print('  current: ', ' '.join(sorted(actual)))
    print(f'{len(seen)} bindings checked, {changes} changed or missing')
    return int(bool(changes) or not seen)


if __name__ == '__main__':
    sys.exit(main())
