#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright 2026 MacGlantine Project
# SPDX-License-Identifier: GPL-3.0-or-later
"""Every place that makes a writable pointer into guest memory has a row in guest_writers.tsv.

The raw getters of guest memory return const, so a store past the functions that tell the caches does not compile. What
is left are the ways around const, and this counts them:
  write       a function of Common::GuestBytes (common/nx2_guest_writable.h)
  const_cast  any const_cast, also one that has nothing to do with guest memory
  c_cast      a C cast to a pointer, unless to const
  base        the host address all of guest memory starts at, and its clearing (HostMemory)

  guest_writers.py check   exit 1 for a place without a row, a row without its place, or a row without a reason
  guest_writers.py rows    the rows the code needs, in the file's form; new ones with the reason "?"

A row: file, kind, count, reason, the line of code (white space as one blank). Not seen: a pointer made from an address
that was kept as a number, and the inside of core/memory.cpp, whose own pointers stay writable.
"""
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TABLE = Path(__file__).with_name("guest_writers.tsv")
FOLDERS = ("audio_core", "common", "core", "hid_core", "video_core")
KINDS = {
    "write": re.compile(r"\bGuestBytes\b"),
    "const_cast": re.compile(r"\bconst_cast\s*<"),
    # (any type but const ones and the x86 registers of vic.cpp)
    "c_cast": re.compile(r"(?<![\w>\])])\((?!const |__m)(?:struct |unsigned )?[A-Za-z_][\w:<>]*(?<!:)\s*\*+\)\s*(?!(?:const|noexcept|override)\b)[\w(&\"*]"),
    "base": re.compile(r"(?:\.|->)(?:(?:Backing|Virtual)BasePointer|ClearBackingRegion)\s*\("),
}
STRING = re.compile(r'"(?:\\.|[^"\\])*"')
OWN = {"common/nx2_guest_writable.h", "common/host_memory.cpp", "common/host_memory.h"}


def places() -> Counter:
    found = Counter()
    for folder in FOLDERS:
        for path in sorted((ROOT / "src" / folder).rglob("*")):
            name = path.relative_to(ROOT / "src").as_posix()
            if path.suffix not in (".cpp", ".h", ".inc", ".mm") or name in OWN:
                continue
            text = path.read_text(errors="replace")
            if not any(kind.search(text) for kind in KINDS.values()):
                continue
            for line in text.splitlines():
                bare = STRING.sub('""', line).split("//", 1)[0]
                for kind, pattern in KINDS.items():
                    if count := len(pattern.findall(bare)):
                        found[name, kind, " ".join(line.split("//", 1)[0].split())] += count
    return found


def table() -> dict:
    rows = {}
    for line in TABLE.read_text().splitlines():
        if line and not line.startswith("#"):
            name, kind, count, reason, code = line.split("\t")
            rows[name, kind, code] = int(count), reason
    return rows


def main() -> int:
    mode = sys.argv[1] if len(sys.argv) == 2 else ""
    if mode not in ("check", "rows"):
        print(__doc__)
        return 2
    found = places()
    rows = table() if TABLE.exists() else {}
    if mode == "rows":
        for (name, kind, code), count in sorted(found.items()):
            print(name, kind, count, rows.get((name, kind, code), (0, "?"))[1], code, sep="\t")
        return 0
    wrong = 0
    for key in sorted(found.keys() | rows.keys()):
        name, kind, code = key
        count, reason = rows.get(key, (0, ""))
        if found[key] != count:
            print(f"src/{name}: error: {kind}, {found[key]} in the code, {count} in tools/nx2/guest_writers.tsv: {code}")
        elif reason in ("", "?"):
            print(f"src/{name}: error: {kind} without a reason in tools/nx2/guest_writers.tsv: {code}")
        else:
            continue
        wrong += 1
    if not found:
        print("src: error: nothing found, wrong folder?")
        wrong = 1
    if wrong:
        print("A store into guest memory has to tell the caches (Memory::Write*, MemoryManager::WriteBlock, StoreScope,\n"
              "StoreBacking). If the place is right as it is: a row with its reason, `guest_writers.py rows` prints it.")
    else:
        print(f"guest writers: {sum(found.values())} places, {len(rows)} rows")
    return 1 if wrong else 0


if __name__ == "__main__":
    sys.exit(main())
