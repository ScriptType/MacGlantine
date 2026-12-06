#!/usr/bin/env python3
"""EDEN_NX2_SGATE_LOG frames that lost fallback-class storage bindings.

Reads the `{"t":"sgate",...}` lines of a log (stderr of a run with EDEN_NX2_SGATE_LOG=1 and the
perf window). A frame whose fb count is at least --drop (4) below the frame two presents earlier
(the count alternates between two values) is a hit: prints the entries missing against that
frame, each with null=exact (same entry in the hit frame's null list), null=slot (same shader,
stage and binding index there) or null=no. Last line: hits per A/B phase.

  python3 tools/nx2/sgate_diff.py <log> [--drop N] [--max N]
"""
import argparse
import collections
import json
import sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    ap.add_argument("--drop", type=int, default=4)
    ap.add_argument("--max", type=int, default=50, help="hit frames printed in full")
    a = ap.parse_args()
    frames = {}
    with open(a.log, errors="replace") as f:
        for line in f:
            if line.startswith('{"t":"sgate"'):
                d = json.loads(line)
                frames[d["p"]] = d
    hits = collections.Counter()
    frames_per_ab = collections.Counter(d["ab"] for d in frames.values())
    printed = 0
    for p in sorted(frames):
        cur, ref = frames[p], frames.get(p - 2)
        if ref is None or len(cur["fb"]) > len(ref["fb"]) - a.drop:
            continue
        hits[cur["ab"]] += 1
        if printed >= a.max:
            continue
        printed += 1
        missing = collections.Counter(map(tuple, ref["fb"])) - collections.Counter(map(tuple, cur["fb"]))
        null_exact = set(map(tuple, cur["null"]))
        null_slot = {e[:3] for e in null_exact}
        print(f"p={p} ab={cur['ab']} fb={len(cur['fb'])} ref_p={p - 2} ref_fb={len(ref['fb'])} "
              f"missing={sum(missing.values())} null={len(cur['null'])} ref_null={len(ref['null'])}")
        for e, n in sorted(missing.items()):
            where = "exact" if e in null_exact else "slot" if e[:3] in null_slot else "no"
            print(f"  {e[0]} st={e[1]} b={e[2]} gpu={e[3]} size={e[4]:#x} w={e[5]}"
                  f"{f' x{n}' if n > 1 else ''} null={where}")
    print("hits " + " ".join(f"ab{k}={hits[k]}/{frames_per_ab[k]}" for k in sorted(frames_per_ab))
          + f" frames={len(frames)}")


if __name__ == "__main__":
    sys.exit(main())
