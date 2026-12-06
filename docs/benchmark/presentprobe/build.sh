#!/bin/zsh
# build.sh [--test]: builds presentprobe.dylib (arm64, ad-hoc signed); --test also builds and runs the
# offscreen self-test with the probe injected and checks the JSONL it wrote.
set -e
H=${0:A:h}; cd $H
clang -arch arm64 -dynamiclib -O2 -fobjc-arc -Wall -Wextra -mmacosx-version-min=15.0 \
  -framework Foundation -framework Metal -framework QuartzCore -o presentprobe.dylib presentprobe.m
codesign -f -s - presentprobe.dylib
shasum -a 256 presentprobe.dylib
if [[ $1 == --test ]]; then
  clang -arch arm64 -O2 -fobjc-arc -mmacosx-version-min=15.0 -framework Metal -framework QuartzCore \
    -o selftest selftest.m
  rm -f selftest.jsonl
  DYLD_INSERT_LIBRARIES=$H/presentprobe.dylib PRESENTPROBE_OUT=$H/selftest.jsonl ./selftest
  python3 -I - $H/selftest.jsonl <<'EOF'
import json, sys
recs = [json.loads(l) for l in open(sys.argv[1])]
kinds = {}
for r in recs: kinds[r['k']] = kinds.get(r['k'], 0) + 1
print('selftest records:', kinds)
assert kinds.get('h') == 1, 'no header'
assert kinds.get('p', 0) >= 1, 'no presented-handler records'
assert kinds.get('m', 0) >= 1, 'no memory record'
print('selftest OK')
EOF
fi
