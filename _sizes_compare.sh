#!/usr/bin/env bash
cd /mnt/c/Users/chyfa/.gemini/antigravity/scratch/z8-311-expeed7-models/selftrain || exit 1
for o in rel_0459_p1/build_rel0459_p1 rel_0464_np2k/build_rel0464_np2k; do
  echo "== $o"
  for f in z8_probe_b2p.o z8_probe.o z8_probe_r20.o z8_probe_ppl.o; do
    aarch64-linux-gnu-size -A "$o/$f" | awk -v n="$f" '/^\.text/ {s+=$2} END {print n, s}'
  done
  python3 - "$o/z8_probe_link.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
print("linked", d["size"], "spare", 0x20000 - d["size"])
PY
done
