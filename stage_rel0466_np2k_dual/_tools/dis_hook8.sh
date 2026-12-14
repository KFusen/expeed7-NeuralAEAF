#!/usr/bin/env bash
set -eu
cd /mnt/c/Users/chyfa/.gemini/antigravity/scratch/z8-311-expeed7-models/selftrain/z8_probe
python3 - <<'PY'
d = open("/root/z8-work/main-stock.bin", "rb").read()
BASE = 0x40160000
for name, lo, hi in [
    ("r19_hook8", 0x40DFFC00, 0x40DFFCA0),
    ("r16_hook8", 0x40E06C40, 0x40E06CD0),
    ("r19_func", 0x40DFF8E0, 0x40DFF970),
]:
    open("/tmp/%s.bin" % name, "wb").write(d[lo - BASE:hi - BASE])
    print(name, hex(lo), hex(hi))
PY
for f in r19_hook8 r16_hook8 r19_func; do
  echo "==== $f ===="
  base=$(python3 -c "print({'r19_hook8':'0x40DFFC00','r16_hook8':'0x40E06C40','r19_func':'0x40DFF8E0'}['$f'])")
  aarch64-linux-gnu-objdump -D -b binary -m aarch64 --adjust-vma=$base /tmp/$f.bin | sed -n '7,120p'
done
