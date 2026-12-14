"""p2_cv_blocks.py - per-block characterisation of the two Cv_Table LUTs.

Established by p2_cv_analyze: both tables are arrays of float32 organised as
1000-value blocks (negative step exactly at every multiple of 1000).
This script asks: what is each block? sigmoid LUT? linear clamp? slice of a
global ramp? and what do the block counts (12 animal / 32 vehicle) mean?
"""
import os

import numpy as np

import p2_elf

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "tables_dump.txt")
L = []


def P(s=""):
    L.append(s)


def get(va, sz):
    d = p2_elf.data()
    off, _ = p2_elf.va2off(va)
    return np.frombuffer(d[off:off + sz], dtype="<f4").astype(np.float64)


def block_report(name, va, sz, blk=1000):
    a = get(va, sz)
    n = len(a)
    nb = n // blk
    P("")
    P("=" * 100)
    P("CV BLOCK REPORT %s VA=0x%08X floats=%d blocks=%d x %d" % (name, va, n, nb, blk))
    P("=" * 100)
    P("%-4s %-12s %-12s %-12s %-8s %-9s %-12s %-12s"
      % ("blk", "y[0]", "y[999]", "y.min", "mono", "n_neg", "sigmoid-ish", "logit slope"))
    for b in range(nb):
        y = a[b * blk:(b + 1) * blk]
        d = np.diff(y)
        yc = np.clip(y, 1e-9, 1 - 1e-9)
        lg = np.log(yc / (1 - yc))
        dl = np.diff(lg)
        mono = bool(np.all(d >= 0))
        P("%-4d %-12.6g %-12.6g %-12.6g %-8s %-9d %-12s %.4f..%.4f"
          % (b, y[0], y[-1], y.min(), mono, int(np.sum(d < 0)),
             "lin" if dl.std() < 1e-3 * max(abs(dl.mean()), 1e-9) else "no",
             dl.min(), dl.max()))
    P("")
    P("-- block endpoints table --")
    P("blk  y[0]        y[last]     (float bits of y[0], y[last])")
    for b in range(nb):
        y = a[b * blk:(b + 1) * blk]
        P("%-4d %-11.8g %-11.8g 0x%08X 0x%08X"
          % (b, y[0], y[-1],
             np.float32(y[0]).view(np.uint32), np.float32(y[-1]).view(np.uint32)))
    # Are blocks slices of one another (same shape shifted)?
    P("")
    P("-- are blocks identical up to a shift/scale? --")
    base = a[:blk]
    for b in range(1, nb):
        y = a[b * blk:(b + 1) * blk]
        # find idx j in base minimizing |base[j] - y[0]|
        j = int(np.argmin(np.abs(base - y[0])))
        m = min(blk - j, blk)
        err = np.abs(base[j:j + m] - y[:m]).max()
        P("  blk %-2d matches base from idx %-4d for %-4d vals, maxabs_err=%.3g"
          % (b, j, m, err))
    # gradient shape of block 0: local slope monotone?
    P("")
    P("-- block 0 slope shape (d[i] / d[i-1]) --")
    d0 = np.diff(a[:blk])
    d0 = d0[d0 > 0]
    P("  slope min=%.6g max=%.6g first=%.6g last=%.6g; slope increasing? %s"
      % (d0.min(), d0.max(), d0[0], d0[-1], bool(np.all(np.diff(d0) >= 0))))


def main():
    P("")
    P("#" * 100)
    P("# SECTION G - Cv_Table 1000-value block characterisation")
    P("#" * 100)
    block_report("animal", 0x421F17DC, 0xBB80)
    block_report("vehicle", 0x421FD3B4, 0x1F400)
    with open(OUT, "a", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
