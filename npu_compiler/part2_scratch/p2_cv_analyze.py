"""p2_cv_analyze.py - structural analysis of the two Cv_Table float32 ramps.

Tests: monotonicity, reset/block structure, sigmoid/power-law fit, and whether
the table is a per-class or per-output-map LUT.
Appends section C to tables_dump.txt.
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
    off, s = p2_elf.va2off(va)
    return np.frombuffer(d[off:off + sz], dtype="<f4")


def analyze(name, va, sz):
    a = get(va, sz).astype(np.float64)
    n = len(a)
    P("")
    P("=" * 100)
    P("CV ANALYSIS: %s  VA=0x%08X bytes=%d floats=%d" % (name, va, sz, n))
    P("=" * 100)
    d = np.diff(a)
    neg = np.where(d < 0)[0]
    P("strictly increasing: %s ; n_negative_steps=%d ; n_zero_steps=%d"
      % (bool(np.all(d > 0)), len(neg), int(np.sum(d == 0))))
    if len(neg):
        P("negative-step positions (i -> i+1): %s" % (neg[:40] + 1).tolist())
    P("first=%.9g (0x%08X)  last=%.9g (0x%08X)"
      % (a[0], np.float32(a[0]).view(np.uint32), a[-1],
         np.float32(a[-1]).view(np.uint32)))
    P("min=%.9g max=%.9g" % (a.min(), a.max()))
    # candidate block sizes
    P("")
    P("-- scanning candidate block counts (does each block restart near the global min?) --")
    for k in (2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 24, 25, 26, 28, 30, 32, 40, 48, 50, 64):
        if n % k:
            continue
        b = a.reshape(k, n // k)
        starts = b[:, 0]
        P("  k=%-3d block=%-6d start[:8]=%s" % (k, n // k,
          " ".join("%.6g" % x for x in starts[:8])))
    # is it sigmoid of an arithmetic ramp?
    P("")
    P("-- functional form tests --")
    eps = 1e-12
    y = np.clip(a, eps, 1 - eps)
    lg = np.log(y / (1 - y))
    dlg = np.diff(lg)
    P("  logit(y): first=%.6f last=%.6f  logit-diff: min=%.6g max=%.6g std=%.6g"
      % (lg[0], lg[-1], dlg.min(), dlg.max(), dlg.std()))
    P("  => logit linear? %s (|std/mean| = %.4g)"
      % (abs(dlg.mean()) > 0 and dlg.std() / abs(dlg.mean()) < 0.01,
         dlg.std() / abs(dlg.mean()) if dlg.mean() else -1))
    # power law y = c*i^p ?
    i = np.arange(1, n + 1, dtype=np.float64)
    for tag, yy in (("y", a), ("1-y", 1 - a)):
        m = (yy > 0)
        p = np.polyfit(np.log(i[m]), np.log(yy[m]), 1)
        pred = np.exp(np.polyval(p, np.log(i[m])))
        err = np.abs(pred - yy[m]).max()
        P("  log-log fit on %s: slope=%.6f intercept=%.6f maxabs_err=%.6g"
          % (tag, p[0], p[1], err))
    # finite differences: is the sequence a polynomial or a 1/x-like table?
    P("  diff[:8]=%s" % np.array2string(d[:8], precision=6))
    P("  diff[-8:]=%s" % np.array2string(d[-8:], precision=6))
    P("  ratio a[i+1]/a[i] first=%.9f last=%.9f" % (a[1] / a[0], a[-1] / a[-2]))
    # exact float bit pattern: are these values from an int16 quantizer?
    u = a.astype(np.float32).view(np.uint32)
    P("  unique float32 count=%d ; mantissa low bits all zero? %s"
      % (len(np.unique(u)), bool(np.all((u & 0x1F) == 0))))
    # check for duplicates and their positions
    vals, cnt = np.unique(a, return_counts=True)
    dup = vals[cnt > 1]
    P("  duplicated values: %d distinct; e.g. %s" % (len(dup), dup[:10]))
    if len(dup):
        P("  first dup value %.9g at idx %s" % (dup[0], np.where(a == dup[0])[0][:10]))
    # endpoints at power-of-two / grid boundaries
    P("")
    P("-- values at candidate index boundaries --")
    for idx in (0, 1, 12, 24, 96, 384, 480, 768, 960, 1920, 2400, 3000, 4000,
                4800, 6000, 8000, 9600, 12000, 1536, 3072, 6144, 9984, 11520,
                n - 2, n - 1):
        if 0 <= idx < n:
            P("  a[%6d] = %.9g" % (idx, a[idx]))


def main():
    P("")
    P("#" * 100)
    P("# SECTION C - Cv_Table structural analysis (float32 hypothesis)")
    P("#" * 100)
    analyze("animal", 0x421F17DC, 0xBB80)
    analyze("vehicle", 0x421FD3B4, 0x1F400)
    with open(OUT, "a", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
