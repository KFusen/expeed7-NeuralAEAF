#!/usr/bin/env python3
"""
p23_axis_proof.py -- reproducible proof of the intra-tensor weight layout.

1. Enumerate every permutation of (O,I,KY,KX) and every split of O/I into
   tiles; a layout is accepted only if every (o,i) kernel has exactly 7 zeros
   with an identical 16-cell zero mask.
2. Show that the winning family is (O/8, I, KY, O%8, KX) and print the mask.
3. Verify the 9-of-16 stencil for 100% of kernels in all four blobs.
"""
import itertools
import sys

import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "selftrain" / "np2k_compiler"))
import qdata_codec as qc

FILES = {
    "VEH": ROOT/"repos/expeed7-models/e7_weights/neupro_s/qdata_vehicle.bin",
    "ANI": ROOT/"repos/expeed7-models/e7_weights/neupro_s/qdata_animal.bin",
    "QVEH": ROOT/"repos/expeed7-models/optimized_models/neupro_s/QDATA_VEH.BIN",
    "QANI": ROOT/"repos/expeed7-models/optimized_models/neupro_s/QDATA_ANI.BIN",
}
LAYERS = [("layer1-conv", 0x2C0, 16, 3, 4),
          ("layer2-conv", 0x990, 16, 16, 4),
          ("layer4-conv", 0x3D30, 32, 16, 4)]


def linmap(co, ci, order, sizes):
    grids = np.indices(sizes, sparse=True)
    coord = {lab: g for lab, g in zip(order, grids)}

    def dim(prefix):
        if prefix + '1' in coord and prefix + '2' in coord:
            s2 = sizes[order.index(prefix + '2')]
            return coord[prefix + '1'] * s2 + coord[prefix + '2']
        for q in (prefix + '1', prefix + '2'):
            if q in coord:
                return coord[q]
        return np.zeros(sizes, dtype=int)

    O, I = dim('O'), dim('I')
    lin = np.zeros((co, ci, 4, 4), dtype=np.int64)
    lin[np.broadcast_to(O, sizes).ravel(), np.broadcast_to(I, sizes).ravel(),
        np.broadcast_to(coord['K'], sizes).ravel(),
        np.broadcast_to(coord['J'], sizes).ravel()] = np.arange(int(np.prod(sizes)))
    return lin


def enum_layouts(a, co, ci):
    """Yield (effective_order, mask) for layouts with exactly 7 zeros/kernel
    and an identical mask for every kernel."""
    hits = []
    for o1 in (1, 2, 4, 8, 16):
        o2 = co // o1
        if o1 * o2 != co:
            continue
        for i1 in (1, 2, 4, 8, 16):
            i2 = ci // i1
            if i1 * i2 != ci:
                continue
            bs = {'O1': o1, 'O2': o2, 'I1': i1, 'I2': i2, 'K': 4, 'J': 4}
            for perm in itertools.permutations(bs):
                sizes = [bs[x] for x in perm]
                lin = linmap(co, ci, list(perm), sizes)
                z = (a == 0)
                first = None
                ok = True
                for o in range(co):
                    for i in range(ci):
                        mk = z[lin[o, i]]
                        if mk.sum() != 7:
                            ok = False
                            break
                        if first is None:
                            first = mk.copy()
                        elif not np.array_equal(first, mk):
                            ok = False
                            break
                    if not ok:
                        break
                if ok:
                    eff = tuple((ax, sz) for ax, sz in zip(perm, sizes) if sz != 1)
                    hits.append((eff, first))
    # de-duplicate by mask + effective order
    seen = set()
    out = []
    for eff, mk in hits:
        key = (eff, mk.tobytes())
        if key in seen:
            continue
        seen.add(key)
        out.append((eff, mk))
    return out


def main() -> int:
    raw = FILES["VEH"].read_bytes()
    m = qc.parse_qdata(raw)
    for name, off, co, ci, K in LAYERS:
        a = np.frombuffer(m.weights_raw, dtype="<i2", count=co*ci*K*K, offset=off)
        # (a) plain contiguous layouts: no 16-window has exactly 9 nonzeros
        plain = []
        for perm in itertools.permutations("OIKJ"):
            shape = tuple({"O": co, "I": ci, "K": 4, "J": 4}[x] for x in perm)
            z = (a == 0).reshape(shape)
            src = [perm.index(x) for x in "OIKJ"]
            zz = np.transpose(z, src).reshape(co, ci, 16)
            if (zz.sum(axis=2) == 7).all():
                plain.append("".join(perm))
        print(f"{name}: plain axis orders with 7 zeros/kernel = {plain or 'NONE'}")

    print("\nAccepted C-tiled layouts (identical mask, 7 zeros/kernel):")
    a = np.frombuffer(m.weights_raw, dtype="<i2", count=16*3*16, offset=0x2C0)
    for eff, mk in enum_layouts(a, 16, 3)[:6]:
        grid = mk.reshape(4, 4)
        print("  ", eff)
        for row in grid:
            print("     " + "".join('.' if v else '#' for v in row))
        print("     pad flat indices:", tuple(int(x) for x in np.nonzero(mk.ravel())[0]))

    print("\nStencil verification (all four blobs, all 4x4 kernels):")
    for tag, path in FILES.items():
        mm = qc.parse_qdata(path.read_bytes())
        tot = bad = 0
        for c in mm.convs:
            if c.k_store != 4:
                continue
            r = mm.weight_records[c.weight_index]
            arr = np.frombuffer(mm.weights_raw, dtype="<i2",
                                count=r.weight_bytes//2, offset=r.weight_start)
            for o in range(r.c_out):
                for i in range(r.c_in):
                    tot += 1
                    for k in qc.PAD_4x4:
                        idx = qc._tiled_index(o, i, k//4, k % 4, r.c_in, 4)
                        if arr[idx] != 0:
                            bad += 1
        print(f"  {tag}: kernels={tot} pad_violations={bad}")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
