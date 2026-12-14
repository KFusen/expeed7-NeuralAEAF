#!/usr/bin/env python3
"""Emit Markdown tables for QDATA_SCHEMA.md from the codec (no hand typing)."""
import sys
import numpy as np
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "selftrain" / "np2k_compiler"))
import qdata_codec as qc

E7 = ROOT/"repos/expeed7-models/e7_weights/neupro_s"
OPT = ROOT/"repos/expeed7-models/optimized_models/neupro_s"
FILES = {"VEH": E7/"qdata_vehicle.bin", "ANI": E7/"qdata_animal.bin"}
OPT_FILES = {"VEH": OPT/"QDATA_VEH.BIN", "ANI": OPT/"QDATA_ANI.BIN"}

out = []
def P(s=""):
    out.append(s)

for tag in ("VEH", "ANI"):
    raw = FILES[tag].read_bytes(); m = qc.parse_qdata(raw)
    P(f"\n### {tag} — mini-containers\n")
    P("| sec | base | records | record table | block table | payload start | end |")
    P("|---:|---:|---:|---|---|---:|---:|")
    for s in m.sections:
        n = len([r for r in s.records if r.weight_bytes > 0])
        P(f"| {s.index} | `0x{s.base:X}` | {n} | `0x{s.record_table_start:X}..0x{s.record_table_end:X}` | "
          f"`0x{s.block_table_start:X}..0x{s.block_table_end:X}` | `0x{s.payload_start:X}` | `0x{s.end:X}` |")
    P(f"\n### {tag} — every conv layer (exact offsets, weights-relative)\n")
    P("| conv | C_out | C_pad | C_in | k_sem | k_store | weight_off | bytes | qparam0 | qparam1 | shift | bias | aux | aux2 | block |")
    P("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for c in m.convs:
        r = m.weight_records[c.weight_index]
        P(f"| `{c.name}` | {r.c_out} | {r.c_out_pad} | {r.c_in} | {r.k_sem} | {r.k} | "
          f"`0x{r.weight_start:X}` | {r.weight_bytes:,} | `0x{r.qparam0_off:X}` | `0x{r.qparam1_off:X}` | "
          f"`0x{r.shift_off:X}` | `0x{r.bias_off:X}` | `0x{r.aux_off:X}` | `0x{r.aux2_off:X}` | `0x{r.block_off:X}` |")
    P(f"\n### {tag} — spatial contract (C,H,W)\n")
    P("| layer | kind | out shape | k/s/p |")
    P("|---|---|---|---|")
    for g in m.layers:
        if g.kind in ("input", "conv", "maxpool", "route"):
            osh = "x".join(str(v) for v in g.out_shape) if g.out_shape else "-"
            ksp = f"{g.k}/{g.s}/{g.p}" if g.k is not None else "-"
            P(f"| `{g.name}` | {g.kind} | {osh} | {ksp} |")
    # changed bytes per layer
    opt = OPT_FILES[tag].read_bytes()
    d = np.nonzero(np.frombuffer(raw, np.uint8) != np.frombuffer(opt, np.uint8))[0]
    wbase = 0x40 + m.header.meta_size
    rel = d - wbase
    starts = np.array([t.start for t in m.tensors]); ends = np.array([t.end for t in m.tensors])
    idx = np.searchsorted(starts, rel, side="right") - 1
    per = {}
    for t in m.tensors:
        per[t.layer] = 0
    for j in range(len(rel)):
        t = m.tensors[int(idx[j])]
        per[t.layer] = per.get(t.layer, 0) + 1
    P(f"\n### {tag} — changed bytes per named layer (stock vs optimized)\n")
    P("| layer | changed bytes |")
    P("|---|---:|")
    for c in m.convs:
        P(f"| `{c.name}` | {per.get(c.name,0):,} |")
    P(f"| **total** | **{len(d):,}** |")

P("\n### 4x4 storage stencil (proven)\n")
P("Flat index `i = kx + 4*ky` inside one `k_store=4` 16-cell slot:")
P("")
P("```")
P("ky=0:  #  #  #  #      indices 0 1 2 3     (all 4 semantic)")
P("ky=1:  #  .  #  .      indices 4 . 6 .     (5,7 pad)")
P("ky=2:  #  #  .  .      indices 8 9 . .     (10,11 pad)")
P("ky=3:  #  .  .  .      index  12 . . .     (13,14,15 pad)")
P("")
P(f"STENCIL_4x4 = {list(qc.STENCIL_4x4)}")
P(f"PAD_4x4     = {list(qc.PAD_4x4)}")
P("```")

P("\n### 4x4 stencil verification matrix\n")
P("| blob | 4x4 kernels | pad-position violations | real-weight zeros |")
P("|---|---:|---:|---:|")
for tag, path in list(FILES.items()) + list(OPT_FILES.items()):
    raw = path.read_bytes(); m = qc.parse_qdata(raw)
    tot = bad = rz = 0
    for c in m.convs:
        if c.k_store != 4: continue
        r = m.weight_records[c.weight_index]
        a = np.frombuffer(m.weights_raw, dtype="<i2", count=r.weight_bytes//2, offset=r.weight_start)
        for o in range(r.c_out):
            for i in range(r.c_in):
                tot += 1
                for k in qc.PAD_4x4:
                    if a[qc._tiled_index(o,i,k//4,k%4,r.c_in,4)] != 0: bad += 1
                for k in qc.STENCIL_4x4:
                    if a[qc._tiled_index(o,i,k//4,k%4,r.c_in,4)] == 0: rz += 1
    P(f"| `{tag}` | {tot} | {bad} | {rz} |")

Path(ROOT/"selftrain/np2k_compiler/part1_scratch/SCHEMA_TABLES.md").write_text("\n".join(out), encoding="utf-8")
print("\n".join(out)[:6000])
print("\n... written to part1_scratch/SCHEMA_TABLES.md")
