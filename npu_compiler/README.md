# NP2K / XM6NeuPro compiler + codec work

Deliverables for the Nikon Z8 C 3.11 NP2K (CEVA NeuPro-S) audit and the
`XM6NeuPro` (`qdata`) binary codec, now with **full-layer** weight mapping and
the proven C-tiled axis order.

| file | contents |
|---|---|
| `NP2K_SKELETON_BLUEPRINT.md` | **Primary deliverable.** Exact contract for Slot 0 (`0x20`) = People Skeleton and Slot 1 (`0x1F`) = Bird Skeleton keypoint-as-box, parallel with IPU 700/744. Combines Parts 1–3. |
| `NP2K_PROTOCOL.md` | Part A: ARM64 `0x1D`/`0x1F`/`0x20` dispatcher, builders, input descriptor, completion path, ELF3 DSP post-processor, model registry. Every claim tagged [A]/[B]. Note: the NP2K global base is `0xA03BD1DE8`/`0xA03BD4340` (see blueprint §3.1). |
| `QDATA_SCHEMA.md` | Part B: byte-level XM6NeuPro container / metadata / 3-section weights / full-layer geometry / axis-order proof, with [A]/[B]/[?] tags. |
| `qdata_codec.py` | `parse_qdata`, `serialize_qdata`, `summarize_qdata`, `build_custom_qdata`, `unpack_conv_weights`, `pack_conv_weights` (stdlib + numpy). |
| `test_qdata_roundtrip.py` | The five acceptance gates (32 checks); exits 0 iff all pass. |
| `SUMMARY_*.txt` | Older generated layer/tensor tables (kept for reference; the authoritative tables are in `QDATA_SCHEMA.md` §3.4). |
| `gate_run.log` | Last full gate run (**32/32 PASS, exit 0**). |
| `part1_scratch/` | Full-layer mapping, exhaustive axis-order proof, stencil matrix, schema table generator. |
| `part2_scratch/` | ELF3 post-processor table dissection (`FINDINGS.md`, `tables_dump.txt`, reproducible scripts). |
| `part3_scratch/` | ARM64 readback / pixel-format scans (partial; see blueprint §5 for the open box-struct question). |
| `partA_scratch/`, `dev_scratch/` | Earlier analysis scripts (not required at runtime). |

## Run

```powershell
python selftrain\np2k_compiler\test_qdata_roundtrip.py
```

Expected tail:

```
PASS  Gate 1 stock vehicle
PASS  Gate 2 stock animal
PASS  Gate 3 QDATA_VEH.BIN / QDATA_ANI.BIN
PASS  Gate 4 VEH/ANI tensor coverage + per-layer attribution + exact counts
PASS  Gate 4 veh-stock/veh-opt/ani-stock/ani-opt 4x4 stencil proof
PASS  Gate 4 veh/ani layout pack/unpack byte-exact (13/14 tensors each)
PASS  Gate 5 People 96x64 9ch / Bird 64x64 7ch / Deep 16-conv 3-section
=> 32/32 checks passed, 0 failed
```

## Quick facts

* Container: 64-byte header, `meta_size`/`weights_size` at file `0x40/0x44`,
  metadata then weights. `0x40 + meta + weights == file size` exactly.
* Metadata: packed LE `u32` + `u32 len` (incl. NUL) names, no alignment.
  Input W/H at the `data` descriptor `+0x4A/+0x4E` (384×256 stock).
* Weights: **three mini-containers** (main 8 records, cont1 4, cont2 3/4),
  each with magic `5AA5A55A`, 11-u32 records, a tile table and payload.
  Continuation-section offsets are section-relative.
* Every conv is mapped: vehicle 15, animal 16, with exact
  `(weight_off, bytes, C_out, C_out_pad, C_in, k_sem, k_store, qparam0/1,
  shift, bias, aux, aux2, block)`.
* Axis order: **C-tiled** `(O/8, I, KY, O%8, KX)`, not OIHW/OHWI/IHWO.
  The 4×4 phase layers use a 9-of-16 stencil
  `{0,1,2,3,4,6,8,9,12}` (7 structural zeros `{5,7,10,11,13,14,15}`).
  `unpack_conv_weights`→`pack_conv_weights` reproduces **all 13 VEH / 14 ANI
  3×3 & 4×4 tensors byte-for-byte** (32/32 gate).
* Stride: explicit at `body+0x4B/+0x4F`; layer1/2/4 = 2, plus maxpools 8/16
  → head grids **24×16** and **12×8**, matching `OutmapSet_Table`.
* `0x1F` = animal/bird slot (`qdata_animal`, 1,083,248 B, 10 classes,
  30 = 2×(5+10)); `0x20` = vehicle/people slot (`qdata_vehicle`, 1,042,864 B,
  8 classes, 26 = 2×(5+8)); `0x1D` = download/attach both.
* ELF3 runs a fixed YOLO-style box decoder + NMS on the two head grids;
  the stock commands do **not** return raw tensors. There is **no third
  network path** (`CMdcskNp` is only an alternative backend binding).
* 96×64 ROI is grid-native (96/4=24, 64/4=16; 96/8=12, 64/8=8) but the
  stock anchors are absolute 384×256 pixels and must be scaled ¼.
