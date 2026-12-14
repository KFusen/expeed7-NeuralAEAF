# Part 2 — ELF3 post-processor dissection for keypoint-as-box (animal 0x1F / vehicle 0x20)

Input (read-only): `selftrain/z8_probe/.re_cache/main-stock.bin`
81,807,709 B, SHA-256 `2b43a31c9de838f84b12416de4348a7004e65be07f853ec56ec2b10f3a8e3853`.
Embedded CEVA ELF3: `ELF_BASE = 0x1635120`, `ELF_END = 0x1BB0E28`,
ELF32 `e_machine = 0xF5`, `e_shoff = 0x57B9E8`, `e_shnum = 20`, `e_shstrndx = 19`,
34,678 symbols.

**VA → file offset** (used for every byte cited below):

```
file = 0x1635120 + sh_offset + (VA - sh_addr)
.data.external:  sh_addr = 0x421F0000, sh_offset = 0x43C620
              => file = 0x1A71740 + (VA - 0x421F0000)
.text:           sh_addr = 0x41D13660, sh_offset = 0x2B800   (size 0x410E20)
```

Legend: **[A]** = proven by bytes / symbol table / instruction constants below.
**[B]** = inferred (evidence stated). **UNKNOWN** = not provable from ELF3 data alone,
with the evidence that would settle it.

Reproduce with `p2_elf.py` (mapper), `p2_sym.py` (§1), `p2_tables.py` (§2),
`p2_cv_analyze.py` + `p2_cv_blocks.py` (§3), `p2_nms.py` (§6), `p2_fwtable.py` (§7),
`p2_registry.py` (§7). All raw output is in `tables_dump.txt` (sections A–J).

---

## 1. Complete symbol census (.symtab, shndx 9 = `.text`, shndx 11 = `.data.external`)

### 1.1 Animal family — 9 data + 6 code symbols, no others [A]

| ELF3 VA | size | shndx / section | file off | symbol |
|---|---:|---|---:|---|
| `0x421F1788` | 12 | 11 `.data.external` | `0x1A72EC8` | `_ZZL47CAnimalDetectionPostProcess_DetectBoundingBoxesP36tagAnimalDetectionPostprocess_BufferE43cAnimalDetectionPostprocess_OutmapSet_Table` (function-local static of `CAnimalDetectionPostProcess_DetectBoundingBoxes`) |
| `0x421F1794` | 16 | 11 | `0x1A72ED4` | `cAnimalDetectionPostprocess_AnchorBox_Table` |
| `0x421F17A4` | 4 | 11 | `0x1A72EE4` | `cAnimalDetectionPostprocess_AnchorNo_Table` |
| `0x421F17A8` | 20 | 11 | `0x1A72EE8` | `cAnimalDetectionPostprocess_ClassEffectiveTh_Table` |
| `0x421F17BC` | 20 | 11 | `0x1A72EFC` | `cAnimalDetectionPostprocess_ClassReferenceTh_Table` ← (the brief's "ClassRef_Table") |
| `0x421F17D0` | 12 | 11 | `0x1A72F10` | `cAnimalDetectionPostprocess_Threshold_Table` |
| `0x421F17DC` | **48,000** | 11 | `0x1A72F1C` | `cAnimalDetectionPostprocess_Cv_Table` |
| `0x421FD35C` | 24 | 11 | `0x1A7EA9C` | `cAnimalDetectionPostprocess_CvIndex_Table` |
| `0x41D147A0` | `0x11DA` | 9 `.text` | `0x1661A60` | `CAnimalDetectionPostprocess_Main` |
| `0x41D15980` | `0x1A` | 9 | `0x1662C40` | `_ZL50CAnimalDetectionPostProcess_CompareTmpBoxProbScorePKvS0_` |
| `0x41D13660` | `0x1BC` | 9 | `0x1660920` | `CAnimalDetection_Initialize(tagCdnnNetwork_Private*, tagCdnnNetwork_CdnnQdata const&)` |
| `0x41D13820` | `0x1A2` | 9 | — | `CAnimalDetection_Release(...)` |
| `0x41D139E0` | `0x4AA` | 9 | — | `CAnimalDetection_SetOutputDataBuffer(...)` |
| `0x41D13EA0` | `0x8FC` | 9 | — | `CAnimalDetectionApi` |
| `0x421F0000` | 4 | 11 | `0x1A71740` | `gAnimalDetectionPostprocess_ForceStopFlg` (u32, value 0) |

### 1.2 Vehicle family — 9 data + 6 code symbols, no others [A]

| ELF3 VA | size | section | file off | symbol |
|---|---:|---|---:|---|
| `0x421FD374` | 16 | 11 | `0x1A7EAB4` | `cVehicleDetectionPostprocess_AnchorBox_Table` |
| `0x421FD384` | 4 | 11 | `0x1A7EAC4` | `cVehicleDetectionPostprocess_AnchorNo_Table` |
| `0x421FD388` | 16 | 11 | `0x1A7EAC8` | `cVehicleDetectionPostprocess_ClassEffectiveTh_Table` |
| `0x421FD398` | 16 | 11 | `0x1A7EAD8` | `cVehicleDetectionPostprocess_ClassReferenceTh_Table` |
| `0x421FD3A8` | 12 | 11 | `0x1A7EAE8` | `cVehicleDetectionPostprocess_Threshold_Table` |
| `0x421FD3B4` | **128,000** | 11 | `0x1A7EAF4` | `cVehicleDetectionPostprocess_Cv_Table` |
| `0x4221C7B4` | 64 | 11 | `0x1A9DEF4` | `cVehicleDetectionPostprocess_CvIndex_Table` |
| `0x4221C7FC` | 12 | 11 | `0x1A9DF3C` | `_ZZL48CVehicleDetectionPostProcess_DetectBoundingBoxesP37tagVehicleDetectionPostprocess_BufferE44cVehicleDetectionPostprocess_OutmapSet_Table` |
| `0x41D17B40` | `0x14DE` | 9 | — | `CVehicleDetectionPostprocess_Main` |
| `0x41D19020` | `0x1A` | 9 | — | `_ZL51CVehicleDetectionPostProcess_CompareTmpBoxProbScorePKvS0_` |
| `0x41D16AA0` / `0x41D16C60` / `0x41D16DE0` / `0x41D17280` | `0x1B8`/`0x180`/`0x484`/`0x8B8` | 9 | — | `CVehicleDetection_{Initialize,Release,SetOutputDataBuffer}`, `CVehicleDetectionApi` |
| `0x421F002C` | 4 | 11 | `0x1A7176C` | `gVehicleDetectionPostprocess_ForceStopFlg` |

### 1.3 What does **not** exist [A]

A case-insensitive substring scan of all 34,678 symbols for
`Grid`, `Scale`, `ClassNum`, `Outmap` (outside the two `OutmapSet_Table` statics),
`AnchorNo` (beyond the two 4-byte tables) finds **no** `…_Grid_Table`,
`…_Scale_Table`, `…_ClassNum_Table`, `…_Outmap_Table`, `…_AnchorNo_Table` variants.
There is also **no** `CAnimalDetectionPostProcess_DetectBoundingBoxes` /
`CVehicleDetectionPostProcess_DetectBoundingBoxes` function symbol — the function was
inlined or is static without a symbol; only its function-local `OutmapSet_Table`
static survived (`_ZZ…` mangling proves the containing function's name/signature).

The full keyword census (311 hits, with the false positives such as
`__class_type_info`, `classic_table`, `setScaleFactor` kept for auditability) is
`tables_dump.txt` section A; the clean per-family lists are
`tables_dump.txt` "prefix cAnimalDetectionPostprocess / cVehicleDetectionPostprocess".

---

## 2. Exact raw bytes of every table

All from `.data.external`; every row is `VA  file_off  hex`.

### 2.1 `OutmapSet_Table` — identical bytes in both networks [A]

```
animal  0x421F1788  f=0x1A72EC8  18 00 10 00 02 00 0C 00 08 00 02 00
vehicle 0x4221C7FC  f=0x1A9DF3C  18 00 10 00 02 00 0C 00 08 00 02 00
```

Decoded `uint16[6]` = `[24, 16, 2, 12, 8, 2]` → two records `{W=24, H=16, N=2}` and
`{W=12, H=8, N=2}`. Both grids are 3:2, matching a 384×256 frame. `N = 2` is the
number of anchors **per cell** in that grid.

### 2.2 `AnchorBox_Table` — `int16` (w,h) pairs, 4 anchors [A]

```
animal  0x421F1794  f=0x1A72ED4  07 00 07 00 3C 00 3C 00 A0 00 8C 00 C8 00 C8 00
vehicle 0x421FD374  f=0x1A7EAB4  0B 00 0B 00 23 00 23 00 5A 00 5A 00 AF 00 AF 00
```

| # | animal (w,h) | vehicle (w,h) |
|---:|---|---|
| 0 | (7, 7) | (11, 11) |
| 1 | (60, 60) | (35, 35) |
| 2 | (160, 140) | (90, 90) |
| 3 | (200, 200) | (175, 175) |

`int16` is the only decoding that yields sane values (as `float32` these words are
6e-40…1.8e-38 denormals; as `int32` they are 458,759…13,107,400). The 3rd animal pair
is deliberately non-square (160×140), so these are **(w,h)**, not (x,y) offsets, and
they are in **pixels of the network input frame** (no divisor is stored anywhere).
Anchor ordering is small→large, and pairing {0,1} with the 24×16 grid and {2,3} with
the 12×8 grid puts the large anchors on the coarse grid — the standard assignment
[B, corroborated below].

### 2.3 `AnchorNo_Table` — 4 × `uint8` [A]

```
animal  0x421F17A4  f=0x1A72EE4  00 01 02 03
vehicle 0x421FD384  f=0x1A7EAC4  00 01 02 03
```

Four anchor ids = 2 per grid × 2 grids.

### 2.4 `ClassEffectiveTh_Table` — `int16[N_classes]`, units 1/1000 [A]

```
animal  0x421F17A8  f=0x1A72EE8  20 B
  AD 03 AD 03 21 03 21 03 21 03 21 03 AD 03 AD 03 21 03 21 03
  = [941, 941, 801, 801, 801, 801, 941, 941, 801, 801]

vehicle 0x421FD388  f=0x1A7EAC8  16 B
  D5 03 D5 03 D5 03 D5 03 D5 03 D5 03 D5 03 D5 03
  = [981, 981, 981, 981, 981, 981, 981, 981]
```

### 2.5 `ClassReferenceTh_Table` — `int16[N_classes]` [A]

```
animal  0x421F17BC  f=0x1A72EFC  2C 01 ×10  = [300]*10
vehicle 0x421FD398  f=0x1A7EAD8  2C 01 ×8   = [300]*8
```

`300` is exactly `0.3 × 1000`, and `0.3` is byte-identically `Threshold_Table[0]`
below. **This fixes the fixed-point scale of the int16 thresholds at 1/1000**, so
animal per-class effective thresholds are 0.941 / 0.801 and vehicle's are 0.981.

### 2.6 `Threshold_Table` — 3 × `float32`, identical in both networks [A]

```
animal  0x421F17D0  f=0x1A72F10  9A 99 99 3E  00 00 00 3F  CD CC 4C 3F
vehicle 0x421FD3A8  f=0x1A7EAE8  9A 99 99 3E  00 00 00 3F  CD CC 4C 3F
  = [0.30000001192092896, 0.5, 0.800000011920929]   (0x3E99999A, 0x3F000000, 0x3F4CCCCD)
```

A scan of **all** `float32` values in `.data.external` equal to 0.3/0.35/0.4/0.45/0.5/
0.6/0.7/0.8 returns **only** these six words (two copies of this table). There is no
other NMS/threshold tuning constant anywhere in ELF3 data.

### 2.7 `CvIndex_Table` [A bytes / B semantics]

```
animal  0x421FD35C  f=0x1A7EA9C  24 B / 12 × uint16
  12 00 12 06 01 01 13 01 01 07 13 07 00 02 00 03 00 04 00 05 00 08 00 09
  u16 LE = [0x0012, 0x0612, 0x0101, 0x0113, 0x0701, 0x0713, 0x0200, 0x0300, 0x0400,
            0x0500, 0x0800, 0x0900]
  (hi,lo) = (0,18) (6,18) (1,1) (1,19) (7,1) (7,19) (2,0) (3,0) (4,0) (5,0) (8,0) (9,0)

vehicle 0x4221C7B4  f=0x1A9DEF4  64 B / 32 × uint16
  00 00 01 00 12 00 13 00 | 00 01 01 01 12 01 13 01 | 00 02 … | … 00 07 01 07 12 07 13 07
  (hi,lo) = (c,0) (c,1) (c,18) (c,19)  for c = 0..7
```

Key structural facts: every entry is `(hi<<8) | lo` with `lo ∈ {0,1,18,19}`, and
`max(hi)` is **9 for animal and 7 for vehicle** — exactly `N_classes − 1` as
independently established from `ClassEffectiveTh_Table` (§6). Animal lists
`(1,1),(1,19),(7,1),(7,19)` (two classes get two slots) and `(0,18),(6,18)`;
vehicle is a complete `8 × 4` grid.

Counts also match the `Cv_Table` block counts exactly (12 ↔ 12, 32 ↔ 32), so
[B] `CvIndex` is the per-outmap selector into `Cv_Table` (which LUT block applies to
which output), i.e. an index/offset table, not geometry. UNKNOWN: whether the value is
a float-element index (`Cv[u16]`, all values < 12000 / < 32000 fit) or a
`(class, slot)` pair. Settling evidence: the `Cv`/`CvIndex` load in
`CAnimalDetectionPostProcess_DetectBoundingBoxes` (needs a CEVA-XM6 decoder).

---

## 3. `Cv_Table` — **not** per-cell anchor data; it is a block LUT of `float32` [A]

### 3.1 Decoding hypotheses

| hypothesis | animal (48,000 B) | vehicle (128,000 B) | verdict |
|---|---|---|---|
| `int16` | 24,000 vals, min −32,762, max 32,766, 9,505 distinct, no period | 64,000 vals, min −32,763, max 32,767 | implausible (looks like float bit patterns) |
| `uint16` | 0…65,532 | 0…65,535 | implausible |
| `int32` | 12,000 vals, 953,267,991…1,065,353,216 (0x38D1B717…0x3F800000) | 32,000 vals, same window | **these are float32 bit patterns** |
| `float32` | 12,000 vals, **0.0001 … 1.0**, mean 0.2037 | 32,000 vals, **0.01 … 1.0**, mean 0.1171 | **[A] the intended type** |

The `int32` min/max are exactly the `float32` encodings of 1e-4 and 1.0
(`0x38D1B717`, `0x3F800000`), and the "int16" view is just the interleaved
low/high halves of monotonically increasing floats — that is why the `int16` hi-word
drifts 14,973 → 16,252 across the table.

### 3.2 Repeating structure: **1000-value blocks** [A]

`np.diff` of the `float32` view has negative steps at **exactly** every multiple of
1000 and nowhere else:

```
animal : i = 1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000, 9000, 10000, 11000
         -> 12 blocks × 1000 float32 = 12,000 × 4 B = 48,000 B  (EXACT)
vehicle: i = 1000, 2000, … , 31000
         -> 32 blocks × 1000 float32 = 32,000 × 4 B = 128,000 B (EXACT)
```

Every block is monotonically increasing (0 negative steps inside any block), saturates
at or near `1.0`, and starts at a different floor — i.e. 12 (animal) / 32 (vehicle)
**independent saturating score→float LUTs**.

| animal blk | y[0] | y[999] | veh blk | y[0] | y[999] |
|---:|---:|---:|---:|---:|---:|
| 0 | 0.00096799998 | 0.99705303 | 0 | 0.010001 | 1.0 |
| 1 | 0.001301 | 0.99759299 | 1 | 0.010001 | 0.998137 |
| 2 | 0.0058519999 | 0.98890001 | 2 | 0.02228754 | 0.919649 |
| 3 | 9.9999997e-05 | 0.99925297 | 3 | 0.035519034 | 0.78420299 |
| 4 | 0.0058869999 | 1.0 | 4 | 0.010072 | 1.0 |
| 5 | 0.85692602 | 1.0 | 5 | 0.0099999998 | 0.979783 |
| 6 | 0.007956 | 0.99996299 | 6 | 0.033992492 | 0.828242 |
| 7 | 0.0077760001 | 0.99998099 | 7 | 0.060692683 | 0.60122001 |
| 8 | 0.0043950002 | 0.98144901 | 8…31 | 0.010001…0.1506 | 0.60…1.0 |
| 9 | 0.0041970001 | 0.95771402 | | | |
| 10 | 0.001286 | 0.99864298 | | | |
| 11 | 0.0014449999 | 0.98592198 | | | |

First/last 64 values of each table are in `tables_dump.txt` §B; the per-block table is
§G. Block 3 of the animal table starts at the 1e-4 clamp and repeats it for its first
few entries — the LUT floor.

**Why 1000?** `ClassReferenceTh = 300` ↔ `0.3` and `Threshold[0] = 0.3` fix the score
fixed-point at 1/1000. A 1000-entry block is therefore exactly one entry per possible
score code 0…999. [B, high confidence] `Cv_Table[outmap][code]` = per-channel
code→probability conversion, i.e. "Cv = conversion values"; the per-block floor/offset
is the per-channel dequantisation. It is **not** per-cell geometry: a per-cell table
over 24×16 + 12×8 cells × 2 anchors = 960 slots would not split into exact 1000-float
monotone ramps.

---

## 4. Head / channel / grid arithmetic

### 4.1 Class count is fixed by the tables, independent of any geometry assumption [A]

* `ClassEffectiveTh_Table`: **10** int16 entries (animal), **8** (vehicle).
* `ClassReferenceTh_Table`: **10** / **8**.
* `CvIndex_Table` high byte: max **9** / **7** → 10 / 8 classes.

### 4.2 Channel decomposition — only one layout fits both networks [A]

```
animal : 30 ch = 2 anchors × (5 + 10 classes) = 2 × 15 = 30   ✓
vehicle: 26 ch = 2 anchors × (5 +  8 classes) = 2 × 13 = 26   ✓
```

Competing decompositions, tested against the *measured* class counts:

| layout | animal (nc=10) | vehicle (nc=8) | verdict |
|---|---|---|---|
| `N_anchors × (5 + nc)` | `2×15 = 30` ✓ | `2×13 = 26` ✓ | **only consistent one** |
| `4 anchors × 5 + nc` | `20+10 = 30` ✓ | `20+8 = 28` ✗ | refuted by vehicle |
| `3 anchors × (5 + nc)` | `3×15 = 45` ✗ | `3×13 = 39` ✗ | refuted |
| `1 anchor × (5 + nc)` | 15 ✗ | 13 ✗ | refuted |

`N_anchors = 2` is independently stated by `OutmapSet_Table` (`N=2` per grid), and the
4-row `AnchorBox_Table` / `AnchorNo_Table` are the union of 2 anchors over 2 grids
(2 + 2 = 4). The task's hypothesis **“animal 30 ch = N_anchors·(5+N_classes), N_anchors=2
→ N_classes=10; vehicle 26 → 2·(5+8), N_classes=8” is CONFIRMED** by bytes.

### 4.3 Grids — **24×16 and 12×8**, proven twice; the brief's 48×32/24×16 is refuted

`OutmapSet_Table` (the post-processor's own declaration) [A]:

```
{ W=24, H=16, anchors=2 }   and   { W=12, H=8, anchors=2 }
cells = 24·16 + 12·8 = 384 + 96 = 480 ;  anchor slots = 480 × 2 = 960
```

Independent confirmation from the **qdata conv descriptors** [A]. `body+0x4B` and
`body+0x4F` are a `(stride_h, stride_w)` u32 pair: they are `2,2` for exactly
`layer1-conv`, `layer2-conv`, `layer4-conv` and `1,1` for every other non-head conv
(raw bytes and the full walk are in `tables_dump.txt` §K, script `p2_qdata_stride.py`):

```
384×256
  layer1-conv  4×4 s2  -> 192×128
  layer2-conv  4×4 s2  ->  96×64
  layer3-conv  3×3 s1  ->  96×64
  layer4-conv  4×4 s2  ->  48×32
  layer5/6/7   3×3 s1  ->  48×32
  layer8-maxpool   s2  ->  24×16
  layer9…12        s1  ->  24×16
  layer13-conv 1×1 s1  ->  24×16   <-- HEAD 1        == OutmapSet record 1
  layer15-route, layer16-maxpool s2 -> 12×8
  layer17/18/19    s1  ->  12×8
  layer20-conv 1×1 s1  ->  12×8    <-- HEAD 2        == OutmapSet record 2
```

(The 4×4 kernels are not a guess: `layer1` weight span 1,536 B = 16·3·4·4·2 B and
`layer4` 16,384 B = 32·16·4·4·2 B, so k=4 for exactly the three stride-2 layers; this
also shows `body+0x41/+0x42` is *not* the kernel size, as `QDATA_SCHEMA.md` §2.5
assumed, and `SUMMARY_ANIMAL.txt`'s `3/1/1` column is a default.)

So the total downsampling is **/16 for head 1 and /32 for head 2**, not /8 and /16.
The brief's premise ("layer13 head runs at stride 8 -> 48×32; layer19/20 head at
stride 16 -> 24×16") double-counts the stem: it reaches 48×32 only after `layer4`
(k=4, stride 2 ×3), and one more `layer8-maxpool` lands on 24×16 before `layer13`.
Both heads keep the 2:1 relation `grid2 = grid1/2`.

This is self-consistent in a way that only one hypothesis survives: the two tables
agree. `OutmapSet_Table` demands exactly 4 halvings before head 1 and 5 before head 2;
the descriptor gives exactly 3 stride-2 convs + `layer8-maxpool` before `layer13`, and
`layer16-maxpool` before `layer20`. If `body+0x4B` were *not* stride, head 1 would be
96×64 (only 2 halvings) and nothing in the post-processor would match. [A]

Explicit arithmetic for the proposed grids, using the exact table sizes:

| hypothesis | animal 48,000 B | vehicle 128,000 B |
|---|---|---|
| `48·32·k` | 1536k → k = **31.25** ✗ | — |
| `24·16·k` | 384k → k = **125** B/cell = 31.25 floats ✗ | 333.3 ✗ |
| `(48·32 + 24·16)·k` | 1920k → k = **25** B/slot = 6.25 floats ✗ | **66.67** ✗ |
| `(24·16 + 12·8)·k` | 480k → k = **100** B/cell = 25 floats ✗ | **266.67** ✗ |
| `2 anchors · 480 cells · k` | 960k → k = **12.5** floats ✗ | **33.33** ✗ |
| **`N · 1000 · 4 B` (measured)** | 12 × 4000 = **48,000** ✓ | 32 × 4000 = **128,000** ✓ |

So the two table sizes do **not** encode per-cell geometry under either grid
hypothesis — and the vehicle table refutes every per-cell formula that fits the animal
one. The only exact, shared structure is *N × 1000 float32 blocks* (§3.2). This is the
decisive argument that `Cv_Table` is a score LUT, not anchor/box data.

Anchor-to-grid assignment that follows (large anchors on the coarse grid) [B, now
consistent with the proven strides]:

```
24×16 (stride 16, fine)  : animal (7,7)   (60,60)     vehicle (11,11)  (35,35)
12×8  (stride 32, coarse): animal (160,140)(200,200)  vehicle (90,90)  (175,175)
```

### 4.4 Channel packing order — [B], constrained but not proven

Within each anchor's 15 (animal) / 13 (vehicle) values, the order is
`[tx, ty, tw, th, obj, cls0 … clsN-1]`:

* `5 + nc` decomposition is forced [A] (§4.2), so the box block is 5 values and the
  class block is `nc`.
* The two blobs carry the network name `"Darkent2Caffe"` (blob+0x54, [A]) and the
  graph is Darknet-lineage (`layer15-route`, `-maxpool`, `-bn`, `-scale`, `-act`), and
  Darknet's region/yolo layer emits `x, y, w, h, conf, cls…` per anchor. [B]
* `MathXM6DecodeBoundingBoxes<true>` / `<false>` (0x41FB3320 / 0x41FB3840) are the
  templated decode kernels (the bool is almost certainly the sigmoid/`scale_x_y`
  switch) [B].

Not provable from data alone: whether the anchor loop is outer (anchor-major, 15
contiguous per anchor — implied by `CvIndex` being per-outmap) or interleaved
(channel-minor). Evidence that would settle it: decode the index arithmetic in
`decodeBoundingBox` (0x41E6E7E0, `short*,short*,unsigned short*,short,uchar,uchar,uchar,bool`).

---

## 5. Thresholds (final decode)

| item | animal | vehicle |
|---|---|---|
| per-class effective threshold (int16, ÷1000) | `[0.941, 0.941, 0.801, 0.801, 0.801, 0.801, 0.941, 0.941, 0.801, 0.801]` (10) | `[0.981] × 8` |
| per-class reference threshold (int16, ÷1000) | `[0.300] × 10` | `[0.300] × 8` |
| `Threshold_Table` (float32) | `[0.3, 0.5, 0.8]` | `[0.3, 0.5, 0.8]` |
| anchors (px, (w,h)) | `(7,7) (60,60) (160,140) (200,200)` | `(11,11) (35,35) (90,90) (175,175)` |

`ClassReferenceTh = 300 = 0.3×1000` ties the int16 tables to `Threshold_Table[0] = 0.3`
exactly [A]. `0.5` is the only plausible NMS-IoU value in the image [B]; `0.8` is
UNKNOWN (no other constant in `.data.external` matches any obvious role).

---

## 6. NMS semantics

What the bytes give [A]:

* Two **byte-identical** 26-byte comparators, one per network, for `qsort`-style
  sorting of candidates by score:
  `0x41D15980` and `0x41D19020`, both
  `60 00 63 80 04 00 00 F8 41 00 63 80 04 00 00 F8 00 00 00 00 00 00 04 00 62 80`
  (`int(const void*, const void*)`, name `CompareTmpBoxProbScore`).
* Two NMS kernels, near-clones of the same algorithm for two targets:

| VA | size | symbol |
|---|---:|---|
| `0x41FB3FE0` | `0x9E8` | `MathXM6DetectionOutputNmsVec(short*, short const*, short const*, short const*, void*, _nmsParams*)` |
| `0x41FB49E0` | `0x95E` | `nmsVecC(short const*, short const*, short const*, short*, short*, _nmsProposalsParams*)` |
| `0x41EA09E0` | `0x3A2` | `nmsIs<short>(int, short*, short const*, short const*, short const*, short*, _nmsProposalsParams*)` |
| `0x41E70380` | `0x2DE` | `nmsIs<short>(int, short*, short const*, short const*, short const*, _nmsParams*)` |
| `0x41EA0DA0` / `0x41EA0FA0` | `0x1FA` / `8` | `nmsReorder`, `PCNmsReorder` |

  The two "Vec" kernels are the same source routine compiled/scheduled for two
  targets: 192/2398 byte positions identical (8.0 %), 22/599 u32 words identical
  (3.7 %), first difference at byte `+0x04` (`0x05` in `nmsVecC` vs `0x64` in the XM6
  form), then `+0x1A`, `+0x20..0x22`, `+0x3A..0x42`, … — constant/parameter differences
  plus different VLIW scheduling, not a different algorithm.

* [B, high confidence] **suppression is class-aware, not global.** The kernels take a
  *third* `short const*` array (class ids) in addition to boxes and scores, plus a
  `_nmsParams*`; a class-agnostic NMS needs only (boxes, scores). Per-class candidate
  sets are also implied by the per-class thresholds of §5 (10 / 8 independent values)
  and by `ClassEffectiveTh` being indexed per class.

* UNKNOWN: whether the IoU test is applied strictly within a class or across all
  classes (class-aware NMS implementations differ). No call site can be isolated:
  `CAnimalDetectionPostprocess_Main` (0x41D147A0) and `CVehicleDetectionPostprocess_Main`
  (0x41D17B40) contain **no** 32-bit literal and **no** 16-bit half of `nmsVecC`
  (0x41FB49E0) or `MathXM6DetectionOutputNmsVec` (0x41FB3FE0); the only occurrence of
  each of these two kernel VAs in the whole image is its own `.symtab` entry
  (`p2_xref.py` scan: `count == 1`, offset inside `.symtab`).
  Settling evidence: a CEVA-XM6 instruction decoder for the two `_Main` bodies, or the
  field offsets of `_nmsParams` (which would show a `num_classes` / `class_offset`).

Same caveat for *all* the tables: the only references to any of the 16 table VAs
anywhere in ELF3 are their `.symtab` entries. There is **no** u32 pointer, no 16-bit
immediate and no literal-pool word for them in `.text`, `.data.internal` or
`.data.external` (scans: `p2_xref.py`, `p2_ptrscan.py`, `p2_funcimm.py`; the 494 hits
for `0x1788` are coincidental VLIW opcode words inside conv kernels, verified by
mapping every hit to its owning function). So the tables are addressed either through
a base register set by the loader/relocation outside ELF3, or through the
`tagAnimalDetectionPostprocess_Buffer` struct. [A] they are data-only in the image as
shipped.

---

## 7. `CMdcskNp` and the third-path question

* `CMdcskNp` exists only as 4 symbols [A]: `MdcskNp.cpp` (file), and
  `CMdcskNp_Initialize` (`0x41D15F20`, `0x2A8`),
  `CMdcskNp_Release` (`0x41D161E0`, `0x1C2`),
  `CMdcskNp_SetOutputDataBuffer` (`0x41D163C0`, `0x2FA`).
  All three take `tagCdnnNetwork_Private*` — the **same** interface as
  `CAnimalDetection_*` / `CVehicleDetection_*`. There is **no** `CMdcskNp_*Api`,
  no `CMdcskNp_Main`, no inference entry point, and no `MdcskNp` model blob or table.
  [B] It is an alternative backend binding (same vtable shape) for a different
  accelerator generation, not a third network path in this firmware.

* `g_NikonDspFrameworkFunctionTable` (`0x4221C808`, `0x100` B = 64 u32) is the DSP
  dispatch table [A]. 60 of 64 slots are `_ZL11nopFunctionPvS_` (0x41D19080); the only
  live slots are:

```
[0x74] 0x4221C87C -> 0x41D159A0  CCdnnNetwork_Initialize
[0x78] 0x4221C880 -> 0x41D15CC0  CCdnnNetwork_Release
[0x7C] 0x4221C884 -> 0x41D13EA0  CAnimalDetectionApi
[0x80] 0x4221C888 -> 0x41D17280  CVehicleDetectionApi
```

  → exactly **two** inference entry points exist in ELF3. [A]

* NP2K command side (from `NP2K_PROTOCOL.md` §7.1, re-verified against the same
  image): `0x1F` → 1,083,248-byte `qdata_animal`; `0x20` → 1,042,864-byte
  `qdata_vehicle`; `0x17` → **length 0** (disabled). No third blob. [A]

* Model registry (ARM side, `VA 0xA02813330` = file `0x4B1E330`, 9 × 20 B records +
  guard, `tables_dump.txt` §J) [A]:

| # | model_id | mode | +0x08 | registry index | +0x10 |
|---:|---:|---:|---:|---:|---:|
| 0 | 700 | 0 | 3 | 0 | 0 |
| 1 | 710 | 0 | 3 | 1 | 0 |
| 2 | 720 | 0 | 3 | 2 | 0 |
| 3 | **740** animal | 0 | 3 | **3** | 0 |
| 4 | **750** vehicle | 0 | 3 | **4** | 0 |
| 5 | 760 | 0 | 3 | 5 | 0 |
| 6 | **744** bird | 0 | 3 | **6** | 0 |
| 7 | **754** airplane | 0 | 3 | **7** | 0 |
| 8 | **770** global | 0 | 3 | **8** | 0 |
| 9–11 | 910 (guard) | 0/1/2 | 0 | 2560 (`0x00000A00`) | 0 |

  The model ID selects a *blob*, not a post-processor: **the post-processor is chosen
  by the NP2K command** (0x1F → animal post-processor with 10 classes/2 anchors,
  0x20 → vehicle with 8 classes/2 anchors). So a bird (744) or people/global model
  sent on 0x1F is decoded by `cAnimalDetectionPostprocess_*` and inherits its
  10-class/4-anchor contract. [A] for the tables/framework, [B] for the intent.

---

## 8. Would a 96×64 ROI with a stride-4/8 backbone work?

Grid topology [A]:

```
ROI 96×64 @ stride 4 :  96/4 = 24 , 64/4 = 16   ->  24×16
ROI 96×64 @ stride 8 :  96/8 = 12 , 64/8 =  8   ->  12×8
stock 384×256 @ s16  :  384/16 = 24 , 256/16 = 16 ->  24×16   (OutmapSet record 1)
stock 384×256 @ s32  :  384/32 = 12 , 256/32 =  8 ->  12×8    (OutmapSet record 2)
```

**Verdict: grid-compatible, anchor-scale-incompatible as shipped.**

* The post-processor only ever sees the two grids, and `(24×16, 12×8)` is *exactly*
  what a 96×64 ROI at stride 4/8 produces. A 96×64 model would drive the stock
  post-processor with zero grid changes. [A]
* But `AnchorBox_Table` is a read-only `const int16` of **absolute pixel** sizes in a
  384×256 frame (max 200×200), with no width/height divisor stored anywhere, so a
  4× smaller ROI needs 4× smaller anchors: animal `(1.75,1.75) (15,15) (40,35) (50,50)`,
  vehicle `(2.75,…) … (43.75,43.75)`. That requires **patching the table** (or training
  the 96×64 model so its `tw/th` absorb a 4× anchor error). [A] for the mismatch, [B]
  for the mitigation.
* Boxes are likewise emitted in input-pixel space; a consumer expecting 384×256
  coordinates must scale by 4×.
* The `Cv_Table` LUTs are per-channel score→probability maps and are resolution-
  independent, so they do not block a 96×64 model (though a re-quantised model would
  ideally get its own floors). [B]

This is not a hypothetical: the stock backbone *is* `/16` and `/32` (§4.3: three
stride-2 4×4 stem convs `layer1/2/4`, then `layer8-maxpool` → `/16`; `layer16-maxpool`
→ `/32`). A 96×64 backbone with stride 4 at head 1 and stride 8 at head 2 reproduces
the identical tensor shapes `24×16` / `12×8`, so the post-processor's grid, anchor
loop (2 per cell), channel split (2×(5+10) animal, 2×(5+8) vehicle) and NMS all apply
unchanged. Only the *pixel scale* of the anchors differs by 4×.

---

## 9. UNKNOWN list

| # | unknown | what would settle it |
|---|---|---|
| 1 | whether `layer13-conv` / `layer20-conv` (head-layout descriptors, so `+0x4B` is scale data there) are exactly 1×1 s1 | they are the 30-channel output convs and the heads are declared at 24×16 / 12×8, which allows no downsampling; a CEVA decode of the conv op would confirm k=1 s=1 |
| 2 | exact `Cv_Table` semantics ("conversion LUT" vs something else) | CEVA-XM6 decode of the `Cv`/`CvIndex` loads in `CAnimalDetectionPostProcess_DetectBoundingBoxes` |
| 3 | `CvIndex` value meaning (`(class,slot)` vs element offset) | same as #2 |
| 4 | channel order (anchor-major vs interleaved) | decode `decodeBoundingBox` (0x41E6E7E0) index arithmetic |
| 5 | NMS per-class vs cross-class IoU | `_nmsParams` layout / inner loop of `nmsVecC` (0x41FB49E0) |
| 6 | meaning of `Threshold_Table[2] = 0.8` | cross-reference ARM readback or a CEVA decode of the threshold compare |
| 7 | why `Cv` has 12 (animal) / 32 (vehicle) blocks vs 30 / 26 channels | per-channel quantiser scale grouping; needs the qdata scale arrays correlated with `CvIndex` |

---

## 10. Artefacts

```
part2_scratch/
  p2_elf.py          ELF3 parser + VA->file mapper (single source of truth)
  p2_sym.py          §1 symbol census            -> tables_dump.txt §A
  p2_tables.py       §2 raw bytes + dtype decode -> tables_dump.txt §B
  p2_cv_analyze.py   §3.1/3.2 structure, period  -> tables_dump.txt §C
  p2_cv_blocks.py    §3.2 per-block characterisation -> §G
  p2_xref.py         VA reference scan (u32/16)  -> §D
  p2_ptrscan.py      pointer-table scan          -> §E
  p2_funcimm.py      per-function immediate scan -> §F
  p2_fwtable.py      framework dispatch table    -> §H
  p2_nms.py          §6 NMS evidence + 3rd path  -> §I
  p2_registry.py     ARM model registry          -> §J
  p2_qdata_stride.py §4.3 qdata stride walk      -> §K
  tables_dump.txt    all raw output (sections A-K)
  syms.json          machine-readable symtab
```
