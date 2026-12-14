# NP2K Skeleton Blueprint — Keypoint-as-Box on NIKON Z8 / EXPEED 7

**Scope.** The exact technical contract for running two keypoint detectors on the
CEVA NeuPro-S (`NP2K`) **in true hardware parallel** with the IPU 700/744:

| slot | NP2K cmd | stock model slot | skeleton assignment |
|---:|---:|---|---|
| **0** | `0x20` | `qdata_vehicle` (`0xFE9B0` B) | **People Skeleton** (keypoint-as-box) |
| **1** | `0x1F` | `qdata_animal` (`0x108770` B) | **Bird Skeleton** (keypoint-as-box) |

Every claim below is tagged **[A]** (proven by bytes / symbol / exact address),
**[B]** (inferred), or **[UNKNOWN]**.  The Part 1 and Part 2 tables are
reproducible from `qdata_codec.py`, `part1_scratch/`, and `part2_scratch/`.

---

## 0. Executive contract

| item | value | tag |
|---|---|---|
| container | `XM6NeuPro` v9, 0x40-byte header + metadata + 3-section weights | [A] |
| input | 384×256 stock, 3-channel 8-bit planar YUV, one base pointer + W/H + tags 3/2 | [A base/W/H, B format] |
| weights | C-tiled `(O/8, I, KY, O%8, KX)`, 4×4 phase stencil for stride-2 stems | [A] |
| backbone | 3 stride-2 4×4 stems + 2 maxpools → **24×16** and **12×8** head grids | [A] |
| slot 0 post-proc | vehicle: 26 ch = 2×(5+8), 8 classes, anchors (11,11)(35,35)(90,90)(175,175) | [A] |
| slot 1 post-proc | animal: 30 ch = 2×(5+10), 10 classes, anchors (7,7)(60,60)(160,140)(200,200) | [A] |
| NMS | class-aware (class-id array input), per-class thresholds; strict within-class IoU unproven | [A class-aware, B IoU] |
| 96×64 ROI | grid-identical (96/4=24, 64/4=16; 96/8=12, 64/8=8); anchors must scale ¼ | [A grid, A anchor mismatch] |
| parallel launch | NP2K `0x1D` download + `0x1F`/`0x20` jobs, IPU 700/744 independent | [A] |
| ARM64 box readback | **no static box-array consumer found**; only a compact 3×u16 + 0x20 B summary | [A negative] |

**The hard blocker for a 9-keypoint People skeleton:** the `0x20` vehicle
post-processor has only **8 classes**.  `26 = 2×(5+8)` is forced by the bytes
(§2.3).  A 9-keypoint skeleton therefore needs either (a) 8 keypoints, (b) the
**animal** post-processor (10 classes) on slot 1, i.e. swap People→`0x1F` and
Bird→`0x20`, or (c) a patched ELF3 table.  See §4.

---

## 1. Part 1 — the `qdata` weight contract

### 1.1 Three mini-containers, not one prologue [A]

The weights payload is a chain of mini-containers, each with the same shape:

```
B+0x00..B+0x3B  header        B+0x3C  u32 0x5AA5A55A
B+0x50          n × 11-u32 records, stride 0x2C
B+0x50+0x2C*n   tile table
...             payload
```

| blob | sec | base | records | layers |
|---|---:|---:|---:|---|
| VEH | 0 | `0x0` | 8 | layer1,2,3,4,5,6,7,9 |
| VEH | 1 | `0x3E3C0` | 4 | layer10,11,12,13 |
| VEH | 2 | `0xC1600` | 3 | layer17,18,19 |
| ANI | 0 | `0x0` | 8 | layer1,2,3,4,5,6,7,9 |
| ANI | 1 | `0x3E3C0` | 4 | layer10,11,12,13 |
| ANI | 2 | `0xC1A40` | 4 | layer17,18,19,20 |

Continuation sections store **section-relative** offsets.  That single fact is
what unlocks the tail.  The metadata conv-descriptor order is exactly the
record order. [A]

### 1.2 Record fields [A]

```
off0 weight start      off1 qparam0 start (= weight end)
off2 qparam1 start     off3 shift start
off4 bias start        off5 aux start
off6 0                 off7 aux2 start
off8 tile-block start  off9 tile-unit count   off10 tile-table entry
```

Buffer sizes: `qparam0/1 = 4*align4(C_out)`, `shift = align8(C_out)`,
`bias = 2*align8(C_out)`, `aux/aux2 = align8(C_out)`.  `qparam0/1` are **not**
IEEE-754; `shift` is `0x0F/0x10`, `aux` is `0x0E`, `aux2` is `0x00/0xFF`.
Their exact fixed-point semantics are [?]; only `qparam0/1` change between
stock and optimized. [A sizes/offsets; ? encoding]

### 1.3 Every layer's geometry [A]

`weight_bytes = 2 * C_in * C_out_pad * k_store^2`, with `C_in` from the
parent map (layer17 ← layer9 through the route) and `C_out_pad =
align4(C_out)` for 1×1 heads.  `k_store` is **4** for layer1/2/4 (stride-2
phase stems), **3** for dense convs, **1** for the two 1×1 heads.

| conv | VEH (C_out, C_in, k_sem, k_store) | ANI |
|---|---|---|
| layer1 | 16,3,3,4 | 16,3,3,4 |
| layer2 | 16,16,3,4 | 16,16,3,4 |
| layer3 | 16,16,3,3 | 16,16,3,3 |
| layer4 | 32,16,3,4 | 32,16,3,4 |
| layer5/6 | 32,32,3,3 | 32,32,3,3 |
| layer7 | 64,32,3,3 | 64,32,3,3 |
| layer9 | 64,64,3,3 | 64,64,3,3 |
| layer10 | 64,64,3,3 | 64,64,3,3 |
| layer11 | 128,64,3,3 | 128,64,3,3 |
| layer12 | 128,128,3,3 | 128,128,3,3 |
| layer13 (head 1) | 26→28,128,1,1 | 30→32,128,1,1 |
| layer17 | 64,64,3,3 | 64,64,3,3 |
| layer18 | 128,64,3,3 | 64,64,3,3 |
| layer19 | 26→28,128,1,1 | 96,64,3,3 |
| layer20 (head 2) | — | 30→32,96,1,1 |

Exact per-layer offsets/sizes are in `QDATA_SCHEMA.md` §3.4.

### 1.4 Axis order — the C-tiled proof [A]

For a `k_store=4` layer the 16-cell slot is **not** one contiguous 3×3 kernel.
Exhaustive enumeration of all `(O,I,KY,KX)` permutations and all O/I tile
splits shows: **no** OIHW/OHWI/IHWO/contiguous-16 layout gives 9 non-zeros per
kernel.  The unique accepted family is

```
index(o,i,ky,kx) = (((o//8)*C_in + i)*k_store + ky)*(8*k_store)
                   + (o%8)*k_store + kx
```

with the 9-of-16 stencil (`.` = structural zero):

```
ky=0  # # # #
ky=1  # . # .
ky=2  # # . .
ky=3  # . . .
STENCIL = {0,1,2,3,4,6,8,9,12}   PAD = {5,7,10,11,13,14,15}
```

Verified on **816 kernels per blob × 4 blobs, 0 pad violations**, and
operationally: `unpack_conv_weights` → `pack_conv_weights` reproduces **all
13 VEH / 14 ANI 3×3 and 4×4 tensors byte-for-byte** in the gate suite.  The
stencil is the 2×2 phase decomposition of a 3×3 stride-2 kernel (4+2+2+1 = 9),
which is why layer1/2/4 store 4×4.  [A]

Dense 3×3 layers use the same C-tiled family with `k_store=3` [B, strong].
1×1 heads store `align4(C_out)` channels; their padding interleave is
observed but not fully decoded [A observed, B layout], so the codec preserves
them verbatim (the pack/unpack gate deliberately excludes them).

### 1.5 Spatial contract [A]

The stride is explicit: `body+0x4B/+0x4F` are u32 `(stride_h,stride_w)`, `2,2`
for layer1/2/4 and `1,1` otherwise.  The graph declares `layer8-maxpool` and
`layer16-maxpool`.  The walk is

```
384×256 → l1 s2 192×128 → l2 s2 96×64 → l3 s1 96×64 → l4 s2 48×32
        → l5/6/7 48×32 → l8 pool 24×16 → l9..12 24×16 → l13 head1 24×16
        → l15 route → l16 pool 12×8 → l17/18/19 12×8 → (ani l20) 12×8
```

This is independently confirmed by `OutmapSet_Table` (ELF3 `0x421F1788` /
`0x4221C7FC`, identical `18 00 10 00 02 00 0C 00 08 00 02 00` =
`uint16[6] = [24,16,2, 12,8,2]`). [A]

### 1.6 Byte-exactness results [A]

`test_qdata_roundtrip.py`: **32/32 PASS, exit 0**.

* all four blobs round-trip with 0-byte diff and identical SHA-256;
* every weight byte is tiled (0 unparsed tail);
* vehicle 539,547 / animal 556,027 changed bytes are **100 %** attributed to
  named per-layer tensors (0 outside);
* 4×4 stencil: 0 violations on all four blobs;
* `unpack`→`pack` byte-exact for all 13 VEH / 14 ANI 3×3 & 4×4 tensors.

---

## 2. Part 2 — the ELF3 post-processor contract

### 2.1 Tables (exact) [A]

`OutmapSet_Table` (both networks, identical):
`[24,16,2, 12,8,2]` → grids **24×16** and **12×8**, **2 anchors/cell**.

`AnchorBox_Table` (`int16 (w,h)` pixels):

| # | animal | vehicle |
|---:|---|---|
| 0 | (7,7) | (11,11) |
| 1 | (60,60) | (35,35) |
| 2 | (160,140) | (90,90) |
| 3 | (200,200) | (175,175) |

`AnchorNo_Table` = `00 01 02 03` (4 anchors = 2/grid × 2 grids) both.

`ClassEffectiveTh_Table` (`int16`, ÷1000): animal
`[941,941,801,801,801,801,941,941,801,801]` = 0.941/0.801 ×10;
vehicle `[981]×8` = 0.981 ×8.

`ClassReferenceTh_Table` = `[300]` ×10 / ×8 = 0.300.

`Threshold_Table` (float32, identical) = `[0.3, 0.5, 0.8]`
(`0x3E99999A, 0x3F000000, 0x3F4CCCCD`).  The 0.3 tie fixes the int16 scale to
1/1000.

`Cv_Table` is **not** per-cell geometry: it is `float32` blocks of exactly
**1000 monotone values** — animal 12 blocks × 1000 = 48,000 B, vehicle 32 ×
1000 = 128,000 B.  [A]  `CvIndex_Table` has 12 / 32 `u16` entries, one per
block, `(hi<<8)|lo`, `max(hi) = 9 / 7 = N_classes−1`.

### 2.2 Grid / channel proof [A]

* Animal 30 ch = `2 anchors × (5 + 10 classes)` = 2×15.  Vehicle 26 =
  `2 × (5 + 8)` = 2×13.  The only decomposition consistent with the measured
  class counts (10 / 8); `4 anchors×5+nc` gives 28 ≠ 26 for vehicle and is
  refuted.
* Grids 24×16 and 12×8 are proven twice (OutmapSet + stride walk).  The
  earlier 48×32/24×16 hypothesis double-counts the 3 stride-2 stems.

### 2.3 Packing and NMS

Channel order within an anchor is `[tx, ty, tw, th, obj, cls0..clsK-1]` per
anchor, anchor-major [B, Darknet lineage].  Anchor assignment {0,1}→24×16,
{2,3}→12×8 (large anchors on the coarse grid) [B].

NMS is **class-aware**: both `MathXM6DetectionOutputNmsVec` (0x41FB3FE0) and
`nmsVecC` (0x41FB49E0) take a **third `short const*` class-id array**, and the
per-class thresholds are independent (10/8 values).  Whether the IoU test is
strictly within-class or cross-class is [UNKNOWN]; the `_nmsParams` layout
would settle it.  For keypoint-as-box this matters: if within-class, two
keypoints of the **same** class that overlap may suppress each other; if
cross-class, different keypoint classes are safe.

### 2.4 Model identity and third path

The model registry (ARM64 `0xA02813330` = file `0x4B1E330`) maps
700/710/720/740/750/760/744/754/770 to indices 0..8.  The **blob** is chosen
by the model ID, but the **post-processor is chosen by the command**:
`0x1F` → animal (10-class) tables, `0x20` → vehicle (8-class) tables.
`CMdcskNp_*` is only an alternative backend binding (`MdcskNp.cpp`) with the
same `tagCdnnNetwork_Private*` interface — **no** `_Api`, no `_Main`, no model
blob.  `g_NikonDspFrameworkFunctionTable` (0x4221C808) has exactly **two**
live inference entry points: `CAnimalDetectionApi` `[0x7C]` and
`CVehicleDetectionApi` `[0x80]`.  There is **no third network/raw-output
path**. [A]

### 2.5 96×64 verdict

Grid-compatible: `96/4=24, 64/4=16` and `96/8=12, 64/8=8` are bit-identical
to the stock grids.  Anchor-scale-incompatible as shipped: the anchor table is
absolute pixels in a 384×256 frame with no divisor, so a 96×64 ROI needs
¼-scale anchors (animal `(1.75,1.75)…(50,50)`, vehicle `(2.75,…)…(43.75)`),
or a model trained so `tw/th` absorb the 4× error.  The `Cv` LUTs are
resolution-independent. [A mismatch, B mitigation]

---

## 3. Part 3 — ARM64 readback and input pixel format

### 3.1 Address-base correction [A]

The existing `NP2K_PROTOCOL.md` writes the NP2K global block as
`0xA3BD1DE8` / `0xA3BD4340`.  The actual instructions materialise a **40-bit**
address:

```
mov  x8, #0x1de8 ; movk x8,#0x3bd,lsl#16 ; movk x8,#0xa,lsl#32 ; movk x8,#0,lsl#48
=> x8 = 0xA03BD1DE8        (not 0xA3BD1DE8)
```

Same for the stream table: `0xA03BD4340` (not `0xA3BD4340`).  All addresses
below use the corrected base.  [A: instruction bytes at `0x40FE8570`,
`0x40FEB484`, `0x40FED6EC`.]

### 3.2 Input pixel format [A structure, B exact format]

The stream object is `0xA03BD4340 + (id%6)*0x1A0 + 0x120`; the builders read
`[obj+0x50]` (image pointer), `ldrh [obj+0x36]` (W), `ldrh [obj+0x38]` (H).
The **plane setup** function `0x4100FA7C` reads **three** pointers:

```
0x4100FAC0  ldr x0,[x21,#0x50]   ; plane 0
0x4100FACC  ldr x8,[x21,#0x58]   ; plane 1
0x4100FADC  ldr x8,[x21,#0x60]   ; plane 2
0x4100FAF0  ldrh w8,[x21,#0x28]
0x4100FAF8  ldrh w10,[x21,#0x38] ; H
0x4100FB20  lsl x17,x11,#1       ; ×2 chroma scaling
```

and builds three per-plane descriptors (ptr at `+0x00/+0x08/+0x10`, ROI/dims at
`+0x18..+0x32`), with scaled dimensions derived from a per-format table at
`0xA03BD78D0+0x1C..0x22`.  The ×2 chroma math and the three plane pointers
are the signature of **planar YUV 4:2:0 (Y, U, V)**, not RGB/NV12-interleaved.
[B high confidence]

The NP2K descriptor itself carries only `{type=3; pad; ptr=[obj+0x50]; W; H;
tag2=2}`.  The single pointer is the Y plane; the DSP input layer derives U/V
from the base and W/H.  The qdata `data` descriptor is byte-identical for
VEH/ANI: W=384 at `+0x4A`, H=256 at `+0x4E`, u16 mirror 384 at `+0x60`, and
small fields `+0x5C = 0x01000003`, `+0x62 = 8`, `+0x66 = 1` — consistent with
**3 channels, 8-bit**.  Tag 3 / tag 2 are the only format selectors; the
exact enum mapping is [UNKNOWN] without the CEVA input-layer decoder.

**W/H can be 96×64**: the builders read them as signed 16-bit and store them
with **no comparison against 384/256** (scan of 0x40FE73C8..0x40FE7E60 finds
only `add #0x180` buffer offsets, no `cmp #0x180/#0x100`).  The constraint is
the graph and the post-processor grids, not the ARM64 builder. [A]

### 3.3 Box-array readback: what is actually on ARM64 [A negative + UNKNOWN struct]

The two detection buffers passed to the DSP are

| cmd | param+0x18 | param+0x20 |
|---|---:|---:|
| 0x1F | `0xA03BD1DE8+0x490` | `+0x598` |
| 0x20 | `+0x658` | `+0x760` |

An exhaustive absolute-address scan of the ARM64 image (0x40C00000–0x40D00000,
0x40E00000–0x40F00000, 0x40FE0000–0x40FF0000, 0x41000000–0x41200000) finds
**only the builder's pointer stores** to these addresses — **no static load**
dereferences them.  They are DSP-side output descriptors; the ARM64 side never
reads them directly.

The only per-frame result publisher in this path is `0x40FE8568`:

```
0x40FE8590  mov  w9,#1 ; strb w9,[x8],#2
0x40FE859C  add  x10,x19,x9
0x40FE85A0  ldrh w10,[x10,#0x7d0]    ; 3 x u16 from 0xA03BD1DE8+0x7D0
0x40FE85A4  strh w10,[x8,x9]         ; into caller record +0x20
0x40FE85B4  ldr  x8,[x19,#0x780]     ; pointer to a 0xA8-byte job descriptor
0x40FE85C0  ldr  x1,[x8,#0x80]       ; descriptor+0x80
0x40FE85C8  bl   #0x4127a900         ; memcpy 0x20 B to [x0+0x28]+0x2a0
0x40FE85CC  ldr  x0,[x19,#0x7d8] ; ... free
```

`[0xA03BD1DE8+0x780]` is **not** a box array: the writer `0x40FE83C8` fills it
with a 0xA8-byte image/job descriptor of the same shape as the input descriptor
(`+0x00=type=3, +0x08=ptr, +0x10=W/H, +0x18=2, +0x1C=registry index`, then six
`{ptr,len}` pairs).  So `0x40FE8568` publishes a **compact summary**: a status
byte, three `u16` values, and 32 bytes from the next-stage descriptor.

**Conclusion.** There is no statically visible ARM64 box-array readback for
`0x1F`/`0x20`.  The decoded boxes live in the DSP
`tagAnimalDetectionPostprocess_Buffer` and are consumed on the DSP.  The exact
per-box struct and coordinate scale are **[UNKNOWN]** from ARM64 alone.

**Runtime experiment to settle it.**  After the `0x4161002` (0x1F) or
`0x4161001` (0x20) completion, dump the DSP output descriptors at
`0xA03BD1DE8+0x490`/`+0x598` (0x1F) and `+0x658`/`+0x760` (0x20), and the
buffer returned by `CAnimalDetection_SetOutputDataBuffer`
(`0x41D139E0`) / `CVehicleDetection_SetOutputDataBuffer` (`0x41D16DE0`).
Look for a leading `u16` count followed by N records; the Darknet-lineage
candidate is 6 values `{x,y,w,h,score,class}` in input pixels or 1/1000
fixed-point.  The first 32 bits after the count decide the format.

### 3.4 Parallel scheduling [A]

* `0x40FE9F8C` (frame state machine) launches the `0x20` builder via
  `0x40FEA340` at `0x40FEA240` (mask bit 3) and the `0x1F` builder via
  `0x40FEA40C` at `0x40FEA25C` (mask bit 5).
* Command `0x1D` downloads **both** blobs (`0x40FE85E4`); `0x1F` runs the
  animal/bird slot, `0x20` the vehicle/people slot.
* Completion events: `0x20` → `0x4161001` → handler `0x40FEB46C`;
  `0x1F` → `0x4161002` → handler `0x40FEB6D8`; `0x1D` → `0x4161010`.
  The handlers only signal a wait-queue; they do not dereference the result.
* The two NP2K jobs are independent queue entries; the IPU 700/744 runs are
  separate engines.  True parallelism is therefore a matter of issuing both
  jobs before waiting, not of a shared DSP lock.  [A for the two jobs, B for
  the exact overlap window]

---

## 4. Skeleton design on this contract

### 4.1 Keypoint-as-box encoding

Each keypoint is one detected box:

```
box = (x, y, w, h), score = visibility, class_id = keypoint_type
```

The post-processor already outputs exactly this tuple per candidate (class +
score + box).  A keypoint head is a 1×1 conv with
`C_out = 2 × (5 + N_keypoints)` (2 anchors), replacing layer13/layer19 (VEH)
or layer13/layer20 (ANI).  The 3×3 body and the two grids stay the stock ones.

For the stock tables:

| slot | post-proc | channels | keypoint slots | anchor set |
|---:|---|---:|---:|---|
| 0 (0x20) | vehicle | 26 = 2×(5+8) | **8 classes** | (11,11)(35,35)(90,90)(175,175) |
| 1 (0x1F) | animal | 30 = 2×(5+10) | **10 classes** | (7,7)(60,60)(160,140)(200,200) |

### 4.2 The 9-keypoint People problem [A]

A 9-keypoint People skeleton (LeftEye, RightEye, Nose, HeadCenter,
LeftShoulder, RightShoulder, …) needs **9 class ids**.  The `0x20` vehicle
post-processor has only 8.  Options, in order of preference:

1. **Swap the slots**: People → `0x1F` (10 classes), Bird → `0x20` (8 classes,
   7 keypoints).  This is the only option that preserves both skeleton
   definitions with **zero ELF3 changes**.  The user's slot naming is then
   inverted relative to the stock subject, but the two commands are just
   model slots.
2. Use **8 People keypoints** on `0x20` (e.g. merge HeadCenter/Nose).
3. Patch `cVehicleDetectionPostprocess_ClassEffectiveTh_Table` /
   `ClassReferenceTh_Table` / `CvIndex_Table` to 9 classes and rebuild a
   28-channel head (`2×(5+9)=28`).  This is a firmware modification, not a
   blob swap.

The 2-anchor × 8/10-class layout gives **960 anchor slots** over 480 cells,
far more than a skeleton needs, but the class id is the only semantic tag in
the stock output; do **not** assume the anchor index survives to ARM64.

### 4.3 Bird skeleton (7 keypoints)

Fits either slot.  Recommended: `0x20` (8 classes) after the swap, or `0x1F`
(10 classes) as shipped.  Use the coarse-grid anchors for body/head and the
fine-grid anchors for eyes; the animal anchor set already has the asymmetric
(160,140) pair that suits a bird body.

### 4.4 96×64 ROI mode

The stock network is 384×256.  A 96×64 ROI is attractive for small-bird eye
refinement (`BIRDNP` is exactly 96×64).  Contract:

* Build a qdata graph with input W/H = 96/64 and a stride-4/8 backbone so the
  heads land on **24×16 / 12×8** — the stock grids. [A]
* Patch or retrain the anchors to ¼ scale; the stock anchor table is absolute
  pixels with no divisor. [A]
* Boxes are in the ROI's own pixel space; scale by 4× for 384×256 consumers.
* The ARM64 builder accepts 96/64 (no W/H validation). [A]

### 4.5 Parallel pipeline with IPU 700/744

```
frame ──► IPU 700 (People body/head/face)  ─┐
      └─► NP2K 0x20 (People Skeleton)       ├─► ROI keypoint fusion
      └─► IPU 744 (Bird body/head/eye)      ─┤
      └─► NP2K 0x1F (Bird Skeleton)         ─┘
```

Issue `0x1D` (download) once, then `0x1F` and `0x20` back-to-back before
waiting on `0x4161002`/`0x4161001`; the IPU runs are independent engines.  The
DSP completion callback only signals; the boxes are consumed on the DSP side
or via the runtime descriptor dump (§3.3).

---

## 5. Remaining real-camera verification checks

1. **Box struct / coordinate scale** — dump the DSP output descriptor after
   `0x4161001`/`0x4161002` (§3.3).  This is the #1 unknown.
2. **NMS within-class vs cross-class** — two same-class keypoints that overlap
   (e.g. two birds' eyes in a flock) may suppress.  Trace `_nmsParams` or test
   with two synthetic overlapping boxes.
3. **Input pixel format** — confirm planar YUV420 vs I420/NV12 by feeding a
   known-color frame and reading the DSP's first-layer input dump.
4. **96×64 acceptance** — the ARM64 builder accepts it; the DSP/qdata input
   layer must also accept 96/64.  Verify with a minimal 96×64 graph.
5. **Anchor ¼ scaling** — patch or retrain; verify on a 96×64 ROI.
6. **Keypoint class cap** — confirm 8 vs 9/10 classes on the chosen slot.
7. **Blob-size / licence check** — ELF3 has `"Failed to validate customer node
   license"`; whether the NP2K path enforces it is [UNKNOWN].
8. **Parallel overlap** — measure the actual IPU/NP2K overlap on a frame with
   both subjects; the queue is independent but the state machine serialises
   the *publish* step.
9. **qparam encoding** — the 4-byte-per-channel `qparam0/1` are not IEEE-754;
   a compiler that emits them must match Nikon's fixed-point convention.
10. **4×4 stem training** — a custom 96×64 or 384×256 skeleton must keep the
    stride-2 4×4 phase stems if it wants the stock 24×16/12×8 grids.

---

## 6. Reproduction

```powershell
python selftrain\np2k_compiler\test_qdata_roundtrip.py          # 32/32 PASS, exit 0
python selftrain\np2k_compiler\part1_scratch\p23_axis_proof.py  # layout proof
python selftrain\np2k_compiler\part1_scratch\gen_schema_tables.py
python selftrain\np2k_compiler\part2_scratch\p2_tables.py       # table bytes
```

Key artifacts: `qdata_codec.py`, `QDATA_SCHEMA.md`,
`test_qdata_roundtrip.py`, `part1_scratch/SCHEMA_TABLES.md`,
`part2_scratch/FINDINGS.md`, `part2_scratch/tables_dump.txt`,
`part3_scratch/` (dead-reckoning scans; see §3).

---

## 7. Bottom line

* **Part 1 is closed [A]:** every vehicle/animal conv is byte-mapped, the
  C-tiled 4×4 stencil is proven across all four blobs, and unpack→pack is
  byte-exact for every 3×3/4×4 tensor; the 0-byte round-trip and 100 %
  changed-byte attribution pass (32/32).
* **Part 2 is closed [A]:** the post-processor tables decode to 24×16/12×8,
  2 anchors/cell, 10/8 classes, exact anchors and thresholds; the 96×64 grid
  is native, the anchors need ¼ scaling.
* **Part 3 is partly closed:** the input is 3-plane 8-bit YUV (YUV420
  signature), W/H are unrestricted (96×64 legal at the builder), and there is
  **no static ARM64 box-array readback** — the boxes are DSP-side.  The exact
  per-box struct and coordinate scale remain the one real-camera unknown and
  are listed as check #1.
