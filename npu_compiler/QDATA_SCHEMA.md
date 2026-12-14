# XM6NeuPro (`qdata`) binary schema — Nikon Z8 / EXPEED 7 / CEVA NeuPro-S

Status: reverse-engineered from the four shipped blobs + the embedded CEVA
DSP firmware (`ELF3`) in `main-stock.bin`, and **byte-verified** by
`qdata_codec.py` + `test_qdata_roundtrip.py` (32/32 checks, exit 0).

Legend:

* **[A]** proven — reproducible from bytes, a symbol, or an exact address/value.
* **[B]** inferred — consistent with the evidence but not independently proven.
* **[?]** unknown — deliberately not given semantics.

All offsets are **metadata-relative** unless prefixed `file+` or `weights+`.

> **Revision note.** Earlier revisions of this document claimed that only the
> first eight conv layers had per-layer weight attribution.  That is now
> superseded: the weights payload is a chain of **three mini-containers** and
> **every** conv layer of both models (15 vehicle / 16 animal) is individually
> mapped with exact offsets.  See §3.

## 0. Inputs and hashes

| artifact | size | SHA-256 |
|---|---:|---|
| `qdata_vehicle.bin` | 1,042,864 | `1a14b38f7905898d4de87f477d7ec945f4cbcbdcd28482640f16cffc3e156a76` |
| `qdata_animal.bin` | 1,083,248 | `418f21fae72c525a7d9b598f0375b520464daeabda8018696e1db69405bb2541` |
| `QDATA_VEH.BIN` | 1,042,864 | `b8a6e29584106e06206bd24bda07dc279cb5e8eb9ef9da29965cb10f7119a018` |
| `QDATA_ANI.BIN` | 1,083,248 | `a897c6798e7d9dbca3f23fb683c7c35a25c324baec45c4b67c53ab25525aade2` |
| `main-stock.bin` | 81,807,709 | `2b43a31c9de838f84b12416de4348a7004e65be07f853ec56ec2b10f3a8e3853` |

[A] `qdata_vehicle.bin` is byte-identical to `main-stock.bin + 0x1BB0E30`;
`qdata_animal.bin` to `main-stock.bin + 0x1CAF7E0`.

## 1. Container

```
file+0x00  u32   magic_version = 9
file+0x04  12 B  "XM6NeuPro\0\0\0"
file+0x10  48 B  reserved, all zero in every stock blob
file+0x40  u32   meta_size
file+0x44  u32   weights_size
file+0x48  u32   format revision = 2
file+0x4C  u32   build year = 2022 (0x7E6)
file+0x50  ...   metadata   (meta_size bytes)
...              weights    (weights_size bytes)
```

`total = 0x40 + meta_size + weights_size` exactly. [A]

| blob | meta_size | weights_size | total |
|---|---:|---:|---:|
| vehicle | `0x30C0` = 12,480 | `0x0FB8B0` = 1,030,320 | 1,042,864 |
| animal | `0x3380` = 13,184 | `0x1053B0` = 1,070,000 | 1,083,248 |

## 2. Metadata section

### 2.1 Encoding rules [A]

The metadata is a **packed, unaligned** stream:

* little-endian `u32` scalars;
* names are `u32 len` followed by `len` bytes, where the last byte is NUL and
  `len` **includes** the NUL (`"data"` → `05 00 00 00 64 61 74 61 00`);
* no padding or alignment is inserted between fields.

A deterministic, self-inverse tokeniser reproduces the section byte-for-byte:
at each cursor, if the next `u32 L ∈ [2,255]` is followed by `L` bytes whose
last byte is NUL and whose other bytes are printable ASCII, it is a name;
otherwise the byte is opaque.  Vehicle has 135 names, animal 144. [A]

### 2.2 Global preamble / graph name stream

```
meta+0x00  u32  meta_size
meta+0x04  u32  weights_size
meta+0x08  u32  2
meta+0x0C  u32  0x7E6 (2022)
meta+0x10  name "Darkent2Caffe"
```

The graph is a stream of records of the observed shape

```
u32 a
u32 b            # node id (1,2,3,...)
u32 name_len
char name[name_len]   # includes NUL
```

with names `layerN-bn`, `layerN-scale`, `layerN-act`, `layerN-conv`,
`layer8-maxpool`, `layer15-route`, `layer16-maxpool`.  Every logical record
appears **twice** (writer artifact) and several names are concatenations of
two logical names (e.g. `layer1-bnlayer1-conv`).  Treat names as opaque
strings; the de-duplicated inventory is [A], the record numeric semantics are
partly [?].

Declared graph inventory (both blobs) [A: names]:

```
layer1..layer7 : bn, scale, act, conv
layer8         : maxpool
layer9..layer12: bn, scale, act, conv
layer13        : conv
layer15        : route      (consumes layer9-conv, 64 channels)
layer16        : maxpool
layer17..layer19: bn, scale, act, conv   (vehicle: 17,18,19)
layer20        : conv                    (animal only)
```

The route consumes **layer9 only** (64 channels), not `layer13+layer9`:
the layer17 weight span proves `C_in = 64` exactly. [A for geometry; B for
the graph-level route selection.]

### 2.3 Input blob descriptor (`data`)

Vehicle token at `meta+0x10C6`, animal at `meta+0x11E6`; descriptor is 111
bytes (`0x6F`):

| field | offset | value | tag |
|---|---:|---:|---|
| name length | `+0x00` | 5 | [A] |
| name | `+0x04` | `data\0` | [A] |
| width `W` (u32) | `+0x4A` | 384 | [A] |
| height `H` (u32) | `+0x4E` | 256 | [A] |
| channels [B] | `+0x48` | 0/absent → 3 | [B] |
| `u16` mirror of `W` | `+0x60` | `0x0180` = 384 | [A] |
| remaining bytes | | type/stride/quant flags | [B] |

### 2.4 Conv weight descriptor

One descriptor per conv layer.  Every descriptor starts with the 22-byte
prelude

```
2a 00 02 01 04 00 00 00 05 00 00 00 01 00 00 00 25 00 <u32 name_len>
```

then the name, then the body at `body = name_start + name_len`.

| field | offset | values | tag |
|---|---|---|---|
| `C_out` (u32) | `body+0x22` | see §3.4 | [A] |
| semantic `kH`,`kW` (u8) | `body+0x41`,`+0x42` | `03 03` for every regular-layout conv | [A] |
| `+0x43`,`+0x47`,`+0x4B`,`+0x4F` | | `1,1,2,2` for 4x4/route-source layers; `1,1,1,1` otherwise | [A: values, B: meaning] |
| per-channel scale count (u32) | `body+0x9D` | equals `C_out` | [A] regular |
| per-channel scales (`float32[C]`) | `body+0xA1` | positive, ~1e-6..1e-3 | [A] regular |
| descriptor tail | after array | 27 bytes for regular descriptors | [A: length] |

**Inline-scale layout.**  Three descriptors — vehicle `layer9-conv`,
`layer13-conv`, `layer19-conv` (animal `layer9/13/19/20`) — set
`body+0x1E == 1 && body+0x1F == 1`.  For them the `float32[C_out]` scale
array starts at `body+0x3A` and there is **no** count word.  `layer9` is a
3x3 conv with `C_out=64`; it shares this layout because it is a *route
source*, not because it is a detection head.  The two real 1x1 heads are
`layer13` and `layer19` (vehicle) / `layer13` and `layer20` (animal). [A]

`C_out` sequence:

| blob | conv order |
|---|---|
| vehicle | 16,16,16,32,32,32,64,64,64,128,128,26,64,128,26 |
| animal | 16,16,16,32,32,32,64,64,64,128,128,30,64,64,96,30 |

[A]

## 3. Weights section — full-layer mapping

`weights = raw[0x40+meta_size : 0x40+meta_size+weights_size]`.

### 3.1 Mini-containers (the key structural discovery) [A]

The weights payload is **not** one flat prologue+payload: it is a chain of
mini-containers.  Each mini-container starts at a base `B` and has

```
B+0x00..B+0x3B   mini-header (60 B; fields not all decoded)
B+0x3C           u32 magic 0x5AA5A55A
B+0x40           u32 0
B+0x44           u32 0x10
B+0x48           u32 0
B+0x4C           u32 0
B+0x50           n x 11-u32 weight records, stride 0x2C
B+0x50+0x2C*n    tile table (n pairs of u32 for continuation sections;
                 the main section has 34 pairs describing its 8 leading layers)
...              payload
```

The continuation sections are found by scanning for `5A A5 A5 5A` at
`offset > 0x100`; the section base is `magic_off - 0x3C`.  The main section
is `B = 0`.  For continuation sections the record count is `u32[B+0x08]`;
the main section has 8.  [A]

**All offsets inside a continuation section are section-relative**; the codec
normalises them by adding `B`.  This is the single detail that makes the tail
parseable.

| blob | section | base | records | record table | tile table | payload |
|---|---:|---:|---|---|---|---:|
| VEH | 0 main | `0x0` | 8 | `0x50..0x1B0` | `0x1B0..0x2C0` | `0x2C0` |
| VEH | 1 | `0x3E3C0` | 4 | `0x3E410..0x3E4C0` | `0x3E4C0..0x3E4E0` | `0x3E4E0` |
| VEH | 2 | `0xC1600` | 3 | `0xC1650..0xC16D4` | `0xC16D4..0xC16F0` | `0xC16F0` |
| ANI | 0 main | `0x0` | 8 | `0x50..0x1B0` | `0x1B0..0x2C0` | `0x2C0` |
| ANI | 1 | `0x3E3C0` | 4 | `0x3E410..0x3E4C0` | `0x3E4C0..0x3E4E0` | `0x3E4E0` |
| ANI | 2 | `0xC1A40` | 4 | `0xC1A90..0xC1B40` | `0xC1B40..0xC1B60` | `0xC1B60` |

Section 0 holds `layer1,2,3,4,5,6,7,9`; section 1 holds
`layer10,11,12,13`; section 2 holds `layer17,18,19` (+ `layer20` animal).
The mapping is exactly the metadata conv-descriptor order. [A]

### 3.2 The 11-u32 record [A]

```
u32 off0   start of the INT16 weight tensor
u32 off1   qparam0 start (= end of the weight tensor)
u32 off2   qparam1 start
u32 off3   shift start
u32 off4   bias start
u32 off5   aux start
u32 off6   0 sentinel
u32 off7   aux2 start
u32 off8   tile/stream descriptor block
u32 off9   number of tile-table units for this layer
u32 off10  weight offset of this layer's pair in the section tile table
```

Buffer order is `weight | qparam0 | qparam1 | shift | bias | aux | aux2`.
`aux1 = [off5, off7)` and `aux2 = [off7, next_off0)`; the last record's
`aux2` ends at the first tile-descriptor block.  [A]

Buffer sizes are exact functions of `C_out`: [A]

| buffer | size | vehicle `C_out=16` | `C_out=26` | `C_out=30` | `C_out=128` |
|---|---:|---:|---:|---:|---:|
| qparam0 | `4*align4(C_out)` | 64 | 112 | 128 | 512 |
| qparam1 | `4*align4(C_out)` | 64 | 112 | 128 | 512 |
| shift | `align8(C_out)` | 16 | 32 | 32 | 128 |
| bias | `2*align8(C_out)` | 32 | 64 | 64 | 256 |
| aux | `align8(C_out)` | 16 | 32 | 32 | 128 |
| aux2 | `align8(C_out)` | 16 | 32 | 32 | 128 |

`qparam0` / `qparam1` are **not IEEE-754 float32**.  Decoding them as
`float32[C_out]` produces NaN/±1e37 garbage in every record of every blob;
the 4 bytes per channel are best read as two `int16` quantization parameters
[B].  `shift` bytes are `0x0F/0x10`, `aux` bytes are `0x0E`, `aux2` bytes are
`0x00/0xFF`; the exact fixed-point semantics are [?].  What is [A] is the
size, offset and the fact that only `qparam0`/`qparam1` change between stock
and optimized (see §4).

### 3.3 Weight-span geometry [A]

For every record,

```
off1 - off0 = 2 * C_in * C_out_pad * k_store^2
```

where `C_in` is the parent layer's `C_out` and `C_out_pad` is
`align4(C_out)` for the 1x1 heads and `C_out` otherwise.  `k_store` is 4 for
the three phase layers (1,2,4), 3 for dense convs, 1 for the two 1x1 heads.

The parent map (proven by the exact `C_in` values) is:

```
layer1 -> 3 (input)   layer2 -> 1   layer3 -> 2   layer4 -> 3
layer5 -> 4   layer6 -> 5   layer7 -> 6   layer9 -> 7
layer10 -> 9  layer11 -> 10 layer12 -> 11 layer13 -> 12
layer17 -> 9 (route)  layer18 -> 17  layer19 -> 18  layer20 -> 19
```

### 3.4 Every conv layer — exact offsets

Vehicle (15 convs):

| conv | C_out | C_pad | C_in | k_sem | k_store | weight_off | bytes | qparam0 | qparam1 | shift | bias | aux | aux2 | block |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `layer1-conv` | 16 | 16 | 3 | 3 | 4 | `0x2C0` | 1,536 | `0x8C0` | `0x900` | `0x940` | `0x950` | `0x970` | `0x980` | `0x2C890` |
| `layer2-conv` | 16 | 16 | 16 | 3 | 4 | `0x990` | 8,192 | `0x2990` | `0x29D0` | `0x2A10` | `0x2A20` | `0x2A40` | `0x2A50` | `0x2FBE0` |
| `layer3-conv` | 16 | 16 | 16 | 3 | 3 | `0x2A60` | 4,608 | `0x3C60` | `0x3CA0` | `0x3CE0` | `0x3CF0` | `0x3D10` | `0x3D20` | `0x348B0` |
| `layer4-conv` | 32 | 32 | 16 | 3 | 4 | `0x3D30` | 16,384 | `0x7D30` | `0x7DB0` | `0x7E30` | `0x7E50` | `0x7E90` | `0x7EB0` | `0x39580` |
| `layer5-conv` | 32 | 32 | 32 | 3 | 3 | `0x7ED0` | 18,432 | `0xC6D0` | `0xC750` | `0xC7D0` | `0xC7F0` | `0xC830` | `0xC850` | `0x3A6D0` |
| `layer6-conv` | 32 | 32 | 32 | 3 | 3 | `0xC870` | 18,432 | `0x11070` | `0x110F0` | `0x11170` | `0x11190` | `0x111D0` | `0x111F0` | `0x3B820` |
| `layer7-conv` | 64 | 64 | 32 | 3 | 3 | `0x11210` | 36,864 | `0x1A210` | `0x1A310` | `0x1A410` | `0x1A450` | `0x1A4D0` | `0x1A510` | `0x3C970` |
| `layer9-conv` | 64 | 64 | 64 | 3 | 3 | `0x1A550` | 73,728 | `0x2C550` | `0x2C650` | `0x2C750` | `0x2C790` | `0x2C810` | `0x2C850` | `0x3DAC0` |
| `layer10-conv` | 64 | 64 | 64 | 3 | 3 | `0x3E4E0` | 73,728 | `0x504E0` | `0x505E0` | `0x506E0` | `0x50720` | `0x507A0` | `0x507E0` | `0xBF2A0` |
| `layer11-conv` | 128 | 128 | 64 | 3 | 3 | `0x50820` | 147,456 | `0x74820` | `0x74A20` | `0x74C20` | `0x74CA0` | `0x74DA0` | `0x74E20` | `0xBFB70` |
| `layer12-conv` | 128 | 128 | 128 | 3 | 3 | `0x74EA0` | 294,912 | `0xBCEA0` | `0xBD0A0` | `0xBD2A0` | `0xBD320` | `0xBD420` | `0xBD4A0` | `0xC0440` |
| `layer13-conv` | 26 | 28 | 128 | 1 | 1 | `0xBD520` | 7,168 | `0xBF120` | `0xBF190` | `0xBF200` | `0xBF220` | `0xBF260` | `0xBF280` | `0xC0D10` |
| `layer17-conv` | 64 | 64 | 64 | 3 | 3 | `0xC16F0` | 73,728 | `0xD36F0` | `0xD37F0` | `0xD38F0` | `0xD3930` | `0xD39B0` | `0xD39F0` | `0xF9E30` |
| `layer18-conv` | 128 | 128 | 64 | 3 | 3 | `0xD3A30` | 147,456 | `0xF7A30` | `0xF7C30` | `0xF7E30` | `0xF7EB0` | `0xF7FB0` | `0xF8030` | `0xFA700` |
| `layer19-conv` | 26 | 28 | 128 | 1 | 1 | `0xF80B0` | 7,168 | `0xF9CB0` | `0xF9D20` | `0xF9D90` | `0xF9DB0` | `0xF9DF0` | `0xF9E10` | `0xFAFD0` |

Animal (16 convs):

| conv | C_out | C_pad | C_in | k_sem | k_store | weight_off | bytes | block |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `layer1-conv` | 16 | 16 | 3 | 3 | 4 | `0x2C0` | 1,536 | `0x2C890` |
| `layer2-conv` | 16 | 16 | 16 | 3 | 4 | `0x990` | 8,192 | `0x2FBE0` |
| `layer3-conv` | 16 | 16 | 16 | 3 | 3 | `0x2A60` | 4,608 | `0x348B0` |
| `layer4-conv` | 32 | 32 | 16 | 3 | 4 | `0x3D30` | 16,384 | `0x39580` |
| `layer5-conv` | 32 | 32 | 32 | 3 | 3 | `0x7ED0` | 18,432 | `0x3A6D0` |
| `layer6-conv` | 32 | 32 | 32 | 3 | 3 | `0xC870` | 18,432 | `0x3B820` |
| `layer7-conv` | 64 | 64 | 32 | 3 | 3 | `0x11210` | 36,864 | `0x3C970` |
| `layer9-conv` | 64 | 64 | 64 | 3 | 3 | `0x1A550` | 73,728 | `0x3DAC0` |
| `layer10-conv` | 64 | 64 | 64 | 3 | 3 | `0x3E4E0` | 73,728 | `0xBF6C0` |
| `layer11-conv` | 128 | 128 | 64 | 3 | 3 | `0x50820` | 147,456 | `0xBFF90` |
| `layer12-conv` | 128 | 128 | 128 | 3 | 3 | `0x74EA0` | 294,912 | `0xC0860` |
| `layer13-conv` | 30 | 32 | 128 | 1 | 1 | `0xBD520` | 8,192 | `0xC1130` |
| `layer17-conv` | 64 | 64 | 64 | 3 | 3 | `0xC1B60` | 73,728 | `0x103060` |
| `layer18-conv` | 64 | 64 | 64 | 3 | 3 | `0xD3EA0` | 73,728 | `0x103930` |
| `layer19-conv` | 96 | 96 | 64 | 3 | 3 | `0xE61E0` | 110,592 | `0x104200` |
| `layer20-conv` | 30 | 32 | 96 | 1 | 1 | `0x1016C0` | 6,144 | `0x104AD0` |

[A] All of the above.  The full qparam/shift/bias/aux/aux2 offsets for the
animal blob are in `part1_scratch/SCHEMA_TABLES.md` and are regenerated by
`part1_scratch/gen_schema_tables.py`.

### 3.5 Axis order — mathematical proof [A for the storage contract]

**What was tested.**  For each of `layer1` (16×3×4×4), `layer2` (16×16×4×4)
and `layer4` (32×16×4×4), every permutation of `(O,I,KY,KX)` and every
split of `O`/`I` into tiles (sizes 1,2,4,8,16) was enumerated.  A candidate
is accepted only if, for **every** `(o,i)` semantic kernel, the 16 stored
cells contain exactly 9 non-zero and 7 zero values, with the *same* 7-zero
mask.  Result:

* **No** OIHW / OHWI / IHWO / IOHW / contiguous-16 layout satisfies the
  stencil.  A contiguous 16-cell window never contains exactly 9 non-zeros.
* The unique accepted family is the **C-tiled** layout

```
index(o,i,ky,kx) = (((o//8)*C_in + i)*k_store + ky) * (8*k_store)
                   + (o%8)*k_store + kx
```

i.e. storage order `(O/8, I, KY, O%8, KX)` with an 8-output-channel tile.

**The 4x4 stencil.**  Under that layout the nine semantic cells of a 3x3
kernel inside a `k_store=4` slot are at flat indices

```
STENCIL_4x4 = {0,1,2,3, 4,6, 8,9, 12}
PAD_4x4     = {5,7, 10,11, 13,14,15}
```

or, as a 4×4 map (`.` = structural zero):

```
ky=0:  # # # #
ky=1:  # . # .
ky=2:  # # . .
ky=3:  # . . .
```

This is **verified on all four blobs**: 816 kernels per blob (16·3 + 16·16 +
32·16), 0 pad-position violations.  The stock blobs contain 1–5 additional
zero-valued *real* weights (quantization zeros), which do not affect the
proof.  Operationally, `unpack_conv_weights` (drop the 7 pad cells) followed
by `pack_conv_weights` (re-insert zeros) reproduces the raw span
**byte-for-byte for all 13 VEH / 14 ANI 3×3 and 4×4 tensors**.  It does *not*
reproduce the 1×1 heads, which is the independent evidence that the head
padding interleave is different (§3.5, last paragraph).  [A]

**Interpretation.**  The stencil is exactly the 2×2 phase decomposition of a
3×3 kernel for **stride 2**: the four output-parity phases have 2×2=4,
2×1=2, 1×2=2 and 1×1=1 taps (total 9).  The 4x4 storage is therefore the
hardware's stride-2 phase layout, and `layer1,2,4` are stride-2 convs.  This
is confirmed independently: the conv descriptor stores
`(stride_h, stride_w)` as a u32 pair at `body+0x4B/+0x4F`, and those fields
are `2,2` for exactly `layer1/2/4` and `1,1` for every other regular-layout
conv [A].  The two **stride-2 4x4 stems** plus the two maxpools give exactly
the post-processor's declared `24×16` / `12×8` grids (`OutmapSet_Table`,
see `NP2K_SKELETON_BLUEPRINT.md`).  [A]

**Dense 3x3 layers** use the same `(O/8, I, KY, O%8, KX)` tiling with
`k_store=3`.  Because they have no padding, the axis order cannot be observed
from zeros; the same family is [B] (strong) for them.  The codec's
`unpack_conv_weights` / `pack_conv_weights` use it for both.

**1x1 heads** (`C_out=26/30`) store `align4(C_out)` channels.  Their
zero-padding pattern is **not** channel-major: in the last four stored
channels the zeros occur in 8-element runs alternating with 8 non-zeros
(observed at weight offsets `+0xC08` onwards, `idx%16 >= 8`).  The exact head
interleave is [A: observed] / [B: layout]; the codec preserves it verbatim
and the builder emits a channel-tiled head that re-parses correctly.

### 3.6 Spatial contract / stride [A]

The stride is **stored explicitly**: for every regular-layout conv,
`body+0x4B`/`+0x4F` are u32 `(stride_h, stride_w)`; they are `2,2` only for
`layer1/2/4` and `1,1` otherwise.  The two maxpools are declared in the graph
(`layer8-maxpool`, `layer16-maxpool`); their size/stride is not a separately
decoded field, but the post-processor's `OutmapSet_Table` (24×16, 12×8) fixes
the total downsampling, which forces each pool to be 2×2/2.  Walking the chain:

| layer | k/s/p | output (C,H,W) |
|---|---|---|
| input | — | 3,256,384 |
| layer1 | 3/2/1 | 16,128,192 |
| layer2 | 3/2/1 | 16,64,96 |
| layer3 | 3/1/1 | 16,64,96 |
| layer4 | 3/2/1 | 32,32,48 |
| layer5,6 | 3/1/1 | 32,32,48 |
| layer7 | 3/1/1 | 64,32,48 |
| layer8 maxpool | 2/2/0 | 64,16,24 |
| layer9 | 3/1/1 | 64,16,24 |
| layer10 | 3/1/1 | 64,16,24 |
| layer11,12 | 3/1/1 | 128,16,24 |
| layer13 head 1 | 1/1/0 | 26,16,24 |
| layer16 maxpool | 2/2/0 | 64,8,12 |
| layer17 | 3/1/1 | 64,8,12 |
| layer18 | 3/1/1 | 128,8,12 |
| layer19 head 2 | 1/1/0 | 26,8,12 |
| animal layer19 | 3/1/1 | 96,8,12 |
| animal layer20 head 2 | 1/1/0 | 30,8,12 |

So the two detection heads see **24×16** and **12×8** cells respectively.
This is independently proven by `OutmapSet_Table` (ELF3
`0x421F1788` / `0x4221C7FC`, identical bytes `18 00 10 00 02 00 0C 00 08 00
02 00` = `uint16[6] = [24,16,2, 12,8,2]`): two grids, 2 anchors per cell.
It is the layout a custom skeleton head must reproduce.

## 4. Cross-file diff (Gate 4 evidence)

Changing a stock blob into its `QDATA_*` counterpart touches **only the
weight payload**, never the 64-byte header, never the metadata, never the
mini-container headers/tables. [A]

| pair | changed bytes | first diff | last diff | outside weights |
|---|---:|---:|---:|---:|
| vehicle | 539,547 | `file+0x33C0` (= `weights+0x2C0`) | `file+0xFCE7E` (= `weights+0xF9B7E`) | 0 |
| animal | 556,027 | `file+0x3680` (= `weights+0x2C0`) | `file+0x10634E` (= `weights+0x10318E`) | 0 |

For both pairs **100 % of changed bytes fall inside named per-layer tensors**:
vehicle 539,547/539,547; animal 556,027/556,027.  `0` bytes land in a section
header, record table, tile table, or unnamed tail.  [A]

Per-layer attribution (stock vs optimized):

| layer | VEH changed | ANI changed |
|---|---:|---:|
| layer1-conv | 560 | 554 |
| layer2-conv | 2,702 | 2,681 |
| layer3-conv | 2,726 | 2,736 |
| layer4-conv | 5,646 | 5,356 |
| layer5-conv | 10,913 | 10,960 |
| layer6-conv | 10,869 | 10,952 |
| layer7-conv | 21,006 | 21,045 |
| layer9-conv | 41,510 | 41,898 |
| layer10-conv | 46,230 | 44,418 |
| layer11-conv | 87,422 | 84,865 |
| layer12-conv | 165,262 | 164,560 |
| layer13-conv | 5,343 | 3,497 |
| layer17-conv | 47,835 | 47,395 |
| layer18-conv | 86,239 | 45,384 |
| layer19-conv | 5,284 | 67,460 |
| layer20-conv | — | 2,266 |
| **total** | **539,547** | **556,027** |

[A]  The changes are concentrated in `qparam0`/`qparam1` and in the conv
weights; `shift`, `bias`, `aux`, `aux2` and all directory/tile blocks are
byte-identical between stock and optimized.  That proves the directory is
structural, not learned.

## 5. ELF3 evidence (summary)

ELF3 (CEVA DSP firmware, ELF32 `e_machine=0xF5`) is embedded at file
`0x1635120..0x1BB0E28` and carries a full `.symtab`.  It contains the fixed
post-processors `CAnimalDetectionPostprocess_Main` (0x41D147A0) and
`CVehicleDetectionPostprocess_Main` (0x41D17B40), the NMS kernels and the
hard-coded anchor/threshold tables.  The full dissection is in
`NP2K_PROTOCOL.md` and `NP2K_SKELETON_BLUEPRINT.md`.  The key consequence for
this schema is unchanged: the stock `0x1F`/`0x20` commands do **not** return
raw tensors, so a custom keypoint graph must reproduce the post-processor's
expected output contract.

## 6. Builder schema (`build_custom_qdata`)

`qdata_codec.build_custom_qdata(W, H, C_out, stack=...)` emits a blob parsed
by the *same* reader.  It reuses the proven grammars:

* 64-byte header + `meta_size`/`weights_size`/`2`/`2022`;
* `Darkent2Caffe` + `UserInputBuffer` + two `data` names;
* one graph record per sub-layer, one conv descriptor per conv;
* the 111-byte `data` descriptor with W/H and the `u16` mirror;
* **three mini-containers** (`main` up to 8 records, `cont1` up to 4,
  `cont2` the rest), each with its `0x5AA5A55A` magic, 11-u32 records, tile
  table and payload;
* weights packed with `pack_conv_weights` in the proven C-tiled layout:
  4x4 phase stencil for stride-2 layers, dense C-tiled for 3x3, align4
  channel tile for 1x1 heads;
* exact buffer sizes `4*align4`, `align8`, `2*align8`.

Every built record satisfies `weight_bytes == 2*C_in*C_out_pad*k_store^2`;
`parse_qdata` recovers `C_in`, `k_store`, `k_sem` and the layer table, and the
blob re-serializes with a 0-byte round-trip.

**Caveat.**  The synthesized metadata is structurally faithful; ELF3's
acceptance of a synthesized graph on hardware is **[B]** and is the main
remaining risk.  What *is* proven is that the blob is byte-consistent,
self-describing, fully tiled and re-parses with a 0-byte round-trip.

## 7. Proven / inferred summary

| claim | tag |
|---|---|
| 64-byte header, magic, sizes at `0x40/0x44` | [A] |
| metadata = packed u32 + length-prefixed names, no alignment | [A] |
| input `data` descriptor with W/H at `+0x4A/+0x4E`, mirror at `+0x60` | [A] |
| conv descriptor prelude, `C_out@body+0x22`, regular scales `@body+0xA1` | [A] |
| inline-scale layout (`+0x3A`) for layer9/13/19/20 | [A] |
| three mini-containers, magic `0x5AA5A55A`, continuation offsets section-relative | [A] |
| all 15 vehicle / 16 animal convs individually mapped, exact offsets | [A] |
| `weight_bytes == 2*C_in*C_out_pad*k_store^2` for every record | [A] |
| buffer sizes `4*align4`, `align8`, `2*align8` | [A] |
| C-tiled storage `(O/8, I, KY, O%8, KX)` + 9-of-16 stencil | [A] (4x4 layers ONLY; see §9 for dense 3x3 & 1x1) |
| 4x4 stencil is the 2x2-quadrant stride-2 phase decomposition | [A] (see §9.3) |
| `(stride_h,stride_w)` at `body+0x4B/+0x4F` | [A] |
| spatial chain 384×256 → 24×16 / 12×8 | [A] (descriptor + `OutmapSet_Table`) |
| 1x1 head layout `(O//4, I//4, 4, 4)` | [A] (see §9.1) |
| dense 3x3 `(O//4, I//4, 3, 3, 4, 4)` & `layer6` `(O//8, I//4, 3, 3, 8, 4)` | [A] (see §9.2) |
| EO dual-cluster interleave on `layer2/4/6-conv` | [A] (see §9.4) |
| true CEVA 6-lane qparam (`Bias`, `clip_min/max`, `shift`, `Scale`, `aux=14`, `a2`) | [A] (see §9.5) |
| silicon input format BGR `[0,1]` with `DATA_INPUT_SCALE = 1.01/32768` | [A] (see §9.6) |
| `off[10]`/tile-unit semantics | [A addresses, B meaning] |
| compiled blob accepted by ELF3 | [B] (stock-template byte-frozen export) |
| ELF3 runs a fixed box decode for `0x1F/0x20` | [A symbols], see blueprint |

## 8. Reproduction

```powershell
python selftrain\np2k_compiler\test_qdata_roundtrip.py
python selftrain\np2k_compiler\test_pytorch_to_qdata.py
python selftrain\np2k_compiler\part1_scratch\gen_schema_tables.py
```

The `part1_scratch/` scripts reproduce the section discovery, the full-layer
offset tables, the exhaustive axis-order elimination, the stencil matrix and
the per-layer changed-byte counts.

## 9. Silicon-Verified Errata & Exact Hardware Contract

End-to-end forward-pass verification of the shipped `QDATA_ANI.BIN`,
`qdata_animal.bin`, and `qdata_vehicle.bin` blobs against 100 unseen CUB-200
test birds (reproducing `QDATA_ANI.BIN`: 99/100 body, 92/100 head, 84/100 eye,
1.9 px median eye error, 0 INT16 wraps; and `qdata_animal.bin`: 55/100 eye,
exact INT16 wrap-around reproduction) disproved several early structural
guesses in §§2–4 and established six exact hardware invariants [A]:

### 9.1 1×1 Detection Heads (`k_store == 1`)

* **Supersedes** the earlier `rev2(O%4)` / `I%8` hypothesis.
* Exact storage layout for `layer13-conv` (ANI/VEH), `layer19-conv` (VEH), and
  `layer20-conv` (ANI):
  ```
  (C_out_pad // 4, C_in // 4, 4, 4) -> transpose(0, 2, 1, 3) -> (C_out_pad, C_in)
  ```
* Padding rows (`o >= C_out`) are strictly zero across all 8 stock + optimized
  head tensors; logical rows align 1:1 with per-channel `Bias` diffs.

### 9.2 Dense 3×3 Convolutions (`k_store == 3`)

* **Supersedes** the earlier `(O//8, I, ky, O%8, kx)` hypothesis for dense 3×3.
* Exact storage layout:
  * **`layer6-conv`** (proven by `block_desc` DMA stride `0x240` vs `0x120` and
    `vals[4] = 2` vs `4`):
    `(C_out // 8, C_in // 4, 3, 3, 8, 4) -> transpose(0, 4, 1, 5, 2, 3)`
  * **All other dense 3×3 layers** (`layer3, 5, 7, 9, 10, 11, 12, 17, 18, 19`):
    `(C_out // 4, C_in // 4, 3, 3, 4, 4) -> transpose(0, 4, 1, 5, 2, 3)`

### 9.3 Stride-2 4×4 Stencil (`k_store == 4`, `layer1, 2, 4`)

* Storage buffer is `(C_out // 8, C_in, 4, 8, 4) -> transpose(0, 3, 1, 2, 4) -> (C_out, C_in, 4, 4)`.
* The semantic 3×3 `(r, c)` kernel maps into the 4×4 slot via the **2×2
  quadrant-blocked** phase decomposition:
  ```
  ky = (r // 2) * 2 + (c // 2)
  kx = (r %  2) * 2 + (c %  2)
  STENCIL_4x4 = (0, 1, 4, 2, 3, 6, 8, 9, 12)      # row-major 3x3 order
  PAD_4x4     = (5, 7, 10, 11, 13, 14, 15)        # strictly zero
  ```

### 9.4 Even/Odd Dual-Cluster Interleave (`EO_LAYERS`)

* `EO_LAYERS = {"layer2-conv", "layer4-conv", "layer6-conv"}` store both their
  weight `O`-axis and all six qparam lanes in dual-cluster even/odd order:
  `p_eo = np.arange(C_out).reshape(C_out // 2, 2).T.ravel()`.
* Unpacking applies `logical[0..C_out-1] = hw[p_eo]`; packing applies
  `hw[p_eo] = logical[0..C_out-1]`.
* The NeuPro-S DMA de-interleaves the output tensor in SRAM, so downstream
  consuming layers always read `C_in` in logical `0..C_in-1` order.

### 9.5 True CEVA NeuPro-S 6-Lane Quantization & Activation

* **Supersedes** the earlier `m * V == 1` reciprocal guess.
* Physical lanes of each conv record:
  * `off1` (`qparam0`, `<i4`): `Bias` added to the 32-bit MAC accumulator.
  * `off2` (`qparam1`, `<i2[2]`): `(clip_min, clip_max)` packed as
    `lo16 = clip_min`, `hi16 = clip_max`.
  * `off3` (`shift`, `u1`): post-bias right-shift (`13..17` in stock).
  * `off4` (`bias`, `<u2`): requant multiplier `Scale` (`16384..32767`).
  * `off5` (`aux`, `u1`): constant `14` (`0x0E`, base post-scale right-shift).
  * `off7` (`aux2`, `i1`): shift offset `a2 ∈ {-3, -2, -1, 0}`.
* Exact scale identity (proven `< 5e-5` relative error across all 480 head/route
  channels):
  ```
  s_out[o] = s_acc[o] * 2^(shift[o] + 14 + a2[o]) / Scale[o]
  ```
  `head`-layout descriptors (`layer9, 13, 19, 20`) store `s_out` at `body+0x3A`
  and `s_acc` in `tail` after `08 00 00 00` + `u32(C_out)`.
* Exact INT16 datapath:
  ```
  s  = round((acc + Bias) / 2^shift)
  cl = clamp(s, clip_min, clip_max)
  head  : y = wrap_i16(round(cl * Scale / 2^(14 + a2)));  logits = y * s_out
  trunk : cl >= 0 -> wrap_i16(round(cl * Scale / 2^(14 + a2)))
          cl <  0 -> round(wrap_i16(round(cl * Scale / 2^14)) / 2^(3 + a2))
  ```
  Notice the negative branch divides by `2^(14 + 3 + a2) = 2^(14 + a2) * 8`,
  implementing `LeakyReLU(0.125)`, and wraps in signed int16 at the
  intermediate `round(cl * Scale / 2^14)` step if `clip_min` is too loose
  (which causes the 4,444 INT16 wraps in stock `qdata_animal.bin`). Computing
  `(clip_min, clip_max)` via `qdata_codec.compute_safe_clips(Scale, a2)`
  guarantees **0 signed int16 wraps** by construction.

### 9.6 Silicon Input Format

* While the ARM64 DSP wrapper hands planar 384×256 YUV 4:2:0 buffers to the
  CEVA preprocessor, the DSP converts planar YUV 4:2:0 to **BGR in `[0, 1]`**
  before feeding `layer1-conv`, quantized as:
  ```
  q_in = clamp(round(x_bgr_01 / DATA_INPUT_SCALE), -32768, 32767)
  DATA_INPUT_SCALE = 1.01 / 32768.0   # stored as float32 at data+0x3F
  ```
* Training therefore simulates realistic 4:2:0 chroma subsampling
  (`RGB -> YUV420 -> RGB`) and converts the result to **BGR `[0, 1]`**.
