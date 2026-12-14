# Nikon Z8 C 3.11 - Native 60 Hz Subject Detector/Tracker Tier-3 Audit

**Target image:** `/tmp/eg311.bin` (WSL `z8build`), 81,807,711 bytes  
**SHA-256:** `f85e0138e2f5e660ece8560de62e0d12cb795e0e14983e50f20b61dce906c46c`  
**Load base:** `0x40160000` (flat mapping `VA = file_offset + 0x40160000`)  
**Method:** `aarch64-linux-gnu-objdump -D -b binary -m aarch64 --adjust-vma=0x40160000`; Python/capstone immediate and BL scans. Every VA below was read from that image, not inferred from comments.

---

## 0. TL;DR

1. **`0x40FE9E10` is not a function entry.** It is an internal label in the frame handoff function that starts at **`0x40FE9D3C`**. The function returns at `0x40FE9F3C`.
2. `frame_ctx+0x2730..0x2734` is **not a skip input in practice**. The handoff overwrites each byte with `done_flags[i] && !skip_flags[i]`, and in doing so also clears `skip_flags[i]`. No writer of `+0x2730/+0x2734` exists anywhere in the audited pipeline closure; on entry they are zero, so **`active_flags == done_flags`** in C 3.11.
3. On `odd60` (`ctx_mask & 0x02 == 0`) the orchestrator never calls `0x40FE6B04`, so `done_flags[0]` stays 0 and `active_flags[0]` becomes 0. The injector's forced `done_flags[0]=1` is the only thing that changes this, and only when `ipu_sched==0`.
4. **The Stage-3 eye gate is a minimum-score test, not a capacity test.** `0x4100B004` does `cmp w8,w9; b.lt 0x4100B140` (`0x4100B03C/0x4100B040`), i.e. it returns when `entry0+0x14 < bkt+0x144`. The injector writes score `920` and field `500`; `920 >= 500`, so the eye **proceeds**. There is no hidden face-crop index, `entry+0x10`, or `frame_ctx` field that drops it. The only ways this gate rejects an injected eye are (a) `+0x144` raised above 920, or (b) no `state==2` track for `0x40FECE00`. **But the eye center is used:** `bkt+0x00/+0x04/+0x14` are copied to the eye object at `+0xD0/+0xD2/+0xD8`, so a fabricated center can shift the AF box; width/height are not read.
5. `0x40FF8B4C`, `0x41010E80` are **output/diagnostic shims**, not the associator. The real association is in `0x40FEEDF4` (bucket-candidate builder `0x40FF0250..0x40FF0570`) plus `0x40FF8B68` (subject update, NCC template match, motion prediction).
6. We found no fixed N-frame occlusion-coast counter in the named tracker functions. Within them, persistence is a state machine keyed by `track+0x34`, `track+0x54`, `track+0x38`, plus per-class presence bytes at `track+0x00..0x09`. The exact H20 expiry frame count remains an open runtime question.

---

## 1. Handoff `0x40FE9D3C` / `0x40FE9E10`

### 1.1 Register roles

| Register | Meaning | Proof |
|---|---|---|
| `x19` | `frame_ctx` | `0x40FE9D48: aa0003f3 mov x19,x0`; `0x40FE9E14: 8b080268 add x8,x19,x8` with `w8=0x2730` |
| `x21` | `frame_ctx+0x26D8` | `0x40FE9DE8: 5284da0a mov w10,#0x26d8`; `0x40FE9DF0: 8b0a0275 add x21,x19,x10` |
| `x20` | `frame_ctx+0x2810` | `0x40FE9DB8: 52850208 mov w8,#0x2810`; `0x40FE9DBC: 8b080274 add x20,x19,x8` |
| `x27` (orchestrator) | `frame_ctx+0x26D0` | `0x40FEA00C: 5284da08 mov w8,#0x26d0`; `0x40FEA010: 8b08027b add x27,x19,x8` |

### 1.2 Per-frame initialization of `+0x2738..+0x2773`

`0x40FE9DF4..0x40FE9E08`:

```
40fe9df4  5284e70a  mov  w10,#0x2738
40fe9df8  aa1f03e8  mov  x8,xzr
40fe9dfc  8b0a026a  add  x10,x19,x10
40fe9e00  b8286949  str  w9,[x10,x8]     ; w9 = [x19] (frame serial)
40fe9e04  91001108  add  x8,x8,#4
40fe9e08  f100f11f  cmp  x8,#0x3c
40fe9e0c  54ffffa1  b.ne 0x40fe9e00
```

`w9` was loaded at **`0x40FE9DEC: b9400269 ldr w9,[x19]`**. Therefore the 15 dwords at `frame_ctx+0x2738..0x2773` are filled with the frame serial `*(u32*)frame_ctx`. `0x40FF8A48` later consumes `[0x2738]` as the output frame number:

```
40ff8aa0  b940626c  ldr  w12,[x19,#96]   ; +0x2738 frame serial
40ff8ab0  b902956c  str  w12,[x11,#660]  ; out+0x294 = frame serial
```

The injector does not touch this block.

### 1.3 `done_flags` (`+0x26D0..+0x26D4`)

The only native writer is the frame orchestrator **`0x40FE9F8C`** (the injector additionally forces `done[0]`/`done[4]` from outside):

| Flag | Store | Stage that ran |
|---|---|---|
| `done[0]` | `0x40FEA150: 39000376 strb w22,[x27]` | `0x40FE6B04` H1 person detector (call `0x40FEA148`) |
| `done[1]` | `0x40FEA134: 39000776 strb w22,[x27,#1]` | `0x40FE73C0` (call `0x40FEA130`) |
| `done[2]` | `0x40FEA22C: 39000b76 strb w22,[x27,#2]` | H2 `0x40FE76A8` (call `0x40FEA228`) |
| `done[3]` | `0x40FEA218: 39000f76 strb w22,[x27,#3]` | `0x40FE7E68` (call `0x40FEA210`), also `0x40FEA27C` |
| `done[4]` | `0x40FEA108: 39000116 strb w22,[x8]` where `x8=frame_ctx+0x26D4` (`0x40FEA060..0x40FEA068`) | Stage 2 `0x40FE7128` (call `0x40FEA0F4`) |

`w22` is permanently 1 (`0x40FEA004: 320003f6 orr w22,wzr,#1`).

### 1.4 `skip_flags`/`active_flags` (`+0x2730..+0x2734`)

Exact loop at `0x40FE9E10..0x40FE9E40`:

```
40fe9e10  5284e608  mov  w8,#0x2730
40fe9e14  8b080268  add  x8,x19,x8
40fe9e18  528000a9  mov  w9,#5
40fe9e1c  3940010a  ldrb w10,[x8]
40fe9e20  3400006a  cbz  w10,0x40fe9e2c
40fe9e24  2a1f03ea  mov  w10,wzr          ; skip != 0 -> active = 0
40fe9e28  14000004  b    0x40fe9e38
40fe9e2c  385a010a  ldurb w10,[x8,#-96]  ; done_flags[i]
40fe9e30  7100015f  cmp  w10,#0
40fe9e34  1a9f07ea  cset w10,ne
40fe9e38  f1000529  subs x9,x9,#1
40fe9e3c  3800150a  strb w10,[x8],#1      ; active[i] = result, clears old byte
40fe9e40  54fffee1  b.ne 0x40fe9e1c
```

So:

```
active[i] = (skip[i] == 0) ? (done[i] != 0) : 0
```

and `skip[i]` is destroyed (overwritten by `active[i]`). This is a one-shot mask, not a persistent per-frame skip array.

**Can anything set `+0x2730/+0x2734` before `0x40FE9E10`?**  
Not in the audited closure. The handoff function body `0x40FE9D3C..0x40FE9E10` contains no write to `+0x2730`; H1 `0x40FE6B04`, H2 `0x40FE76A8`, Stage 2 `0x40FE7128`, detector `0x40FEEDF4`, Stage 3 `0x40FF8A48`, and the export shims contain none either. A full-image MOVZ scan for `0x2730` resolves every hit outside `0x40FE9E10` to an unrelated absolute base (e.g. `0x440E2730` at `0x40782B04`, `0xA037D2730` at `0x40DEF6BC`, `0xA02A12730` at `0x4109E59C`, `0xA03472730` at `0x40D721C4`/`0x40D73620`). The only byte-level writer of the field in this closure is `0x40FE9E3C`. Therefore in C 3.11 `skip` is dead state and `active == done` on entry. An out-of-closure producer that computes `frame_ctx+0x2730` without a directly visible constant cannot be ruled out from static xrefs alone; if one exists, the handoff consumes and clears it every frame.

### 1.5 Normal IPU-700 frame vs `odd60`

The orchestrator builds its requested-stage mask from **`frame_ctx+0x28` (`ctx_mask`)**:

```
40fe9fac  b9402a68  ldr  w8,[x19,#40]    ; ctx_mask
40fe9fb4  370800e8  tbnz w8,#1,0x40fe9fd0 ; bit1 -> w9=2
...
40fe9fd0  321f03e9  orr  w9,wzr,#2
```

Then:

```
40fea0dc  b9406fe8  ldr  w8,[sp,#108]    ; scheduler result
40fea0e0  0a150117  and  w23,w8,w21
40fea0e4  37080317  tbnz w23,#1,0x40fea144 ; H1 0x40FE6B04
```

- **Normal IPU frame** (`ctx_mask & 0x02 != 0`): `w23.bit1=1`  -> `0x40FE6B04` runs  -> `done[0]=1` at `0x40FEA150`  -> handoff `active[0]=1`.
- **`odd60`** (`ctx_mask & 0x02 == 0`): `w23.bit1=0`  -> H1 is skipped  -> `done[0]` remains 0  -> handoff `active[0]=0`.
- `done[4]` is independent: it is set only when the scheduler mask bit 2 is set and `0x40FE7128` runs (`0x40FEA0EC..0x40FEA108`).

**Important:** `0x40FE9E10` itself does not branch on `active[0]`. It immediately consumes only `active[4]`:

```
40fe9e44  394172a8  ldrb w8,[x21,#92]   ; x21=frame_ctx+0x26D8 -> +0x5C = active[4]
40fe9e48  34000068  cbz  w8,0x40fe9e54
40fe9e4c  aa1503e0  mov  x0,x21
40fe9e50  94003afe  bl   0x40ff8a48
```

`active[0]` is exported for downstream AF/UI consumers outside this function; the injector's `done[0]=1` makes that export read 1.

**Q1 answer:**

- `done[0..4]` are set only by the orchestrator after the corresponding stage call (`0x40FEA150`, `0x40FEA134`, `0x40FEA22C`, `0x40FEA218/0x40FEA27C`, `0x40FEA108`).
- `+0x2738..+0x2773` is a 15-dword copy of `*(u32*)frame_ctx` (`0x40FE9DFC..0x40FE9E08`), i.e. the frame serial, not a flag array.
- Normal IPU frame: `ctx_mask.bit1=1`  -> H1 runs  -> `done[0]=1`  -> `active[0]=1`.
- `odd60` (`ctx_mask.bit1=0`): H1 is skipped  -> `done[0]=0`  -> `active[0]=0`.
- `skip[0..4]` are not set anywhere in the audited closure; the handoff's `strb w10,[x8],#1` at `0x40FE9E3C` both computes `active` and clears the old bytes. Nothing in the closure sets `+0x2730/+0x2734` non-zero before `0x40FE9E10`.

---

## 2. Bucket filtering, NMS, and eye association

### 2.1 Bucket memory layout (verified)

`buckets_base = frame_ctx+0x60`, stride **`0x148`**, entry stride **`0x20`**, raw count at **`+0x140`**, and a per-class field at **`+0x144`** (written by H1/H2 as a class limit; read by Stage 3 as a **minimum score threshold**).

Proof of base: Stage 2 receives `frame_ctx+0x28F8`; `0x40FE7168: f9402a6c ldr x12,[x19,#80]` loads `[frame_ctx+0x2948]`, which the orchestrator set to `frame_ctx+0x580` at `0x40FEA038: 91160268 add x8,x19,#0x580` / `0x40FEA1AC: f914aa6a str x10,[x19,#10568]`. `0x580 = 0x60 + 4*0x148`, i.e. bucket 4. Stage 3 likewise uses `x24+0x520` and `x24+0x668` (`0x40FF8AD8`, `0x40FF8B0C`), the bucket-4/5 offsets from `frame_ctx+0x60`.

H2 confirms the count/entry convention:

```
40fe772c  f940226b  ldr  x11,[x19,#64]    ; buckets base
40fe7730  9bbb2d2a  umaddl x10,w9,w27,x11 ; w27=0x148
40fe7734  b981414c  ldrsw x12,[x10,#320]  ; +0x140 count
40fe7738  7100259f  cmp  w12,#9
40fe773c  540007ec  b.gt skip              ; native accepts 0..9, then appends -> max 10
40fe7744  8b0c1541  add  x1,x10,x12,lsl#5 ; entry = base + count*0x20
```

**Who writes which bucket.** H1 `0x40FE6B04` maps model classes 0/1/2 through table **`0x44005020` = {1,0,2}** (`0x40FE6B78: b8697b0a ldr w10,[x24,x9,lsl#2]`; `0x40FE6B7C: 9bb93149 umaddl x9,w10,w25,x12`) and appends to buckets 1/0/2, writing `entry+0x18 = bucket index`, `entry+0x1C = class` at `0x40FE6C38: 2903218a stp w10,w8,[x12,#24]`. H2 `0x40FE76A8` maps ten classes through **`0x44005030` = {7,6,11,10,11,10,7,6,11,10}** (`0x40FE7728: b8687b49 ldr w9,[x26,x8,lsl#2]`) and therefore writes only buckets **6/7/10/11**. It never touches buckets 0/1/2/4/5. Stage 2 `0x40FE7128` writes buckets 4/5. Thus the injector's 0/1/2/4/5 entries are not overwritten by H2; they are consumed later by the detector and Stage 3.

### 2.2 Exact pass requirements for Buckets 0/1/2/4/5

The detector's candidate builder is `0x40FF01F8..0x40FF03DC`. For bucket index `w28` it reads the count and iterates entries:

| Check | Instruction | Requirement |
|---|---|---|
| count > 0 | `0x40FF0204: b9414148 ldr w8,[x10,#320]`; `0x40FF0208: 7100051f cmp w8,#1`; `0x40FF020C: 54000e8b b.lt` | `bkt+0x140 >= 1` |
| entry stride | `0x40FF03D0: 91008210 add x16,x16,#0x20` | 0x20 |
| `bkt_idx` match | `0x40FF0250: 785fc212 ldur w18,[x16,#-4]` (=entry+0x18); `0x40FF0254: 6b1c025f cmp w18,w28`; `0x40FF0258: 54000b81 b.ne` | **entry+0x18 must equal the bucket index** |
| `raw_cls` | `0x40FF0264: b9400212 ldr w18,[x16]` (=entry+0x1C) | indexes the threshold table |
| score | `0x40FF0348: b85f8212 ldur w18,[x16,#-8]` (=entry+0x14) | score used for threshold |
| min width | `0x40FF0354: b85ec201 ldur w1,[x16,#-20]` (=entry+8); `0x40FF0358: 6b05003f cmp w1,w5`; `0x40FF035C: 540000ea b.ge` | width >= `w5` for buckets 0/1/2 |
| min height | `0x40FF0368: b85f0200 ldur w0,[x16,#-16]` (=entry+0xC); `0x40FF036C: 6b05001f cmp w0,w5` | height >= `w5` for buckets 0/1/2 |
| eye exemption | `0x40FF034C: 710011ff cmp w15,#4` (`w15 = w28 & ~1`); `0x40FF0350: 54000140 b.eq 0x40FF0378` | buckets 4/5 skip the min-size checks |
| score threshold | `0x40FF0378: 6b00025f cmp w18,w0`; `0x40FF037C: 5400026b b.lt 0x40FF03C8` | score >= per-class threshold |

`w5` is loaded from table **`0x440059BC`**:

```
0x440059BC: 8, 8, 8, 0, 0, 0, 8, 8, 8, 8, 1, 1, ...
```

so min_size is **8** for buckets 0/1/2 and **0** for 4/5 (and eyes bypass the check anyway).

The threshold is two-level: `row = *(u32*)(0x44005F38 + bucket*4)`, then `threshold = *(u32*)(0x44005A88 + row*0xF0 + raw_cls*4)`.

`0x44005F38`: `0,0,0,0,4,4,2,2,3,3,2,2,...`  -> buckets 0/1/2 use row 0, buckets 4/5 use row 4.

| Bucket | raw_cls written by injector | Row base | Threshold |
|---|---|---|---|
| 0 Face | 1 | `0x44005A88` row 0 | `0x44005A8C = 600` |
| 1 Body | 0 | `0x44005A88` row 0 | `0x44005A88 = 300` |
| 2 Head | 2 | `0x44005A88` row 0 | `0x44005A90 = 600` |
| 4 LEye | 0 | `0x44005E48` row 4 | `0x44005E48 = 300` |
| 5 REye | 1 | `0x44005E48` row 4 | `0x44005E4C = 600` |

The injector's scores are 920/900/940 for people and 920 for eyes, so **all five injected buckets pass the detector's score threshold**. Widths/heights for people are clamped to >=12, passing min_size 8. Minor nuance: when `x12 == x8` the `+0x14` load at `0x40FF0348` is skipped and the score defaults to **1001** (`0x40FF033C`), which also passes every threshold.

### 2.3 NMS / cross-class association

After candidate extraction, `0x40FF0428..0x40FF0570` performs pairwise suppression/association:

- `0x40FF049C: b9400308 ldr w8,[x24]` (candidate+0x18) vs `0x40FF04A0: b9401ba9 ldr w9,[x29,#24]` (other candidate+0x18); `0x40FF04A8` skips if `bkt_idx` differs. This pass is **same-bucket only**.
- `0x40FF04EC: 94002fe3 bl 0x40FFC478` computes rectangle metrics: `[out+0] = inter*1024/min_area`, `[out+4] = inter*1024/max_area` (IoU*1024), `[out+8] = max_area*1024/min_area`, `[out+0xC] = inter_area` (`0x40FFC4E8..0x40FFC524`).
- `0x40FF04F0..0x40FF0510` reads `[sp+872] = [out+0]` (intersection / smaller-box area, Q10) and compares it against table **`0x44005F74`** (`512,512,512,0,0,0,512,...`), i.e. **>= 0.5 of the smaller box must overlap** for the entries that select 512. This is a containment ratio, not IoU.
- Accepted matches are written to the second-stage list at `out+0x5CF8/+0x5CFC/+0x5D00/+0x5D08` (`0x40FF0524..0x40FF0540`).

The **Face/Head-to-Eye association is not geometric in `0x40FF8A48`**. Instead:

```
40ff8a64  97ffd0e7  bl   0x40FECE00   ; return state==2 track entry (26 x 0x50 array)
40ff8a70  39800288  ldrsb x8,[x20]    ; track index
40ff8a88  9b095d16  madd x22,x8,x9,x23 ; out object = [frame_ctx+0x26E0] + idx*0x2E0
```

`0x40FECE00` scans 26 entries of stride `0x50` and returns the first with `[x+0x54]==2` and `[x+0x34]==2` (`0x40FECE08..0x40FECE38`). The eye is attached to **that selected Subject ID**, not to a nearby face box. `0x4100B004` reads the bucket only for entry 0:

```
4100b0b0  29403309  ldp  w9,w12,[x24]    ; eye x, y
4100b0b8  b940170b  ldr  w11,[x24,#20]   ; eye score
4100b0c0  7901a109  strh w9,[x8,#208]    ; eye object +0xD0 = x
4100b0c8  7901a50c  strh w12,[x8,#210]   ; eye object +0xD2 = y
4100b0d0  7901b10b  strh w11,[x8,#216]   ; eye object +0xD8 = score
```

It does **not** read `bkt+0x08`/`+0x0C` (width/height), and it does not iterate `bkt+0x140` entries. So an injected eye's **center and score** can move the AF box, but its width/height cannot. `entry+0x10` is also unread.

### 2.4 The exact Stage-3 gate and the hidden field

`0x4100B004` entry:

```
4100b024  b9401708  ldr  w8,[x24,#20]    ; x24 = bkt, +0x14 = entry0 score
4100b02c  79428b09  ldrh w9,[x24,#324]   ; +0x144 = minimum-score field
4100b03c  6b09011f  cmp  w8,w9
4100b040  5400080b  b.lt 0x4100b140     ; if score < field -> return (drop)
```

Call sites in `0x40FF8A48`:

```
40ff8acc  52856408  mov  w8,#0x2b20
40ff8ad4  72a00028  movk w8,#0x1,lsl#16 ; w8=0x12B20
40ff8ad8  8b0802e2  add  x2,x23,x8
40ff8adc  91148303  add  x3,x24,#0x520 ; bucket 4
...
40ff8b00  528ebd08  mov  w8,#0x75e8
40ff8b08  72a00028  movk w8,#0x1,lsl#16 ; w8=0x175E8
40ff8b0c  8b0802e2  add  x2,x23,x8
40ff8b28  9119a303  add  x3,x24,#0x668 ; bucket 5
```

`x24 = [frame_ctx+0x2720]` (`0x40FF8A60: f9402678 ldr x24,[x19,#72]`); the stride between `+0x520` and `+0x668` is `0x148`, and the gate reads counts at `x24+0x660`/`x24+0x7A8` (`0x40FF8AC0`, `0x40FF8AF4`), i.e. `bkt+0x140` for buckets 4/5. The only mapping consistent with native Stage 2 (`bucket4 = frame_ctx+0x580`) is **`x24 == frame_ctx+0x60`**, so `x3` is exactly the bucket the injector wrote. The injector should still verify this pointer at runtime (B2).

**The hidden field is `bkt+0x144`, compared against `entry0+0x14` (score).**  
The branch is `b.lt` (signed lower-than), so the semantics are:

```
if (entry0_score < bkt_threshold) return;   // reject low-confidence eye
```

For an injected eye:

- `np2k_bkt_append(..., score=920, is_eye=1)` writes `entry+0x14 = 920` (line 463) and `bkt+0x144 = 500` (line 467).
- At runtime `0x4100B024` reads `920`, `0x4100B02C` reads `500`, `0x4100B03C` compares, `0x4100B040` is **not taken** (920 >= 500), and the eye proceeds to `0x4100B044`.
- Therefore the injector's 500 is a safe minimum threshold for a 920 score. **Do not raise it above 920** (e.g. `0x7FFF` would make every eye fail).
- The only ways this gate rejects an injected eye are: `bkt+0x144 > 920`, `bkt+0x140 == 0` (the caller gate at `0x40FF8AC0`), or no `state==2` track from `0x40FECE00`.

`entry+0x10` is **not read** anywhere in `0x40FF0250..0x40FF03DC` or `0x4100B004`; setting it to 0 is harmless but it is not a Subject ID. The native Subject ID is `*(u32*)(frame_ctx+0x2748)`: `0x40FF8AD0: b9407264 ldr w4,[x19,#112]`, stored to `out+0x29C` (`0x4100B108: b9029d15 str w21,[x8,#668]`) and `out+0x2A4` (`0x4100B10C: b902a515 str w21,[x8,#676]`).

**Q2 answer (association / AF shift):**

1. To pass the eye gate: `bkt+0x140 >= 1` (`0x40FF8AC0`), `[frame_ctx+0x2720] == frame_ctx+0x60`, `entry0+0x14 >= bkt+0x144` (`0x4100B03C`), and a track with `[+0x54]==2` / `[+0x34]==2` from `0x40FECE00` (`0x40FF8A64..0x40FF8A74`).
2. No face-crop index, no `entry+0x10`, and no eye width/height gate exists. The only score/identity fields that matter are `entry+0x14` (score), `bkt+0x144` (min score), and `frame_ctx+0x2748` (native Subject ID).
3. AF shift is real but comes from the **center**, not the size: `bkt+0x00/+0x04/+0x14` are copied to the eye object at `+0xD0/+0xD2/+0xD8` (`0x4100B0B0..0x4100B0D0`). `bkt+0x08/+0x0C` (width/height) are not read. The pose guard only writes `out+0x290` and does not affect association.

### 2.5 Pose guard

`0x40FF8A78..0x40FF8ABC` uses `frame_ctx+0x2784` and `+0x2788`, **not** `+0x2780`:

```
40ff8a7c  b940ae6a  ldr  w10,[x19,#172]  ; +0x2784
40ff8a80  7941626b  ldrh w11,[x19,#176]  ; +0x2788
40ff8a8c  6b0b015f  cmp  w10,w11
40ff8a90  5400006a  b.ge 0x40ff8a9c
40ff8a94  32003be9  orr  w9,wzr,#0x7fff ; safe pose
...
40ff8abc  79052109  strh w9,[x8,#656]   ; out+0x290
```

The injector writes `+0x2780=0`, `+0x2784=0`, `+0x2788=1`, which yields the safe `0x7FFF` value. The `+0x2780` write is dead for this path.

---

## 3. Native tracker: what `0x40FF8B4C` / `0x41010E80` actually are

### 3.1 `0x40FF8B4C` is a two-call export wrapper

```
40ff8b4c  a9bf7bf3  stp  x19,x30,[sp,#-16]!
40ff8b50  12000021  and  w1,w1,#1
40ff8b54  aa0003f3  mov  x19,x0
40ff8b58  9400501e  bl   0x4100CBD0
40ff8b5c  aa1303e0  mov  x0,x19
40ff8b60  a8c17bf3  ldp  x19,x30,[sp],#16
40ff8b64  14004fb0  b    0x4100CA24
```

- `0x4100CBD0` serializes the selected track (`[x20+0xC0]`) into a `0x11C`-byte record (`0x4100CBF4: 52802382 mov w2,#0x11c`; `0x4100CC08: bl memset`), then copies fields into a byte-packed buffer.
- `0x4100CA24` writes four diagnostic records through `0x40FE27BC` (`0x4100CA34: 32000be0 orr w0,wzr,#7`; `0x4100CA38: bl 0x40FE2B3C`; `0x4100CABC: bl 0x4127A900`).

Neither performs association, IoU matching, or coast counting.

### 3.2 `0x41010E80` is a diagnostic/log shim

```
41010e80  d100c3ff  sub  sp,sp,#0x30
41010e8c  321f07e0  orr  w0,wzr,#6
41010e90  97ff472b  bl   0x40FE2B3C     ; log-enabled?
41010e94  360003a0  tbz  w0,0x0,0x41010f08
...
41010ef4  52875602  mov  w2,#0x3ab0
41010efc  97ff462e  bl   0x40FE27BC     ; dump 0x3AB0 bytes from 0xA03BD78D0+0x2948
```

It contains no bucket reads and no track state updates.

### 3.3 Where association actually happens

1. **`0x40FEEDF4` bucket-candidate builder** (`0x40FF0250..0x40FF0570`): reads buckets 0/1/2/4/5, enforces `entry+0x18 == bucket`, per-class score thresholds (`0x44005A88` / `0x44005E48`), min_size 8, and same-bucket overlap `0x40FFC478` with threshold `0x44005F74 = 512`. This is the primary detection-to-track candidate association.
2. **`0x40FF8B68` subject update**: called from `0x40FE9A10` at `0x40FE9CB0`. It:
   - selects a track and two candidates (`[x19+0x10]`, `[x19+0x20]`),
   - predicts motion via `0x4100A624` (`0x40FF8E70`, `0x40FF8F0C`),
   - performs vectorized template/block matching (`cmhi` + weighted sums, `0x40FF94F8..0x40FF95BC`) against the template pointer at `[candidate+0x110]` (`0x40FF9444..0x40FF944C`),
   - refines box via `0x41007FA0` / `0x4100A624`.
3. **`0x40FE9A10` subject selection**: uses the 26-entry track array from `0x40FECE00`, reads per-class presence bytes at `track+0x00..0x09` (`0x40FE9B24..0x40FE9B40`), and passes a context to `0x40FF8B68`.

So the association is **rectangle overlap + vectorized template appearance + motion prediction**, not a color histogram or a dense optical-flow field. There is no appearance-embedding database and no face-recognition ID in this path.

### 3.4 `odd60` vs injected `active[0]=1`

- `ctx_mask & 0x02 == 0`  -> `w21.bit1=0` (`0x40FE9FD0`)  -> `w23.bit1=0` (`0x40FEA0E0`)  -> H1 `0x40FE6B04` skipped  -> `done[0]=0`  -> handoff `active[0]=0`.
- Injector `ipu_sched==0` path writes `frame_ctx+0x26D0=1` (source lines 723-725), so `active[0]=1`.
- But `0x40FE9E10` only consumes `active[4]` immediately. `active[0]` is exported at `+0x2730` for downstream AF/UI; the audited closure does not branch on it. Therefore forcing `done[0]` changes the exported mask, but the actual eye attachment is gated by `active[4]` and `done[4]`.

### 3.5 Recommended bucket combination (static inference)

The detector processes buckets independently: `0x40FF0250..0x40FF03DC` loops over buckets, and the only pairwise suppression (`0x40FF049C..0x40FF04A8`) skips candidates whose `entry+0x18` differs. There is **no cross-bucket penalty**. Therefore:

- **Face+Head+Body+Eyes (0+1+2+4+5)** supplies the most independent evidence and is the best static recommendation for keeping the same Subject ID.
- **Head+Body (2+1)** is the minimum robust pair when the face is occluded. Both pass the score gates (600/300) and min_size 8.
- **Head+Eye (2+4/5)** is weaker: the eye alone cannot create a track; `0x40FF8A48` attaches it only to an existing `state==2` track, and the eye score gate (300/600) still applies.
- Adding **Face (0)** cannot displace Head/Body because suppression is same-bucket only. It helps only when its score is `>=600` (`0x44005A8C`) and its box is not a false positive.

This ranking is a static inference from the gates, not an empirical H20 measurement.

### 3.6 Occlusion coast / drop counter

We found no fixed N-frame counter in `0x40FF8B4C`, `0x41010E80`, or `0x40FF8B68`. Verified state machine:

- `0x40FF8D74: 3940c109 ldrb w9,[x8,#48]` and `0x40FF8D80: 39408109 ldrb w9,[x8,#32]` test candidate state `==1`.
- `0x40FF8DBC: 320003fc orr w28,wzr,#1`; `0x40FF8DC0: b9403a74 ldr w20,[x19,#56]`; `0x40FF8DC4: 71000a9f cmp w20,#2`; if mode != 2 the update is skipped (`0x40FF8F10`).
- `0x40FF8E00..0x40FF8E2C` requires one of the two candidates to have state `==1` at `+0x30`/`+0x48`; otherwise it jumps to `0x40FF8F10` without advancing the track.
- `0x40FF9380..0x40FF939C` handles the candidate A missing path and returns to `0x40FF8F10` if neither candidate is valid.

The `30`/`50`-ish compares found nearby are ring-buffer sizes, not coast counters:

- `0x40FFBDB8: 7100793f cmp w9,#0x1e`  - 31-entry ring buffer (`csinc` wrap at `0x40FFBDBC`).
- `0x41005B64: 7100795f cmp w10,#0x1e` and `0x41005B74: 7100c93f cmp w9,#0x32`  - jump-table geometry thresholds.

**Conclusion (within the audited functions):** Nikon's People persistence is state-based, not a fixed "coast 30 frames" counter in `0x40FF8B4C`/`0x41010E80`/`0x40FF8B68`. The track is kept only while a candidate with state `1`/`2` is present; when both candidates are absent the update path is skipped and the track state is not refreshed. Exact downstream expiry (if any) lives outside `0x40FF8B68`; see Open Questions. A runtime trace of `track+0x34`, `track+0x54`, and `track+0x38` across frames is required to state a definitive H20 coast count.

---

## 4. `np2k_bkt_append` / `np2k_upstream_people_inject` audit (rel_0472_tree_ppl)

Source: `z8_probe_np2k.c` lines 390-745.

### 4.1 Confirmed correct

| Item | Verification |
|---|---|
| Bucket stride `0x148`, entry `0x20`, count `+0x140` | H2 `0x40FE7730..0x40FE7744`; Stage 2 `0x40FE71E8..0x40FE7278` |
| `entry+0x18 = bkt_idx`, `entry+0x1C = raw_cls` | H2 `0x40FE77F0: 29032169 stp w9,w8,[x11,#24]`; detector requires `+0x18 == bucket` at `0x40FF0254` |
| `raw_cls` values 1/0/2/0/1 for buckets 0/1/2/4/5 | Threshold rows: 600/300/600/300/600, all below injected 900-940 |
| People min size 12 >= detector min_size 8 | `0x40FF0354..0x40FF036C`; table `0x440059BC` |
| Eyes bypass min_size | `0x40FF034C: cmp w15,#4` / `0x40FF0350: b.eq 0x40FF0378` |
| `frame_ctx+0x2738` frame serial | Handoff fill `0x40FE9DFC..0x40FE9E08`; consumed at `0x40FF8AA0/0x40FF8AB0` |
| Pose guard `+0x2784/+0x2788` | `0x40FF8A7C..0x40FF8ABC` |

### 4.2 Bugs / missing fields

**B1 (not a bug, but the comment is wrong) - `+0x144` is a minimum-score threshold for Stage 3, not a capacity.**  
Line 467 writes `500`, and line 463 writes score `920`. `0x4100B004` returns when `entry0+0x14 < bkt+0x144` (`b.lt` at `0x4100B040`), so `920 >= 500` **passes**. Do not change this to `0x7FFF`; that would make every injected eye fail. The real requirement is `bkt+0x144 <= 920`, and 500 satisfies it. Rename the local/comment from "cap" to "min_score" to avoid a future inversion.

**B2 (high)  - the structural triple check omits `frame_ctx+0x2720`.**  
Lines 499-509 check `h2_arg`, `buckets_va`, dims, offsets, scale, `ctx_mask`, done flags, counts. They never verify `*(u64*)(frame_ctx+0x2720) == frame_ctx+0x60`, which is the pointer Stage 3 actually uses (`0x40FF8A60: ldr x24,[x19,#72]`). If that pointer is stale or points elsewhere, injected eyes are compared against an unrelated threshold struct. Add this check.

**B3 (high)  - `done[0]` is armed only on `ipu_sched==0`.**  
Lines 723-725. On a normal frame where H1 did not run but people were injected, `active[0]` stays 0. Arm `done[0]` whenever any of buckets 0/1/2 was written, not only on odd60.

**B4 (high)  - the injector yields whenever `cnt0 != 0 || cnt2 != 0`.**  
Lines 537-541. Behind a tree Nikon can emit a low-quality Face/Head with no Body; the injector then refuses to add Body/Eyes, so the track starves. Improvement: only yield if the native Face/Head is corroborated with a matching `bkt_idx`/`raw_cls` and score, otherwise append the missing Body/Eyes.

**B5 (medium)  - `done[4]=1` is set without verifying a tracked subject exists.**  
`0x40FF8A48` first calls `0x40FECE00` and bails if no track has `+0x54==2` and `+0x34==2` (`0x40FF8A64..0x40FF8A74`, `0x40FF8A70: tbnz x8,#63`). If no such track exists, the injected eyes are silently ignored regardless of score/threshold. Either precheck the same state or skip `done[4]`/pose writes when no track is present.

**B6 (medium)  - `frame_ctx+0x2780` write is dead.**  
Lines 728-730 write `+0x2780=0`, `+0x2784=0`, `+0x2788=1`. `0x40FF8A48` reads `+0x2784` and `+0x2788` (`0x40FF8A7C/0x40FF8A80`); `+0x2780` is not consumed here. Harmless, but the comment "Pose guard for 0x40FF8A48" is misleading. Keep `+0x2784/+0x2788`; drop or document `+0x2780`.

**B7 (medium)  - per-class `+0x144` values for buckets 0/1/2 are not restored on odd60.**  
H1 sets them at `0x40FE6CA4/0x40FE6CAC/0x40FE6CB0` from globals. On odd60 H1 is skipped, so `+0x144` may be stale. The detector does not read `+0x144` for 0/1/2, but H1/H2 native consumers may. When injecting 0/1/2 on odd60, set `+0x144` to the native per-class value (or 0, which is permissive for the Stage-3 `score < field` test).

**B8 (low)  - `entry+0x10 = 0` is not a Subject ID.**  
Line 462. Neither the detector builder (`0x40FF0250..0x40FF03DC`) nor Stage 3 (`0x4100B004`) reads `entry+0x10`. It is harmless, but do not rely on it for identity. The native eye Subject ID comes from `frame_ctx+0x2748` (`0x40FF8AD0`), not from the bucket entry.

**B9 (low)  - no max-area / aspect guard on synthesized Body.**  
Lines 675-681 can produce `bw/bh` up to 200; the detector only checks min size, so an oversized synthetic body can win the overlap association. Clamp to the frame and to a plausible person aspect ratio before appending.

**B10 (low)  - `np2k_bkt_append` does not check `bkt+0x144` for people.**  
It only checks `cnt >= 10` (line 437). The detector does not use `+0x144` for 0/1/2, but H1/H2 native consumers may. For consistency, read `+0x144` and refuse when it is a plausible class limit and `cnt >= limit`; do not confuse it with the Stage-3 minimum-score test.

**B11 (medium)  - verify the coordinate space of `h2_arg+0x10/+0x12` before clamping.**  
Lines 441-443 clamp `cx`/`cy` to `img_w`/`img_h`, which the injector reads from `h2_arg+0x10/+0x12`. H2 computes `x*scale+off` **without clamping** (`0x40FE77B0..0x40FE77BC`). If `+0x10` is the 384/256 model width while `scale` maps to full-res, the clamp collapses every injected box toward the top-left. Confirm the field is full-res, or clamp to the full-res dimensions / don't clamp.

### 4.3 Recommended minimal patch for C 4.73 / C 4.74

```c
/* B1: keep the eye min-score at 500 (must stay <= 920). */
if (is_eye != 0u)
    (void)np2k_st16(bkt_va + 0x144ull, 500u);   /* min_score, not capacity */

/* B2: verify the Stage-3 bucket pointer. */
uint64_t bkt_ptr = 0ull;
if (np2k_ld64(frame_ctx + 0x2720ull, &bkt_ptr) == 0 ||
    bkt_ptr != buckets_va) { ... skip ... }

/* B3: arm done[0] whenever people were injected. */
if (wrote != 0u)
    (void)np2k_st8(frame_ctx + 0x26D0ull, 1u);
```

Keep the score at `+0x14` (920 for eyes); keep `+0x144` at 500 or lower. Raising `+0x144` above 920 is the actual way to drop every injected eye.

---

## 5. Verification commands

```powershell
# Image identity
wsl -d z8build -e bash -lc 'sha256sum /tmp/eg311.bin'

# Handoff
wsl -d z8build -e bash -lc "aarch64-linux-gnu-objdump -D -b binary -m aarch64 \
  --adjust-vma=0x40160000 --start-address=0x40FE9D3C --stop-address=0x40FE9F3C /tmp/eg311.bin"

# Orchestrator done flags / odd60 mask
wsl -d z8build -e bash -lc "aarch64-linux-gnu-objdump -D -b binary -m aarch64 \
  --adjust-vma=0x40160000 --start-address=0x40FE9F8C --stop-address=0x40FEA300 /tmp/eg311.bin"

# Detector candidate builder
wsl -d z8build -e bash -lc "aarch64-linux-gnu-objdump -D -b binary -m aarch64 \
  --adjust-vma=0x40160000 --start-address=0x40FF01F8 --stop-address=0x40FF0450 /tmp/eg311.bin"

# Stage 3 bucket minimum-score gate
wsl -d z8build -e bash -lc "aarch64-linux-gnu-objdump -D -b binary -m aarch64 \
  --adjust-vma=0x40160000 --start-address=0x40FF8A48 --stop-address=0x40FF8B4C /tmp/eg311.bin; \
  aarch64-linux-gnu-objdump -D -b binary -m aarch64 --adjust-vma=0x40160000 \
  --start-address=0x4100B004 --stop-address=0x4100B158 /tmp/eg311.bin"

# Tables
od -A x -t d4 -j $((0x3EA5A88)) -N 240 /tmp/eg311.bin   # row 0
od -A x -t d4 -j $((0x3EA5E48)) -N 240 /tmp/eg311.bin   # row 4
od -A x -t x4 -j $((0x3EA59BC)) -N 64  /tmp/eg311.bin   # min_size
od -A x -t d4 -j $((0x3EA5F74)) -N 64  /tmp/eg311.bin   # overlap threshold
```

**Changed path:** `E:\z8_reid_train\nikon_tracker_re\z8_native_tracker_tier3_audit.md` only.  
**Not modified:** `E:\3059\Z_8_0311.bin`, `/tmp/eg311.bin`, the `rel_0472_tree_ppl` source tree.

---

## 6. Open questions

1. **Native eye `+0x144` value.** `0x40FE71EC`/`0x40FE7274` load it from RAM `0xA03BD1DE8+0x1F4`, which is not file-backed in the EG image. The injector overwrites it with 500, so the Stage-3 `score < field` test passes for the 920 score; the native value is unverified. If a future injector removes the 500 write, ensure the native value stays `<= 920`.
2. **Exact downstream expiry frame count.** The state machine in `0x40FF8B68` has no fixed frame-counter compare; the expiry (if any) is outside the audited closure (likely in the AF/UI state machine around `0x40FED8C4`). We did not find a byte-verified "N frames" constant.
3. **Consumer of `active_flags[0]`.** `0x40FE9E10` exports `+0x2730` but only reads `+0x2734` (active[4]) locally. The AF/UI consumer that turns `active[0]` into a red/green box decision is outside the audited addresses.
4. **Provenance of `[frame_ctx+0x2720]`.** Stage 3 uses it as the bucket base; the setter was not located in the audited functions. The injector should validate it (B2) rather than assume it.
5. **Can buckets 0/1/2 alone create a new `state==2` track?** The eye path explicitly requires an existing track (`0x40FECE00`), but the People track-allocation path was not fully traced. If buckets 0/1/2 only refresh an existing 0x50 track and cannot allocate one, injection must also seed the track table; otherwise the first frame of a new subject still fails.
