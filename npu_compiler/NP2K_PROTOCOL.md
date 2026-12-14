# NP2K / CEVA NeuPro-S (XM6) protocol audit — Nikon Z8 firmware C 3.11

Reverse-engineered **read-only** from the single firmware image
`main-stock.bin` (81,807,709 bytes,
SHA-256 `2b43a31c9de838f84b12416de4348a7004e65be07f853ec56ec2b10f3a8e3853`,
re-verified with `Get-FileHash`).

Conventions used in this document:

* `VA` = virtual address in the **ARM64** image. `file off = VA - 0x40160000`
  for everything below the embedded DSP firmware.
* The embedded CEVA DSP firmware ("ELF3", ELF32, `e_machine = 0xF5`) starts at
  **file 0x1635120** and ends at **0x1BB0E28**; its own VAs are absolute
  (`0x41CF0000`, `0x41D13660`, `0x421F0000`, …). File offset inside ELF3 is
  `ELF3_base + sh_offset`. All ELF3 VAs quoted here are *its own* link-time
  addresses; they are **not** ARM64 addresses and must never be fed to a
  disassembler (CEVA code, not AArch64).
* **[A]** = proven: instruction bytes / symbol / string / exact VA shown in
  this document and reproducible with the commands in §10.
* **[B]** = inferred from [A] facts, no single decisive instruction.
* **UNKNOWN** = not decidable from static data alone; the evidence that would
  settle it is named.

---

## 0. Executive summary

| Question | Answer |
|---|---|
| ARM64 command dispatcher | `0x40C91684`, jump table of **35 absolute u64 branch targets** at `0x4167C748` (indices 0…0x22) [A] |
| Cases 0x1D / 0x1F / 0x20 | `0x1D -> 0x40C91BF0`, `0x1F -> 0x40C917F4`, `0x20 -> 0x40C917F4` [A] |
| What the dispatcher does | converts 64-bit CPU VAs inside the request block into **32-bit NP2K device addresses** and emits a 4-word message `{cmd, arg0, arg1, arg2}` over a link [A] |
| Second command space | job queue (`0x40C909A8`) with job `cmd` = 0x1D/0x1F/0x20 and completion callback `0x40FE86F8` [A] |
| Command 0x1D | **network download**: hands the DSP *both* CDNN model blobs, sizes `0x108770` (animal) and `0xFE9B0` (vehicle) [A] |
| Command 0x1F | run the **animal** model (blob 0x108770) [A] |
| Command 0x20 | run the **vehicle** model (blob 0xFE9B0) [A] |
| Input image descriptor | `{u32 tag=3; u32 pad; u64 data_ptr; u32 W; u32 H; u32 tag2=2}` — exactly one data pointer, W/H from `s16` fields [A] |
| Pixel format (YUV420/NV12/RGB/…) | **UNKNOWN** — only opaque numeric tags 3 and 2 cross the ARM64→DSP boundary [A for the tags] |
| `param+0x40` ("arg1") | **not** output buffers: it is a callback triple `{0x40FEB41C, 0x42031001, self, self}` [A] |
| Does the DSP return raw tensors or boxes? | **decoded boxes.** The shipped qdata graphs contain only conv/bn/scale/act/maxpool and end at `layer19-conv` / `layer20-conv`; box decoding is done by Nikon's on-DSP `CAnimalDetectionPostprocess_Main` / `CVehicleDetectionPostprocess_Main` with hard-coded anchor/threshold tables [A] |
| Raw-tensor command? | no dedicated NP2K "raw tensor" opcode found; the CDNN runtime *supports* plain output buffers, but the NP2K firmware path fixes blob address/size and runs the post-processor [B] |
| Hard-coded model names | network name `Darkent2Caffe` lives only in the blobs; **`UserInputBuffer` is hard-coded in the DSP firmware** (VA 0x4221D4D2); `layer19-conv`/`layer20-conv` only in the blobs [A] |

---

## 1. Two separate command mechanisms (do not conflate them)

The firmware contains **two** distinct NP2K command paths. Several published
assumptions about this firmware mix them up; they are documented separately
here.

### 1.1 Path A — request marshaller / link sender at `0x40C91684`

* 35-entry jump table, opcode space 0…0x22.
* Converts pointers **in place** and sends `{cmd, arg0, arg1, arg2}` as four
  32-bit words to the NP2K link (`0x40C0A868`).
* Its only *static* caller is `0x40C905FC`, which sends a **fixed** opcode
  `0x10000001` (i.e. the "> 0x22" default case), see §1.4. [A]

### 1.2 Path B — job queue with per-opcode completion callback

* Job records submitted by `0x40C909A8` to a queue at `0xA2E7E6D0`, stride
  `0x998`, sub-stride `0x180`, entry base `+0x500`. [A]
* Job opcodes `0x1D`, `0x1F`, `0x20` are dispatched in the completion
  callback `0x40FE86F8`. [A]
* Command issuer `0x40FE8D1C(cmd, arg, w2, w3)` with a 16-byte-record descriptor
  table at `0x4400521C`. [A]

Both paths are in the same code island (`0x40C8xxxx`…`0x40C9xxxx` = transport
+ queue, `0x40FE7xxx`…`0x40FEBxxx` = NP2K application). The evidence that
commands `0x1D/0x1F/0x20` belong to the NP2K protocol is §6.1: their literal
sizes equal the two model blobs carried in the firmware image. [A]

---

## 2. Path A: the dispatcher at `0x40C91684`

### 2.1 Prologue, category lookup, jump table


**0x40C91684 — prologue and jump-table branch**

```
VA 0x40C91684: ff0302d1  sub      sp, sp, #0x80
VA 0x40C91688: f96304a9  stp      x25, x24, [sp, #0x40]
VA 0x40C9168C: f75b05a9  stp      x23, x22, [sp, #0x50]
VA 0x40C91690: f55306a9  stp      x21, x20, [sp, #0x60]
VA 0x40C91694: f37b07a9  stp      x19, x30, [sp, #0x70]
VA 0x40C91698: f40301aa  mov      x20, x1
VA 0x40C9169C: f30300aa  mov      x19, x0
VA 0x40C916A0: 960240b9  ldr      w22, [x20]
VA 0x40C916A4: e003162a  mov      w0, w22
VA 0x40C916A8: 09ffff97  bl       #0x40c912cc
VA 0x40C916AC: f503002a  mov      w21, w0
VA 0x40C916B0: 75180034  cbz      w21, #0x40c919bc
VA 0x40C916B4: 68ca44f9  ldr      x8, [x19, #0x990]
VA 0x40C916B8: 080580b9  ldrsw    x8, [x8, #4]
VA 0x40C916BC: 1f090071  cmp      w8, #2
VA 0x40C916C0: 28010054  b.hi     #0x40c916e4
VA 0x40C916C4: 090c99d2  mov      x9, #0xc860
VA 0x40C916C8: e92ca8f2  movk     x9, #0x4167, lsl #16
VA 0x40C916CC: 0900c0f2  movk     x9, #0, lsl #32
VA 0x40C916D0: 0900e0f2  movk     x9, #0, lsl #48
VA 0x40C916D4: 0a6d1c53  lsl      w10, w8, #4
VA 0x40C916D8: 4aa10011  add      w10, w10, #0x28
VA 0x40C916DC: 287968b8  ldr      w8, [x9, x8, lsl #2]
VA 0x40C916E0: ea230329  stp      w10, w8, [sp, #0x18]
VA 0x40C916E4: df8a0071  cmp      w22, #0x22
VA 0x40C916E8: 480b0054  b.hi     #0x40c91850
VA 0x40C916EC: 09e998d2  mov      x9, #0xc748
VA 0x40C916F0: e92ca8f2  movk     x9, #0x4167, lsl #16
```

Decoded:

* `w22 = [x20]` = the 32-bit opcode (`VA 0x40C916A0: 960240b9  ldr w22,[x20]`).
  `x0` = NP2K context, `x1` = request block.
* `bl 0x40C912CC` classifies the opcode into `w21` ∈ {0,1,2}:
  * category **1** = opcodes `0x05…0x22` (bitmask `0x8DF97FFFFFE0`) → also
    marshal `request+0x10` (arg1) after the per-case body;
  * category **2** = opcodes `0x00, 0x02, 0x04` → do **not** marshal arg1;
  * category **0** = `0x01, 0x03` and everything unmatched (`0x10000001`
    included) → **skip the whole switch**.
  `0x40C912CC` returns exactly that classification, proven by the three
  `tst`/`mov w0,#1|2` blocks at `0x40C912D8`…`0x40C91328`. [A]
* `if (w21 == 0) goto 0x40C919BC;` — i.e. no per-opcode pointer marshalling.
* `w8 = [x19+0x990]`, `w8 = [x8+4]` (a "variant"/model index, 0…2), clamped
  with `cmp w8,#2; b.hi`.
  For that variant the code pre-loads `{size, region}` from the 3-entry u32
  table at `0x4167C860` into the local marshalling descriptor at `sp+0x18`:
  `desc[0] = 0x28 + 0x10*n`, `desc[4] = table[n]`. [A]
* Jump table lookup:
  `VA 0x40C91700: 287968f8  ldr x8,[x9,x8,lsl #3]` with
  `x9 = 0x4167C748` built by `mov x9,#0xc748 / movk x9,#0x4167`.
  => **entries are 8-byte absolute branch targets**, not offsets.
  `VA 0x40C91704: 00011fd6  br x8`. [A]

**Jump table at 0x4167C748 (35 entries, index = command byte)** — 35 little-endian u64 at VA 0x4167C748 (file off 0x151C748):

| idx | VA | file off | raw u64 | value |
|---:|---|---|---|---|
| 0 (0x00) | 0x4167C748 | 0x151C748 | 0x0000000040C91844 | 0x40C91844 |
| 1 (0x01) | 0x4167C750 | 0x151C750 | 0x0000000040C91850 | 0x40C91850 |
| 2 (0x02) | 0x4167C758 | 0x151C758 | 0x0000000040C91850 | 0x40C91850 |
| 3 (0x03) | 0x4167C760 | 0x151C760 | 0x0000000040C91850 | 0x40C91850 |
| 4 (0x04) | 0x4167C768 | 0x151C768 | 0x0000000040C91858 | 0x40C91858 |
| 5 (0x05) | 0x4167C770 | 0x151C770 | 0x0000000040C91778 | 0x40C91778 |
| 6 (0x06) | 0x4167C778 | 0x151C778 | 0x0000000040C91758 | 0x40C91758 |
| 7 (0x07) | 0x4167C780 | 0x151C780 | 0x0000000040C91708 | 0x40C91708 |
| 8 (0x08) | 0x4167C788 | 0x151C788 | 0x0000000040C91708 | 0x40C91708 |
| 9 (0x09) | 0x4167C790 | 0x151C790 | 0x0000000040C91734 | 0x40C91734 |
| 10 (0x0A) | 0x4167C798 | 0x151C798 | 0x0000000040C91778 | 0x40C91778 |
| 11 (0x0B) | 0x4167C7A0 | 0x151C7A0 | 0x0000000040C91734 | 0x40C91734 |
| 12 (0x0C) | 0x4167C7A8 | 0x151C7A8 | 0x0000000040C91708 | 0x40C91708 |
| 13 (0x0D) | 0x4167C7B0 | 0x151C7B0 | 0x0000000040C9179C | 0x40C9179C |
| 14 (0x0E) | 0x4167C7B8 | 0x151C7B8 | 0x0000000040C9179C | 0x40C9179C |
| 15 (0x0F) | 0x4167C7C0 | 0x151C7C0 | 0x0000000040C91708 | 0x40C91708 |
| 16 (0x10) | 0x4167C7C8 | 0x151C7C8 | 0x0000000040C91734 | 0x40C91734 |
| 17 (0x11) | 0x4167C7D0 | 0x151C7D0 | 0x0000000040C91874 | 0x40C91874 |
| 18 (0x12) | 0x4167C7D8 | 0x151C7D8 | 0x0000000040C918C4 | 0x40C918C4 |
| 19 (0x13) | 0x4167C7E0 | 0x151C7E0 | 0x0000000040C91904 | 0x40C91904 |
| 20 (0x14) | 0x4167C7E8 | 0x151C7E8 | 0x0000000040C91928 | 0x40C91928 |
| 21 (0x15) | 0x4167C7F0 | 0x151C7F0 | 0x0000000040C9194C | 0x40C9194C |
| 22 (0x16) | 0x4167C7F8 | 0x151C7F8 | 0x0000000040C91A94 | 0x40C91A94 |
| 23 (0x17) | 0x4167C800 | 0x151C800 | 0x0000000040C91ACC | 0x40C91ACC |
| 24 (0x18) | 0x4167C808 | 0x151C808 | 0x0000000040C91B30 | 0x40C91B30 |
| 25 (0x19) | 0x4167C810 | 0x151C810 | 0x0000000040C91850 | 0x40C91850 |
| 26 (0x1A) | 0x4167C818 | 0x151C818 | 0x0000000040C917BC | 0x40C917BC |
| 27 (0x1B) | 0x4167C820 | 0x151C820 | 0x0000000040C917BC | 0x40C917BC |
| 28 (0x1C) | 0x4167C828 | 0x151C828 | 0x0000000040C91850 | 0x40C91850 |
| 29 (0x1D) | 0x4167C830 | 0x151C830 | 0x0000000040C91BF0 | 0x40C91BF0 |
| 30 (0x1E) | 0x4167C838 | 0x151C838 | 0x0000000040C91850 | 0x40C91850 |
| 31 (0x1F) | 0x4167C840 | 0x151C840 | 0x0000000040C917F4 | 0x40C917F4 |
| 32 (0x20) | 0x4167C848 | 0x151C848 | 0x0000000040C917F4 | 0x40C917F4 |
| 33 (0x21) | 0x4167C850 | 0x151C850 | 0x0000000040C91758 | 0x40C91758 |
| 34 (0x22) | 0x4167C858 | 0x151C858 | 0x0000000040C91758 | 0x40C91758 |

Index 31 (0x1F) and index 32 (0x20) are **the same target**, `0x40C917F4`.
Index 29 (0x1D) is `0x40C91BF0`. Entry 35 at `0x4167C860` is no longer part of
this table — it is the `{0x2F,0x3F,0x4D}` variant table (see above). [A]

### 2.2 How a request is described

The single static caller `0x40C905FC` builds the request block on its stack and
thereby fixes the layout. [A]


**0x40C905E0 — the only static call site of the dispatcher**

```
VA 0x40C905E0: 28008052  mov      w8, #1
VA 0x40C905E4: ffff00a9  stp      xzr, xzr, [sp, #8]
VA 0x40C905E8: 0800a272  movk     w8, #0x1000, lsl #16
VA 0x40C905EC: f71b00b9  str      w23, [sp, #0x18]
VA 0x40C905F0: e1030091  mov      x1, sp
VA 0x40C905F4: e00313aa  mov      x0, x19
VA 0x40C905F8: e80300b9  str      w8, [sp]
VA 0x40C905FC: 22040094  bl       #0x40c91684
VA 0x40C90600: 07000014  b        #0x40c9061c
VA 0x40C90604: ea030432  mov      w10, #0x10000000
```

Layout of the request block (`x1`, later `x20`), proven by that call site and
by the dispatcher's own field accesses:

| off | type | meaning | evidence |
|---:|---|---|---|
| +0x00 | u32 | opcode | `ldr w22,[x20]` @ `VA 0x40C916A0` |
| +0x04 | u32 | padding (never read) | — |
| +0x08 | u64 | arg0 (pointer to the per-opcode parameter block) | `ldr x22,[x24,#8]!` @ `VA 0x40C91710` etc. |
| +0x10 | u64 | arg1 (second pointer / result struct) | `ldr x23,[x24,#8]` @ `VA 0x40C91718` |
| +0x18 | u32 | arg2 (scalar) | `ldr w8,[x20,#0x18]` @ `VA 0x40C91A34`, stored to msg+0x10 @ `VA 0x40C91A40` |
| size | 0x20 | | `stp xzr,xzr,[sp,#8]` + `str w8,[sp]` + `str w23,[sp,#0x18]` |

`arg0` is a *pointer to* the per-opcode parameter block; each case body
marshals the pointers **inside that block** and then the common tail marshals
`arg0` and `arg1` themselves.

### 2.3 Case 0x1F and case 0x20 (identical code, `0x40C917F4`)


**0x40C917F4 — shared body of opcodes 0x1F and 0x20**

```
VA 0x40C917F4: f80314aa  mov      x24, x20
VA 0x40C917F8: e1630091  add      x1, sp, #0x18
VA 0x40C917FC: 168f40f8  ldr      x22, [x24, #8]!
VA 0x40C91800: c00240f9  ldr      x0, [x22]
VA 0x40C91804: 170740f9  ldr      x23, [x24, #8]
VA 0x40C91808: 1f010094  bl       #0x40c91c84
VA 0x40C9180C: e803002a  mov      w8, w0
VA 0x40C91810: e1630091  add      x1, sp, #0x18
VA 0x40C91814: c80200f9  str      x8, [x22]
VA 0x40C91818: e00640f9  ldr      x0, [x23, #8]
VA 0x40C9181C: 1a010094  bl       #0x40c91c84
VA 0x40C91820: e80e40f9  ldr      x8, [x23, #0x18]
VA 0x40C91824: e903002a  mov      w9, w0
VA 0x40C91828: e1630091  add      x1, sp, #0x18
VA 0x40C9182C: e90600f9  str      x9, [x23, #8]
VA 0x40C91830: e00308aa  mov      x0, x8
VA 0x40C91834: 14010094  bl       #0x40c91c84
VA 0x40C91838: e803002a  mov      w8, w0
VA 0x40C9183C: e80e00f9  str      x8, [x23, #0x18]
VA 0x40C91840: 52000014  b        #0x40c91988
```

Decoded, with `p = arg0`, `r = arg1`:

```
w0 = p[0x00]                 ; ldr x0,[x22]        (VA 0x40C91800)
p[0x00] = map(w0)            ; str x8,[x22]        (VA 0x40C91814), 32-bit result
w0 = r[0x08]                 ; ldr x0,[x23,#8]     (VA 0x40C91818)
r[0x08] = map(w0)            ; str x9,[x23,#8]     (VA 0x40C9182C)
w0 = r[0x18]                 ; ldr x0,[x23,#0x18]  (VA 0x40C91820)
r[0x18] = map(w0)            ; str x8,[x23,#0x18]  (VA 0x40C9183C)
```

So for opcodes 0x1F/0x20 the request's parameter block `p` has a **pointer at
+0x00**, and the second block `r` has **pointers at +0x08 and +0x18**. [A]

### 2.4 Case 0x1D (`0x40C91BF0`)


**0x40C91BF0 — body of opcode 0x1D**

```
VA 0x40C91BF0: f80314aa  mov      x24, x20
VA 0x40C91BF4: f7031d32  mov      w23, #8
VA 0x40C91BF8: 168f40f8  ldr      x22, [x24, #8]!
VA 0x40C91BFC: c06a77f8  ldr      x0, [x22, x23]
VA 0x40C91C00: a00000b4  cbz      x0, #0x40c91c14
VA 0x40C91C04: e1630091  add      x1, sp, #0x18
VA 0x40C91C08: 1f000094  bl       #0x40c91c84
VA 0x40C91C0C: e803002a  mov      w8, w0
VA 0x40C91C10: c86a37f8  str      x8, [x22, x23]
VA 0x40C91C14: f7420091  add      x23, x23, #0x10
VA 0x40C91C18: ffe200f1  cmp      x23, #0x38
VA 0x40C91C1C: 01ffff54  b.ne     #0x40c91bfc
VA 0x40C91C20: c01e40f9  ldr      x0, [x22, #0x38]
VA 0x40C91C24: e1630091  add      x1, sp, #0x18
VA 0x40C91C28: 17000094  bl       #0x40c91c84
VA 0x40C91C2C: e803002a  mov      w8, w0
VA 0x40C91C30: c81e00f9  str      x8, [x22, #0x38]
VA 0x40C91C34: 55ffff17  b        #0x40c91988
```

For opcode 0x1D the parameter block `p` has pointers at **+0x08, +0x18, +0x28**
(walked with `add x23,x23,#0x10`, `cmp x23,#0x38`, NULL pointers skipped) and
one more at **+0x38**. [A]

### 2.5 The marshaller `0x40C91C84` (VA → 32-bit device address)


**0x40C91C84 — address translation used by every case**

```
VA 0x40C91C84: ff0301d1  sub      sp, sp, #0x40
VA 0x40C91C88: f75b01a9  stp      x23, x22, [sp, #0x10]
VA 0x40C91C8C: f55302a9  stp      x21, x20, [sp, #0x20]
VA 0x40C91C90: f37b03a9  stp      x19, x30, [sp, #0x30]
VA 0x40C91C94: f50301aa  mov      x21, x1
VA 0x40C91C98: f30300aa  mov      x19, x0
VA 0x40C91C9C: b4224029  ldp      w20, w8, [x21]
VA 0x40C91CA0: 9f02086b  cmp      w20, w8
VA 0x40C91CA4: 69000054  b.ls     #0x40c91cb0
VA 0x40C91CA8: 34188052  mov      w20, #0xc1
VA 0x40C91CAC: 12000014  b        #0x40c91cf4
VA 0x40C91CB0: 37188052  mov      w23, #0xc1
VA 0x40C91CB4: e003142a  mov      w0, w20
VA 0x40C91CB8: 26940094  bl       #0x40cb6d50
VA 0x40C91CBC: f60300aa  mov      x22, x0
VA 0x40C91CC0: e003142a  mov      w0, w20
VA 0x40C91CC4: 12940094  bl       #0x40cb6d0c
VA 0x40C91CC8: df0213eb  cmp      x22, x19
VA 0x40C91CCC: a8000054  b.hi     #0x40c91ce0
VA 0x40C91CD0: 08040051  sub      w8, w0, #1
VA 0x40C91CD4: c802088b  add      x8, x22, x8
VA 0x40C91CD8: 1f0113eb  cmp      x8, x19
VA 0x40C91CDC: c2000054  b.hs     #0x40c91cf4
VA 0x40C91CE0: a80640b9  ldr      w8, [x21, #4]
```

Algorithm [A]:

1. `desc[0]` = first region index, `desc[4]` = last region index
   (`ldp w20,w8,[x21]` @ `VA 0x40C91C9C`); if `first > last` → error `0xC1`.
2. For each region index `i` in `[first..last]`:
   `base = 0x40CB6D50(i)` (`VA 0x40C91CB8`),
   `size = 0x40CB6D0C(i)` (`VA 0x40C91CC4`);
   if `base <= addr <= base+size-1` → `0x40CB6B50(i, addr, &out32)`
   (`VA 0x40C91D00`) and return `out32`.
3. Otherwise `0x40CB6B50(last, addr, &out32)` is still called (clamped to the
   last region) and its result returned (`VA 0x40C91CF0`).

So each pointer field is physically **rewritten from a 64-bit VA to a 32-bit
NP2K address** in place. `0x40C91C38` is the same walker for an array
(`count` at `[desc+0x34]`, entries at `[desc]` with stride 8). [A]

### 2.6 Common tail — message construction and submission


**0x40C91988 — tail: marshal arg0/arg1 and build the 4-word message**

```
VA 0x40C91988: 000340f9  ldr      x0, [x24]
VA 0x40C9198C: e1630091  add      x1, sp, #0x18
VA 0x40C91990: bd000094  bl       #0x40c91c84
VA 0x40C91994: e803002a  mov      w8, w0
VA 0x40C91998: bf060071  cmp      w21, #1
VA 0x40C9199C: 080300f9  str      x8, [x24]
VA 0x40C919A0: c1000054  b.ne     #0x40c919b8
VA 0x40C919A4: 800a40f9  ldr      x0, [x20, #0x10]
VA 0x40C919A8: e1630091  add      x1, sp, #0x18
VA 0x40C919AC: b6000094  bl       #0x40c91c84
VA 0x40C919B0: e803002a  mov      w8, w0
VA 0x40C919B4: 880a00f9  str      x8, [x20, #0x10]
VA 0x40C919B8: 960240b9  ldr      w22, [x20]
VA 0x40C919BC: 68ca44f9  ldr      x8, [x19, #0x990]
VA 0x40C919C0: df860071  cmp      w22, #0x21
VA 0x40C919C4: 000540b9  ldr      w0, [x8, #4]
VA 0x40C919C8: cc000054  b.gt     #0x40c919e0
VA 0x40C919CC: df120071  cmp      w22, #4
VA 0x40C919D0: a2050054  b.hs     #0x40c91a84
VA 0x40C919D4: e1030032  mov      w1, #1
VA 0x40C919D8: 44010094  bl       #0x40c91ee8
VA 0x40C919DC: 0d000014  b        #0x40c91a10
VA 0x40C919E0: e87b0332  mov      w8, #-0x10000001
VA 0x40C919E4: c802080b  add      w8, w22, w8
VA 0x40C919E8: 1f410071  cmp      w8, #0x10
VA 0x40C919EC: e8000054  b.hi     #0x40c91a08
VA 0x40C919F0: 2a009052  mov      w10, #0x8001
VA 0x40C919F4: e9030032  mov      w9, #1
VA 0x40C919F8: 2a00a072  movk     w10, #1, lsl #16
VA 0x40C919FC: 2821c81a  lsl      w8, w9, w8
VA 0x40C91A00: 1f010a6a  tst      w8, w10
VA 0x40C91A04: 61000054  b.ne     #0x40c91a10
VA 0x40C91A08: df8a0071  cmp      w22, #0x22
VA 0x40C91A0C: 01040054  b.ne     #0x40c91a8c
VA 0x40C91A10: 890240b9  ldr      w9, [x20]
VA 0x40C91A14: e8031e32  mov      w8, #4
VA 0x40C91A18: 8a0a40f9  ldr      x10, [x20, #0x10]
VA 0x40C91A1C: e8630039  strb     w8, [sp, #0x18]
VA 0x40C91A20: e91f00b9  str      w9, [sp, #0x1c]
VA 0x40C91A24: ea0700f9  str      x10, [sp, #8]
VA 0x40C91A28: 880640f9  ldr      x8, [x20, #8]
VA 0x40C91A2C: e80300f9  str      x8, [sp]
VA 0x40C91A30: e003c03d  ldr      q0, [sp]
VA 0x40C91A34: 881a40b9  ldr      w8, [x20, #0x18]
VA 0x40C91A38: 60ca44f9  ldr      x0, [x19, #0x990]
VA 0x40C91A3C: 0028a10e  xtn      v0.2s, v0.2d
VA 0x40C91A40: e82b00b9  str      w8, [sp, #0x28]
VA 0x40C91A44: e01300fd  str      d0, [sp, #0x20]
VA 0x40C91A48: 09e3fd97  bl       #0x40c0a66c
VA 0x40C91A4C: 1f0c0071  cmp      w0, #3
VA 0x40C91A50: 81000054  b.ne     #0x40c91a60
VA 0x40C91A54: 60ca44f9  ldr      x0, [x19, #0x990]
VA 0x40C91A58: e1031f32  mov      w1, #2
VA 0x40C91A5C: 2ae3fd97  bl       #0x40c0a704
VA 0x40C91A60: 60ca44f9  ldr      x0, [x19, #0x990]
VA 0x40C91A64: e1630091  add      x1, sp, #0x18
VA 0x40C91A68: 80e3fd97  bl       #0x40c0a868
VA 0x40C91A6C: f37b47a9  ldp      x19, x30, [sp, #0x70]
VA 0x40C91A70: f55346a9  ldp      x21, x20, [sp, #0x60]
VA 0x40C91A74: f75b45a9  ldp      x23, x22, [sp, #0x50]
VA 0x40C91A78: f96344a9  ldp      x25, x24, [sp, #0x40]
VA 0x40C91A7C: ff030291  add      sp, sp, #0x80
VA 0x40C91A80: c0035fd6  ret      
VA 0x40C91A84: df220071  cmp      w22, #8
```

Proven message layout (built at `sp+0x18`):

| off | type | value | evidence |
|---:|---|---|---|
| +0x00 | u8 | `4` (= payload length in **32-bit words**) | `strb w8,[sp,#0x18]` with `w8=4` @ `VA 0x40C91A1C` |
| +0x04 | u32 | opcode | `str w9,[sp,#0x1c]` @ `VA 0x40C91A20` |
| +0x08 | u32 | arg0 (translated, low 32 bits) | `xtn v0.2s,v0.2d` + `str d0,[sp,#0x20]` @ `VA 0x40C91A44` |
| +0x0C | u32 | arg1 (translated, low 32 bits) | same |
| +0x10 | u32 | arg2 | `str w8,[sp,#0x28]` @ `VA 0x40C91A40` |

(`ldr q0,[sp]` / `xtn v0.2s,v0.2d` at `VA 0x40C91A30`/`0x40C91A3C` take the low
32 bits of the two 64-bit pointers — this is how the "device address" is
formed for the message, independently of the per-field marshalling.)

Then:

* `VA 0x40C91A48: 09e3fd97  bl #0x40c0a66c` — read link status;
  `cmp w0,#3` → `VA 0x40C91A50`, and if 3: `0x40C0A704(ctx, 2)`.
* `VA 0x40C91A68: 80e3fd97  bl #0x40c0a868` — send.


**0x40C0A868 — send one message over the NP2K link**

```
VA 0x40C0A868: f40f1ef8  str      x20, [sp, #-0x20]!
VA 0x40C0A86C: f37b01a9  stp      x19, x30, [sp, #0x10]
VA 0x40C0A870: f30300aa  mov      x19, x0
VA 0x40C0A874: f40301aa  mov      x20, x1
VA 0x40C0A878: e1031f2a  mov      w1, wzr
VA 0x40C0A87C: 601e40f9  ldr      x0, [x19, #0x38]
VA 0x40C0A880: b78e0094  bl       #0x40c2e35c
VA 0x40C0A884: 601e40f9  ldr      x0, [x19, #0x38]
VA 0x40C0A888: e1031c32  mov      w1, #0x10
VA 0x40C0A88C: 0a8f0094  bl       #0x40c2e4b4
VA 0x40C0A890: 601e40f9  ldr      x0, [x19, #0x38]
VA 0x40C0A894: e1070032  mov      w1, #3
VA 0x40C0A898: fd8e0094  bl       #0x40c2e48c
VA 0x40C0A89C: 601e40f9  ldr      x0, [x19, #0x38]
VA 0x40C0A8A0: 82464038  ldrb     w2, [x20], #4
VA 0x40C0A8A4: e10314aa  mov      x1, x20
VA 0x40C0A8A8: 2b8f0094  bl       #0x40c2e554
VA 0x40C0A8AC: 74420091  add      x20, x19, #0x10
VA 0x40C0A8B0: e1030032  mov      w1, #1
VA 0x40C0A8B4: e00314aa  mov      x0, x20
VA 0x40C0A8B8: 04850494  bl       #0x40d2bcc8
VA 0x40C0A8BC: 601e40f9  ldr      x0, [x19, #0x38]
VA 0x40C0A8C0: 458f0094  bl       #0x40c2e5d4
VA 0x40C0A8C4: f37b41a9  ldp      x19, x30, [sp, #0x10]
VA 0x40C0A8C8: 03778152  mov      w3, #0xbb8
VA 0x40C0A8CC: e1030032  mov      w1, #1
VA 0x40C0A8D0: e00314aa  mov      x0, x20
VA 0x40C0A8D4: e2031faa  mov      x2, xzr
VA 0x40C0A8D8: f40742f8  ldr      x20, [sp], #0x20
VA 0x40C0A8DC: 22850414  b        #0x40d2bd64
VA 0x40C0A8E0: ff8301d1  sub      sp, sp, #0x60
VA 0x40C0A8E4: f37b05a9  stp      x19, x30, [sp, #0x50]
```

`0x40C0A868(ctx, msg)`:

* `0x40C2E35C(port,0)`, `0x40C2E4B4(port,0x10)`, `0x40C2E48C(port,3)` — port
  setup (three writes to the device at `ctx+0x38`). [A]
* `ldrb w2,[x20],#4` → `w2 = msg[0]` = 4 (word count); `x1 = msg+4`;
  `0x40C2E554(port, msg+4, 4)` — push 4 words. [A]
* `0x40D2BCC8(ctx+0x10, 1)` — post, then `0x40C2E5D4(port)` — flush, then
  `0x40D2BD64(ctx+0x10, 1, NULL, 0xBB8)` — wait with a 3000-tick timeout. [A]

`0x40C0A66C(ctx)` returns `ubfx ([ctx->[8]+0x54], 2, 2)` i.e. a 2-bit link
state; `0x40C0A704` polls the same register until `(v & 0xC)` is 0 or 8. [A]

### 2.7 The only static caller sends opcode 0x10000001

`0x40C905FC` passes `0x10000001` (`mov w8,#1; movk w8,#0x1000,lsl#16`).
That value is `> 0x22`, so it takes the default case `0x40C91850`
(`x24 = x20+8`, no pointer marshalling) and then the tail's scalar branch
(`0x40C919E0`: `w8 = cmd - 0x10000001; if (w8 > 0x10) …`). [A]

> Consequence: the 0x1D/0x1F/0x20 cases of this jump table are **not reachable
> from any static call site**. They are reachable only if another (runtime
> registered) entry point calls `0x40C91684` with those opcodes. UNKNOWN which
> one; see §9. This does *not* invalidate the case bodies — they are proven
> code — but it means Path A must not be presented as "the" 0x1F/0x20 handler.

---

## 3. Path B: the job queue and the 0x1D/0x1F/0x20 completion callback

### 3.1 Job record and submit (`0x40C909A8`)


**0x40C909A8 — submit a job**

```
VA 0x40C909A8: f37bbfa9  stp      x19, x30, [sp, #-0x10]!
VA 0x40C909AC: f30300aa  mov      x19, x0
VA 0x40C909B0: 09da9cd2  mov      x9, #0xe6d0
VA 0x40C909B4: e95ca0f2  movk     x9, #0x2e7, lsl #16
VA 0x40C909B8: 6b0240b9  ldr      w11, [x19]
VA 0x40C909BC: 08338152  mov      w8, #0x998
VA 0x40C909C0: 6a2240b9  ldr      w10, [x19, #0x20]
VA 0x40C909C4: 4901c0f2  movk     x9, #0xa, lsl #32
VA 0x40C909C8: 0900e0f2  movk     x9, #0, lsl #48
VA 0x40C909CC: e20313aa  mov      x2, x19
VA 0x40C909D0: 6025089b  madd     x0, x11, x8, x9
VA 0x40C909D4: e8071932  mov      w8, #0x180
VA 0x40C909D8: 5f0100f1  cmp      x10, #0
VA 0x40C909DC: 4801089b  madd     x8, x10, x8, x0
VA 0x40C909E0: e9031832  mov      w9, #0x100
VA 0x40C909E4: eb031932  mov      w11, #0x80
VA 0x40C909E8: 6301891a  csel     w3, w11, w9, eq
VA 0x40C909EC: 01011491  add      x1, x8, #0x500
VA 0x40C909F0: 0c000094  bl       #0x40c90a20
VA 0x40C909F4: 60000036  tbz      w0, #0, #0x40c90a00
VA 0x40C909F8: f37bc1a8  ldp      x19, x30, [sp], #0x10
VA 0x40C909FC: c0035fd6  ret      
VA 0x40C90A00: e8030432  mov      w8, #0x10000000
VA 0x40C90A04: 621640f9  ldr      x2, [x19, #0x28]
VA 0x40C90A08: 60008052  mov      w0, #3
VA 0x40C90A0C: 0043a872  movk     w0, #0x4218, lsl #16
VA 0x40C90A10: e10313aa  mov      x1, x19
VA 0x40C90A14: 683200b9  str      w8, [x19, #0x30]
VA 0x40C90A18: f37bc1a8  ldp      x19, x30, [sp], #0x10
VA 0x40C90A1C: 40001fd6  br       x2
```

Job record layout (all offsets proven by writer/reader pairs in §4):

| off | type | meaning | evidence |
|---:|---|---|---|
| +0x00 | u32 | queue/state id (`2` for NP2K) | `ldr w11,[x19]` @ `VA 0x40C909B8`; index into `0xA2E7E6D0 + id*0x998` |
| +0x08 | u32 | opcode (0x1D / 0x1F / 0x20) | read by `0x40FE8708` |
| +0x10 | u64 | parameter block | `str x21,[x24,#0x408]` (0x1F), `str x20,[x24,#0x5d0]` (0x20), `str x21,[x23,#0x3c0]` (0x1D) |
| +0x18 | u64 | secondary block (= param+0x40) | `str x11,[x24,#0x410]` (0x1F), `str x11,[x24,#0x5d8]` (0x20) |
| +0x20 | u32 | lane/priority (`0`) | `ldr w10,[x19,#0x20]` @ `VA 0x40C909C0` |
| +0x28 | u64 | completion callback | `str x9,[x24,#0x420]` (0x1F), `str x9,[x24,#0x5e8]` (0x20) |
| +0x30 | u32 | status (set to `0x10000000` on failed submit) | `str w8,[x19,#0x30]` @ `VA 0x40C90A14` |

Queue address: `0xA2E7E6D0 + id*0x998 + lane*0x180 + 0x500`
(`madd x0,x11,x8,x9` with `w8=0x998` / `madd x8,x10,x8,x0` with `w8=0x180` / `add x1,x8,#0x500`,
`VA 0x40C909D0`…`0x40C909EC`), then `0x40C90A20` →
`0x40C7AC78` / `0x40C7ADCC` / `0x40C00348` (kick). If the kick fails,
`job->status = 0x10000000` and the completion callback is invoked
**synchronously** as `cb(0x42180003, job)` (`VA 0x40C90A00`…`0x40C90A1C`). [A]

### 3.2 Completion/IRQ consumer `0x40FE86F8`


**0x40FE86F8 — completion callback; the only reader of global+0x5B0 / global+0x770**

```
VA 0x40FE86F8: 68008052  mov      w8, #3
VA 0x40FE86FC: 0843a872  movk     w8, #0x4218, lsl #16
VA 0x40FE8700: 1f00086b  cmp      w0, w8
VA 0x40FE8704: 41020054  b.ne     #0x40fe874c
VA 0x40FE8708: 280840b9  ldr      w8, [x1, #8]
VA 0x40FE870C: 1f810071  cmp      w8, #0x20
VA 0x40FE8710: 00020054  b.eq     #0x40fe8750
VA 0x40FE8714: 1f7d0071  cmp      w8, #0x1f
VA 0x40FE8718: e0020054  b.eq     #0x40fe8774
VA 0x40FE871C: 1f750071  cmp      w8, #0x1d
VA 0x40FE8720: 61010054  b.ne     #0x40fe874c
VA 0x40FE8724: 08bd83d2  mov      x8, #0x1de8
VA 0x40FE8728: 213040b9  ldr      w1, [x1, #0x30]
VA 0x40FE872C: a877a0f2  movk     x8, #0x3bd, lsl #16
VA 0x40FE8730: 4801c0f2  movk     x8, #0xa, lsl #32
VA 0x40FE8734: 0800e0f2  movk     x8, #0, lsl #48
VA 0x40FE8738: 29008252  mov      w9, #0x1001
VA 0x40FE873C: c982a072  movk     w9, #0x416, lsl #16
VA 0x40FE8740: 02f541f9  ldr      x2, [x8, #0x3e8]
VA 0x40FE8744: 203d0011  add      w0, w9, #0xf
VA 0x40FE8748: 40001fd6  br       x2
VA 0x40FE874C: c0035fd6  ret      
VA 0x40FE8750: 08bd83d2  mov      x8, #0x1de8
VA 0x40FE8754: 210c40f9  ldr      x1, [x1, #0x18]
VA 0x40FE8758: a877a0f2  movk     x8, #0x3bd, lsl #16
VA 0x40FE875C: 4801c0f2  movk     x8, #0xa, lsl #32
VA 0x40FE8760: 0800e0f2  movk     x8, #0, lsl #48
VA 0x40FE8764: 20008252  mov      w0, #0x1001
VA 0x40FE8768: c082a072  movk     w0, #0x416, lsl #16
VA 0x40FE876C: 02b943f9  ldr      x2, [x8, #0x770]
VA 0x40FE8770: 40001fd6  br       x2
VA 0x40FE8774: 08bd83d2  mov      x8, #0x1de8
VA 0x40FE8778: 210c40f9  ldr      x1, [x1, #0x18]
VA 0x40FE877C: a877a0f2  movk     x8, #0x3bd, lsl #16
VA 0x40FE8780: 4801c0f2  movk     x8, #0xa, lsl #32
VA 0x40FE8784: 0800e0f2  movk     x8, #0, lsl #48
VA 0x40FE8788: 29008252  mov      w9, #0x1001
VA 0x40FE878C: c982a072  movk     w9, #0x416, lsl #16
VA 0x40FE8790: 02d942f9  ldr      x2, [x8, #0x5b0]
VA 0x40FE8794: 20050011  add      w0, w9, #1
VA 0x40FE8798: 40001fd6  br       x2
VA 0x40FE879C: c0035fd6  ret      
```

This is the requested "completion/IRQ/consumer path". It is a 3-way switch on
`job->cmd` (`ldr w8,[x1,#8]` @ `VA 0x40FE8708`):

| cmd | payload passed | event code | handler | exact load | exact branch |
|---:|---|---|---|---|---|
| 0x20 | `[job+0x18]` | `0x4161001` | `[0xA3BD1DE8+0x770]` | `VA 0x40FE876C: 02b943f9  ldr x2,[x8,#0x770]` | `VA 0x40FE8770: 40001fd6  br x2` |
| 0x1F | `[job+0x18]` | `0x4161002` | `[0xA3BD1DE8+0x5B0]` | `VA 0x40FE8790: 02d942f9  ldr x2,[x8,#0x5b0]` | `VA 0x40FE8798: 40001fd6  br x2` |
| 0x1D | `[job+0x30]` (status) | `0x4161010` | `[0xA3BD1DE8+0x3E8]` | `VA 0x40FE8740: 02f541f9  ldr x2,[x8,#0x3e8]` | `VA 0x40FE8748: 40001fd6  br x2` |

with `x8 = 0xA3BD1DE8` (`mov x8,#0x1de8 / movk x8,#0x3bd,lsl#16 /
movk x8,#0xa,lsl#32`, `VA 0x40FE8750`).

> **Correction of a common assumption.** `+0x5B0` and `+0x770` are *not*
> offsets in a per-stream "ctx"; they are fields of one global NP2K control
> block whose base is the absolute constant **`0xA3BD1DE8`**. The writes are
> `VA 0x40FE74E0: 13db02f9  str x19,[x24,#0x5b0]` (0x1F) and
> `VA 0x40FE7C94: 13bb03f9  str x19,[x24,#0x770]` (0x20), both with
> `x24 = 0xA3BD1DE8`, `x19` = the builder's **2nd argument** = `0x40FEB41C`. [A]

Both handlers are the same function `0x40FEB41C`, an event/state dispatcher. Its
prologue (`VA 0x40FEB41C`) and the 8-entry event jump table at
`0x44005140` route:

| event | target | what it does |
|---|---|---|
| `0x4161001` (cmd 0x20 done) | `0x40FEB46C` | `0x40FE8D1C(0x18,0,0,0)` then `0x40D2BC8C(0xA3BD25D0+0x1D8, 8)` |
| `0x4161002` (cmd 0x1F done) | `0x40FEB6D8` | `0x40FE8D1C(0x19,0,0,0)` then `0x40D2BC8C(0xA3BD25D0+0x1D8, 0x20)` |
| `0x4161010` (cmd 0x1D done) | `0x40FEB774` | clears `0xA3BD25D0+0x15C8`, then `0x40FEB868` |


**0x40FEB46C — 0x4161001 handler (cmd 0x20 complete)**

```
VA 0x40FEB46C: e0071d32  mov      w0, #0x18
VA 0x40FEB470: e1031f2a  mov      w1, wzr
VA 0x40FEB474: e2031f2a  mov      w2, wzr
VA 0x40FEB478: e3031f2a  mov      w3, wzr
VA 0x40FEB47C: 28f6ff97  bl       #0x40fe8d1c
VA 0x40FEB480: 08ba84d2  mov      x8, #0x25d0
VA 0x40FEB484: a877a0f2  movk     x8, #0x3bd, lsl #16
VA 0x40FEB488: 4801c0f2  movk     x8, #0xa, lsl #32
VA 0x40FEB48C: 0800e0f2  movk     x8, #0, lsl #48
VA 0x40FEB490: 00610791  add      x0, x8, #0x1d8
VA 0x40FEB494: e1031d32  mov      w1, #8
VA 0x40FEB498: f37bc1a8  ldp      x19, x30, [sp], #0x10
```

**0x40FEB6D8 — 0x4161002 handler (cmd 0x1F complete)**

```
VA 0x40FEB6D8: 20038052  mov      w0, #0x19
VA 0x40FEB6DC: e1031f2a  mov      w1, wzr
VA 0x40FEB6E0: e2031f2a  mov      w2, wzr
VA 0x40FEB6E4: e3031f2a  mov      w3, wzr
VA 0x40FEB6E8: 8df5ff97  bl       #0x40fe8d1c
VA 0x40FEB6EC: 08ba84d2  mov      x8, #0x25d0
VA 0x40FEB6F0: a877a0f2  movk     x8, #0x3bd, lsl #16
VA 0x40FEB6F4: 4801c0f2  movk     x8, #0xa, lsl #32
VA 0x40FEB6F8: 0800e0f2  movk     x8, #0, lsl #48
VA 0x40FEB6FC: 00610791  add      x0, x8, #0x1d8
VA 0x40FEB700: e1031b32  mov      w1, #0x20
VA 0x40FEB704: f37bc1a8  ldp      x19, x30, [sp], #0x10
```

**0x40FEB774 — 0x4161010 handler (cmd 0x1D complete)**

```
VA 0x40FEB774: c10600b4  cbz      x1, #0x40feb84c
VA 0x40FEB778: 08ba84d2  mov      x8, #0x25d0
VA 0x40FEB77C: a877a0f2  movk     x8, #0x3bd, lsl #16
VA 0x40FEB780: 4801c0f2  movk     x8, #0xa, lsl #32
VA 0x40FEB784: 0800e0f2  movk     x8, #0, lsl #48
VA 0x40FEB788: 09b98252  mov      w9, #0x15c8
```

**The payload (`x1` = `param+0x40`) is never dereferenced by these handlers.**
`x1` is not read at all in `0x40FEB46C` / `0x40FEB6D8` / `0x40FEB774`; only
`x1 == 0` is tested at `VA 0x40FEB774: c10600b4 cbz x1,#0x40feb84c`. The
completion path therefore only *signals* a wait-queue and posts the next state;
the actual result consumption happens elsewhere (see §7.4). [A]

---

## 4. The 0x1F builder (animal pipeline)

> Note on addresses: the published "0x1F builder @ 0x40FE74F4" is the
> **shared tail**. The function entry is **`0x40FE73C8`**; `0x40FE74F4` is the
> point where both the "re-arm" path and the "allocate" path converge to fill
> the job record and submit. Both are listed in full below.

### 4.1 Entry, re-arm path (mode == 1) and convergence


**0x40FE73C8 — 0x1F builder entry + mode==1 're-arm' path**

```
VA 0x40FE73C8: ff4301d1  sub      sp, sp, #0x50
VA 0x40FE73CC: f96301a9  stp      x25, x24, [sp, #0x10]
VA 0x40FE73D0: f75b02a9  stp      x23, x22, [sp, #0x20]
VA 0x40FE73D4: f55303a9  stp      x21, x20, [sp, #0x30]
VA 0x40FE73D8: f37b04a9  stp      x19, x30, [sp, #0x40]
VA 0x40FE73DC: 18bd83d2  mov      x24, #0x1de8
VA 0x40FE73E0: b877a0f2  movk     x24, #0x3bd, lsl #16
VA 0x40FE73E4: 5801c0f2  movk     x24, #0xa, lsl #32
VA 0x40FE73E8: f30301aa  mov      x19, x1
VA 0x40FE73EC: 1800e0f2  movk     x24, #0, lsl #48
VA 0x40FE73F0: f40300aa  mov      x20, x0
VA 0x40FE73F4: 5f040071  cmp      w2, #1
VA 0x40FE73F8: 02f303b9  str      w2, [x24, #0x3f0]
VA 0x40FE73FC: a1080054  b.ne     #0x40fe7510
VA 0x40FE7400: 190340f9  ldr      x25, [x24]
VA 0x40FE7404: 08b08952  mov      w8, #0x4d80
VA 0x40FE7408: 0807a072  movk     w8, #0x38, lsl #16
VA 0x40FE740C: 3603088b  add      x22, x25, x8
VA 0x40FE7410: e00316aa  mov      x0, x22
VA 0x40FE7414: db7c0694  bl       #0x41186780
VA 0x40FE7418: 08b88952  mov      w8, #0x4dc0
VA 0x40FE741C: 0807a072  movk     w8, #0x38, lsl #16
VA 0x40FE7420: 3703088b  add      x23, x25, x8
VA 0x40FE7424: f50300aa  mov      x21, x0
VA 0x40FE7428: 89b18952  mov      w9, #0x4d8c
VA 0x40FE742C: 0ab98952  mov      w10, #0x4dc8
VA 0x40FE7430: ff0200f9  str      xzr, [x23]
VA 0x40FE7434: 0bbb8952  mov      w11, #0x4dd8
VA 0x40FE7438: 8e0e40f9  ldr      x14, [x20, #0x18]
VA 0x40FE743C: 0907a072  movk     w9, #0x38, lsl #16
VA 0x40FE7440: e8070032  mov      w8, #3
VA 0x40FE7444: 0a07a072  movk     w10, #0x38, lsl #16
VA 0x40FE7448: 0b07a072  movk     w11, #0x38, lsl #16
VA 0x40FE744C: ac020291  add      x12, x21, #0x80
VA 0x40FE7450: 286b2978  strh     w8, [x25, x9]
VA 0x40FE7454: ad020691  add      x13, x21, #0x180
VA 0x40FE7458: 09b18952  mov      w9, #0x4d88
VA 0x40FE745C: 2c6b2af8  str      x12, [x25, x10]
VA 0x40FE7460: 0907a072  movk     w9, #0x38, lsl #16
VA 0x40FE7464: 2d6b2bf8  str      x13, [x25, x11]
VA 0x40FE7468: 4bb18952  mov      w11, #0x4d8a
VA 0x40FE746C: c86d4079  ldrh     w8, [x14, #0x36]
VA 0x40FE7470: 0b07a072  movk     w11, #0x38, lsl #16
VA 0x40FE7474: ca714079  ldrh     w10, [x14, #0x38]
VA 0x40FE7478: cdb18952  mov      w13, #0x4d8e
VA 0x40FE747C: cc514079  ldrh     w12, [x14, #0x28]
VA 0x40FE7480: 0d07a072  movk     w13, #0x38, lsl #16
VA 0x40FE7484: ce2940f9  ldr      x14, [x14, #0x50]
VA 0x40FE7488: e1031c32  mov      w1, #0x10
VA 0x40FE748C: 286b2978  strh     w8, [x25, x9]
VA 0x40FE7490: 08ba8952  mov      w8, #0x4dd0
VA 0x40FE7494: 2a6b2b78  strh     w10, [x25, x11]
VA 0x40FE7498: 0abc8952  mov      w10, #0x4de0
VA 0x40FE749C: 0807a072  movk     w8, #0x38, lsl #16
VA 0x40FE74A0: 2c6b2d78  strh     w12, [x25, x13]
VA 0x40FE74A4: e9031832  mov      w9, #0x100
VA 0x40FE74A8: ce0200f9  str      x14, [x22]
VA 0x40FE74AC: 0a07a072  movk     w10, #0x38, lsl #16
VA 0x40FE74B0: e00316aa  mov      x0, x22
VA 0x40FE74B4: 296b28f8  str      x9, [x25, x8]
VA 0x40FE74B8: 296b2af8  str      x9, [x25, x10]
VA 0x40FE74BC: ff10f597  bl       #0x40d2b8b8
VA 0x40FE74C0: 01058052  mov      w1, #0x28
VA 0x40FE74C4: e00317aa  mov      x0, x23
VA 0x40FE74C8: 4011f597  bl       #0x40d2b9c8
VA 0x40FE74CC: 09df90d2  mov      x9, #0x86f8
VA 0x40FE74D0: 1f1b04b9  str      wzr, [x24, #0x418]
VA 0x40FE74D4: c91fa8f2  movk     x9, #0x40fe, lsl #16
VA 0x40FE74D8: 150702f9  str      x21, [x24, #0x408]
VA 0x40FE74DC: 0900c0f2  movk     x9, #0, lsl #32
VA 0x40FE74E0: 13db02f9  str      x19, [x24, #0x5b0]
VA 0x40FE74E4: e8031f32  mov      w8, #2
VA 0x40FE74E8: ea130032  mov      w10, #0x1f
VA 0x40FE74EC: ab020191  add      x11, x21, #0x40
VA 0x40FE74F0: 0900e0f2  movk     x9, #0, lsl #48
VA 0x40FE74F4: 08fb03b9  str      w8, [x24, #0x3f8]
```

Signature: `int build_1f(void *arg0 /*x0: stream record*/, void *arg1 /*x1*/, uint32_t mode /*w2*/)`.

* `VA 0x40FE73F8: 02f303b9  str w2,[x24,#0x3f0]` — mode stored in the global
  block (`0x3F0`). [A]
* `cmp w2,#1; b.ne 0x40FE7510` — **mode 1 uses pre-allocated buffers**
  (`x25 = [0xA3BD1DE8]`, region at `+0x384D80`), any other mode allocates. [A]
* mode 1 fills a fixed descriptor at `[0xA3BD1DE8]+0x384D80` with 16-bit
  fields taken from `[arg0+0x18]`, which is the **stream object**:
  `W = ldrh [obj+0x36]` → global+0x384D88, `H = ldrh [obj+0x38]` →
  global+0x384D8A, third dim `= ldrh [obj+0x28]` → global+0x384D8E, and
  `image_ptr = ldr [obj+0x50]` → global+0x384D80
  (`VA 0x40FE746C`…`VA 0x40FE74A8`). [A]
* two 64-bit lengths `0x100` are written at `+0x384DD0` and `+0x384DE0`,
  pointers `x21+0x80` / `x21+0x180` at `+0x384DC8` / `+0x384DD8`, and the
  descriptor is validated by `0x40D2B8B8(desc,0x10)` /
  `0x40D2B9C8(desc+0x40,0x28)`. [A]

### 4.2 Allocate path and the image descriptor (the `3 / ptr / W / H / 2` block)


**0x40FE7510 — 0x1F builder allocate path + shared tail 0x40FE74F4**

```
VA 0x40FE7510: 00cb42f9  ldr      x0, [x24, #0x590]
VA 0x40FE7514: 600000b4  cbz      x0, #0x40fe7520
VA 0x40FE7518: 22ccf297  bl       #0x40c9a5a0
VA 0x40FE751C: 1fcb02f9  str      xzr, [x24, #0x590]
VA 0x40FE7520: 00589152  mov      w0, #0x8ac0
VA 0x40FE7524: e000a072  movk     w0, #7, lsl #16
VA 0x40FE7528: e1030032  mov      w1, #1
VA 0x40FE752C: 98cbf297  bl       #0x40c9a38c
VA 0x40FE7530: 150c40f9  ldr      x21, [x0, #0x18]
VA 0x40FE7534: 02158052  mov      w2, #0xa8
VA 0x40FE7538: 00cb02f9  str      x0, [x24, #0x590]
VA 0x40FE753C: e1031f2a  mov      w1, wzr
VA 0x40FE7540: 16c31091  add      x22, x24, #0x430
VA 0x40FE7544: e00315aa  mov      x0, x21
VA 0x40FE7548: 7e4d0a94  bl       #0x4127ab40
VA 0x40FE754C: 880e40f9  ldr      x8, [x20, #0x18]
VA 0x40FE7550: 8b5c8052  mov      w11, #0x2e4
VA 0x40FE7554: e1031f2a  mov      w1, wzr
VA 0x40FE7558: 096dc079  ldrsh    w9, [x8, #0x36]
VA 0x40FE755C: 0a71c079  ldrsh    w10, [x8, #0x38]
VA 0x40FE7560: 082940f9  ldr      x8, [x8, #0x50]
VA 0x40FE7564: 2001271e  fmov     s0, w9
VA 0x40FE7568: 893a40b9  ldr      w9, [x20, #0x38]
VA 0x40FE756C: a80600f9  str      x8, [x21, #8]
VA 0x40FE7570: 3f150071  cmp      w9, #5
VA 0x40FE7574: 095d8052  mov      w9, #0x2e8
VA 0x40FE7578: 401d0c4e  mov      v0.s[1], w10
VA 0x40FE757C: ea070032  mov      w10, #3
VA 0x40FE7580: 34018b1a  csel     w20, w9, w11, eq
VA 0x40FE7584: e003142a  mov      w0, w20
VA 0x40FE7588: aa0200b9  str      w10, [x21]
VA 0x40FE758C: ea031f32  mov      w10, #2
VA 0x40FE7590: a00a00fd  str      d0, [x21, #0x10]
VA 0x40FE7594: aa1a00b9  str      w10, [x21, #0x18]
VA 0x40FE7598: a7cff297  bl       #0x40c9b434
VA 0x40FE759C: 0a188f52  mov      w10, #0x78c0
VA 0x40FE75A0: 143304b9  str      w20, [x24, #0x430]
VA 0x40FE75A4: e90f1532  mov      w9, #0x7800
VA 0x40FE75A8: a01e00b9  str      w0, [x21, #0x1c]
VA 0x40FE75AC: aa020a8b  add      x10, x21, x10
VA 0x40FE75B0: a8020391  add      x8, x21, #0xc0
VA 0x40FE75B4: a95200b9  str      w9, [x21, #0x50]
VA 0x40FE75B8: 09389152  mov      w9, #0x89c0
VA 0x40FE75BC: aa2e00f9  str      x10, [x21, #0x58]
VA 0x40FE75C0: 0ab98ad2  mov      x10, #0x55c8
VA 0x40FE75C4: c900a072  movk     w9, #6, lsl #16
VA 0x40FE75C8: a82600f9  str      x8, [x21, #0x48]
VA 0x40FE75CC: 0a80a8f2  movk     x10, #0x4400, lsl #16
VA 0x40FE75D0: a902098b  add      x9, x21, x9
VA 0x40FE75D4: 0a00c0f2  movk     x10, #0, lsl #32
VA 0x40FE75D8: 0a00e0f2  movk     x10, #0, lsl #48
VA 0x40FE75DC: 0c188f52  mov      w12, #0x78c0
VA 0x40FE75E0: a94600f9  str      x9, [x21, #0x88]
VA 0x40FE75E4: 0e189152  mov      w14, #0x88c0
VA 0x40FE75E8: 09589152  mov      w9, #0x8ac0
VA 0x40FE75EC: 400140fd  ldr      d0, [x10]
VA 0x40FE75F0: cc00a072  movk     w12, #6, lsl #16
VA 0x40FE75F4: ce00a072  movk     w14, #6, lsl #16
VA 0x40FE75F8: e8031832  mov      w8, #0x100
VA 0x40FE75FC: c900a072  movk     w9, #6, lsl #16
VA 0x40FE7600: eb070f32  mov      w11, #0x60000
VA 0x40FE7604: ac020c8b  add      x12, x21, x12
VA 0x40FE7608: a88200b9  str      w8, [x21, #0x80]
VA 0x40FE760C: ed031432  mov      w13, #0x1000
VA 0x40FE7610: a89200b9  str      w8, [x21, #0x90]
VA 0x40FE7614: ae020e8b  add      x14, x21, x14
VA 0x40FE7618: ab6200b9  str      w11, [x21, #0x60]
VA 0x40FE761C: a902098b  add      x9, x21, x9
VA 0x40FE7620: ac3600f9  str      x12, [x21, #0x68]
VA 0x40FE7624: ea031032  mov      w10, #0x10000
VA 0x40FE7628: ad7200b9  str      w13, [x21, #0x70]
VA 0x40FE762C: 08431291  add      x8, x24, #0x490
VA 0x40FE7630: ae3e00f9  str      x14, [x21, #0x78]
VA 0x40FE7634: a94e00f9  str      x9, [x21, #0x98]
VA 0x40FE7638: 09631691  add      x9, x24, #0x598
VA 0x40FE763C: aaa200b9  str      w10, [x21, #0xa0]
VA 0x40FE7640: e0031f2a  mov      w0, wzr
VA 0x40FE7644: 002302fd  str      d0, [x24, #0x440]
VA 0x40FE7648: c00e084e  dup      v0.2d, x22
VA 0x40FE764C: 082702f9  str      x8, [x24, #0x448]
VA 0x40FE7650: 28008252  mov      w8, #0x1001
VA 0x40FE7654: 6840a872  movk     w8, #0x4203, lsl #16
VA 0x40FE7658: 092b02f9  str      x9, [x24, #0x450]
VA 0x40FE765C: 151f02f9  str      x21, [x24, #0x438]
VA 0x40FE7660: 133b02f9  str      x19, [x24, #0x470]
VA 0x40FE7664: 13631191  add      x19, x24, #0x458
VA 0x40FE7668: 087b04b9  str      w8, [x24, #0x478]
VA 0x40FE766C: e003803d  str      q0, [sp]
VA 0x40FE7670: e80740f9  ldr      x8, [sp, #8]
VA 0x40FE7674: 084702f9  str      x8, [x24, #0x488]
VA 0x40FE7678: e80340f9  ldr      x8, [sp]
VA 0x40FE767C: 084302f9  str      x8, [x24, #0x480]
VA 0x40FE7680: 8a89f297  bl       #0x40c89ca8
VA 0x40FE7684: e10313aa  mov      x1, x19
VA 0x40FE7688: 5c89f297  bl       #0x40c89bf8
VA 0x40FE768C: f37b44a9  ldp      x19, x30, [sp, #0x40]
VA 0x40FE7690: f55343a9  ldp      x21, x20, [sp, #0x30]
VA 0x40FE7694: f75b42a9  ldp      x23, x22, [sp, #0x20]
VA 0x40FE7698: f96341a9  ldp      x25, x24, [sp, #0x10]
VA 0x40FE769C: e0030032  mov      w0, #1
VA 0x40FE76A0: ff430191  add      sp, sp, #0x50
VA 0x40FE76A4: c0035fd6  ret      
VA 0x40FE76A8: ff8302d1  sub      sp, sp, #0xa0
VA 0x40FE76AC: e82300fd  str      d8, [sp, #0x40]
VA 0x40FE76B0: fc2700f9  str      x28, [sp, #0x48]
VA 0x40FE76B4: fb6b05a9  stp      x27, x26, [sp, #0x50]
VA 0x40FE76B8: f96306a9  stp      x25, x24, [sp, #0x60]
VA 0x40FE76BC: f75b07a9  stp      x23, x22, [sp, #0x70]
VA 0x40FE76C0: f55308a9  stp      x21, x20, [sp, #0x80]
VA 0x40FE76C4: f37b09a9  stp      x19, x30, [sp, #0x90]
VA 0x40FE76C8: 16bd83d2  mov      x22, #0x1de8
VA 0x40FE76CC: b677a0f2  movk     x22, #0x3bd, lsl #16
VA 0x40FE76D0: 5601c0f2  movk     x22, #0xa, lsl #32
VA 0x40FE76D4: 1600e0f2  movk     x22, #0, lsl #48
VA 0x40FE76D8: f30300aa  mov      x19, x0
VA 0x40FE76DC: c8f243b9  ldr      w8, [x22, #0x3f0]
VA 0x40FE76E0: 1f050071  cmp      w8, #1
VA 0x40FE76E4: 41120054  b.ne     #0x40fe792c
VA 0x40FE76E8: d50a42f9  ldr      x21, [x22, #0x410]
VA 0x40FE76EC: ad024079  ldrh     w13, [x21]
VA 0x40FE76F0: b70640f9  ldr      x23, [x21, #8]
VA 0x40FE76F4: cd0a0034  cbz      w13, #0x40fe784c
```

Decoded: this is where the claim
`param+0x00=3, +0x08=ptr, +0x10=W, +0x14=H, +0x18=2` can be **verified**.
It is true — but of the **inner image descriptor** (`x21`), not of the job
parameter block at `0xA3BD2218`:

| off | instruction | value |
|---:|---|---|
| +0x00 | `VA 0x40FE7588: aa0200b9  str w10,[x21]` (`w10=3`) | **3** |
| +0x08 | `VA 0x40FE756C: a80600f9  str x8,[x21,#8]` (`x8=[obj+0x50]`) | **image buffer pointer** |
| +0x10 | `VA 0x40FE7590: a00a00fd  str d0,[x21,#0x10]` with `fmov s0,w9` / `mov v0.s[1],w10` (`w9=ldrsh [obj+0x36]`, `w10=ldrsh [obj+0x38]`) | **W = s32(obj+0x36), H = s32(obj+0x38)** |
| +0x18 | `VA 0x40FE7594: aa1a00b9  str w10,[x21,#0x18]` (`w10=2`) | **2** |
| +0x1C | `VA 0x40FE75A8: a01e00b9  str w0,[x21,#0x1c]` | return of `0x40C9B434(type)` — an opaque handle |

and the six `{ptr,len}` pairs that follow (all inside the same
`0x78AC0`-byte allocation, everything memset to 0 over the first `0xA8`
bytes):

| off | ptr | len | len meaning |
|---:|---|---:|---|
| +0x48 | `x21+0xC0` | `0x7800` | first scratch/plane |
| +0x58 | `x21+0x78C0` | `0x60000` | 393,216 B |
| +0x68 | `x21+0x678C0` | `0x1000` | 4,096 B |
| +0x78 | `x21+0x688C0` | `0x100` | 256 B |
| +0x88 | `x21+0x689C0` | `0x100` | 256 B |
| +0x98 | `x21+0x68AC0` | `0x10000` | 65,536 B |

Total `0x78AC0` = `0xC0 + 0x7800 + 0x60000 + 0x1000 + 0x100 + 0x100 + 0x10000`. [A]

The **job parameter block** (at `0xA3BD1DE8+0x430` = `0xA3BD2218`) is a
different, 0x58-byte structure:

| off | value written | instruction |
|---:|---|---|
| +0x00 | `0x2E4` (mode≠5) or `0x2E8` (mode==5) | `VA 0x40FE75A0: 143304b9  str w20,[x24,#0x430]` with `csel w20,w9,w11,eq` (`w9=0x2e8`, `w11=0x2e4`) @ `VA 0x40FE7580` |
| +0x08 | `&image_descriptor` (`x21`) | `VA 0x40FE765C: 151f02f9  str x21,[x24,#0x438]` |
| +0x10 | `1000` (u64) | `VA 0x40FE7644: 002302fd  str d0,[x24,#0x440]`, `d0` loaded from `0x440055C8` = `0x3E8` |
| +0x18 | `0xA3BD2278` (= base+0x490) | `VA 0x40FE764C: 082702f9  str x8,[x24,#0x448]` |
| +0x20 | `0xA3BD2380` (= base+0x598) | `VA 0x40FE7658: 092b02f9  str x9,[x24,#0x450]` |
| +0x40 | **arg1** (`0x40FEB41C`) | `VA 0x40FE7660: 133b02f9  str x19,[x24,#0x470]` |
| +0x48 | `0x42031001` | `VA 0x40FE7668: 087b04b9  str w8,[x24,#0x478]` |
| +0x50 | `param` (self) | `VA 0x40FE7678/0x40FE7688` via `dup v0.2d,x22` |
| +0x58 | `param` (self) | same |

and the **job record** at `0xA3BD1DE8+0x3F8` = `0xA3BD21E0`:

| off | value | instruction |
|---:|---|---|
| +0x00 | `2` | `VA 0x40FE74F4: 08fb03b9  str w8,[x24,#0x3f8]` (`w8=2`) |
| +0x08 | `0x1F` | `VA 0x40FE74FC: 0a0304b9  str w10,[x24,#0x400]` (`w10=0x1f`) |
| +0x10 | `param` | `VA 0x40FE74D8: 150702f9  str x21,[x24,#0x408]` |
| +0x18 | `param+0x40` | `VA 0x40FE7500: 0b0b02f9  str x11,[x24,#0x410]` (`x11=x21+0x40`) |
| +0x20 | `0` | `VA 0x40FE74D0: 1f1b04b9  str wzr,[x24,#0x418]` |
| +0x28 | `0x40FE86F8` | `VA 0x40FE7504: 091302f9  str x9,[x24,#0x420]` |
| — | submit | `VA 0x40FE7508: 28a5f297  bl #0x40c909a8` |

`ret 1` at `VA 0x40FE769C`…`0x40FE76A4`.

> **`param+0x40` is a callback triple, not output buffers.** It is
> `{ handler = arg1 = 0x40FEB41C ; tag = 0x42031001 ; self ; self }`.
> It is handed to the completion dispatcher as the message payload and then
> ignored (§3.2). [A]

---

## 5. The 0x20 builder (vehicle pipeline)


**0x40FE7B84 — 0x20 builder entry + mode==1 path**

```
VA 0x40FE7B84: ff4301d1  sub      sp, sp, #0x50
VA 0x40FE7B88: f96301a9  stp      x25, x24, [sp, #0x10]
VA 0x40FE7B8C: f75b02a9  stp      x23, x22, [sp, #0x20]
VA 0x40FE7B90: f55303a9  stp      x21, x20, [sp, #0x30]
VA 0x40FE7B94: f37b04a9  stp      x19, x30, [sp, #0x40]
VA 0x40FE7B98: 18bd83d2  mov      x24, #0x1de8
VA 0x40FE7B9C: b877a0f2  movk     x24, #0x3bd, lsl #16
VA 0x40FE7BA0: 5801c0f2  movk     x24, #0xa, lsl #32
VA 0x40FE7BA4: f30301aa  mov      x19, x1
VA 0x40FE7BA8: 1800e0f2  movk     x24, #0, lsl #48
VA 0x40FE7BAC: f50300aa  mov      x21, x0
VA 0x40FE7BB0: 5f040071  cmp      w2, #1
VA 0x40FE7BB4: 02bb05b9  str      w2, [x24, #0x5b8]
VA 0x40FE7BB8: 61080054  b.ne     #0x40fe7cc4
VA 0x40FE7BBC: 190340f9  ldr      x25, [x24]
VA 0x40FE7BC0: 36174e91  add      x22, x25, #0x385, lsl #12
VA 0x40FE7BC4: e00316aa  mov      x0, x22
VA 0x40FE7BC8: ee7a0694  bl       #0x41186780
VA 0x40FE7BCC: 08088a52  mov      w8, #0x5040
VA 0x40FE7BD0: 0807a072  movk     w8, #0x38, lsl #16
VA 0x40FE7BD4: 3703088b  add      x23, x25, x8
VA 0x40FE7BD8: f40300aa  mov      x20, x0
VA 0x40FE7BDC: 89018a52  mov      w9, #0x500c
VA 0x40FE7BE0: 0a098a52  mov      w10, #0x5048
VA 0x40FE7BE4: ff0200f9  str      xzr, [x23]
VA 0x40FE7BE8: 0b0b8a52  mov      w11, #0x5058
VA 0x40FE7BEC: ae0e40f9  ldr      x14, [x21, #0x18]
VA 0x40FE7BF0: 0907a072  movk     w9, #0x38, lsl #16
VA 0x40FE7BF4: e8070032  mov      w8, #3
VA 0x40FE7BF8: 0a07a072  movk     w10, #0x38, lsl #16
VA 0x40FE7BFC: 0b07a072  movk     w11, #0x38, lsl #16
VA 0x40FE7C00: 8c020291  add      x12, x20, #0x80
VA 0x40FE7C04: 286b2978  strh     w8, [x25, x9]
VA 0x40FE7C08: 8d020691  add      x13, x20, #0x180
VA 0x40FE7C0C: 09018a52  mov      w9, #0x5008
VA 0x40FE7C10: 2c6b2af8  str      x12, [x25, x10]
VA 0x40FE7C14: 0907a072  movk     w9, #0x38, lsl #16
VA 0x40FE7C18: 2d6b2bf8  str      x13, [x25, x11]
VA 0x40FE7C1C: 4b018a52  mov      w11, #0x500a
VA 0x40FE7C20: c86d4079  ldrh     w8, [x14, #0x36]
VA 0x40FE7C24: 0b07a072  movk     w11, #0x38, lsl #16
VA 0x40FE7C28: ca714079  ldrh     w10, [x14, #0x38]
VA 0x40FE7C2C: cd018a52  mov      w13, #0x500e
VA 0x40FE7C30: cc514079  ldrh     w12, [x14, #0x28]
VA 0x40FE7C34: 0d07a072  movk     w13, #0x38, lsl #16
VA 0x40FE7C38: ce2940f9  ldr      x14, [x14, #0x50]
VA 0x40FE7C3C: e1031c32  mov      w1, #0x10
VA 0x40FE7C40: 286b2978  strh     w8, [x25, x9]
VA 0x40FE7C44: 080a8a52  mov      w8, #0x5050
VA 0x40FE7C48: 2a6b2b78  strh     w10, [x25, x11]
VA 0x40FE7C4C: 0a0c8a52  mov      w10, #0x5060
VA 0x40FE7C50: 0807a072  movk     w8, #0x38, lsl #16
VA 0x40FE7C54: 2c6b2d78  strh     w12, [x25, x13]
VA 0x40FE7C58: e9031832  mov      w9, #0x100
VA 0x40FE7C5C: ce0200f9  str      x14, [x22]
VA 0x40FE7C60: 0a07a072  movk     w10, #0x38, lsl #16
```

**0x40FE7CB0 — 0x20 builder allocate path + shared tail**

```
VA 0x40FE7CB0: 0acb05b9  str      w10, [x24, #0x5c8]
VA 0x40FE7CB4: 0bef02f9  str      x11, [x24, #0x5d8]
VA 0x40FE7CB8: 09f702f9  str      x9, [x24, #0x5e8]
VA 0x40FE7CBC: 3ba3f297  bl       #0x40c909a8
VA 0x40FE7CC0: 63000014  b        #0x40fe7e4c
VA 0x40FE7CC4: 00af43f9  ldr      x0, [x24, #0x758]
VA 0x40FE7CC8: 600000b4  cbz      x0, #0x40fe7cd4
VA 0x40FE7CCC: 35caf297  bl       #0x40c9a5a0
VA 0x40FE7CD0: 1faf03f9  str      xzr, [x24, #0x758]
VA 0x40FE7CD4: 00588f52  mov      w0, #0x7ac0
VA 0x40FE7CD8: e000a072  movk     w0, #7, lsl #16
VA 0x40FE7CDC: e1030032  mov      w1, #1
VA 0x40FE7CE0: abc9f297  bl       #0x40c9a38c
VA 0x40FE7CE4: 140c40f9  ldr      x20, [x0, #0x18]
VA 0x40FE7CE8: 02158052  mov      w2, #0xa8
VA 0x40FE7CEC: 00af03f9  str      x0, [x24, #0x758]
VA 0x40FE7CF0: e1031f2a  mov      w1, wzr
VA 0x40FE7CF4: 16e31791  add      x22, x24, #0x5f8
VA 0x40FE7CF8: e00314aa  mov      x0, x20
VA 0x40FE7CFC: 914b0a94  bl       #0x4127ab40
VA 0x40FE7D00: a80e40f9  ldr      x8, [x21, #0x18]
VA 0x40FE7D04: cb5d8052  mov      w11, #0x2ee
VA 0x40FE7D08: aa3a40b9  ldr      w10, [x21, #0x38]
VA 0x40FE7D0C: e1031f2a  mov      w1, wzr
VA 0x40FE7D10: 096dc079  ldrsh    w9, [x8, #0x36]
VA 0x40FE7D14: 0c71c079  ldrsh    w12, [x8, #0x38]
VA 0x40FE7D18: 5f1d0071  cmp      w10, #7
VA 0x40FE7D1C: 082940f9  ldr      x8, [x8, #0x50]
VA 0x40FE7D20: 2001271e  fmov     s0, w9
VA 0x40FE7D24: 49608052  mov      w9, #0x302
VA 0x40FE7D28: 29018b1a  csel     w9, w9, w11, eq
VA 0x40FE7D2C: eb070032  mov      w11, #3
VA 0x40FE7D30: 880600f9  str      x8, [x20, #8]
VA 0x40FE7D34: 5f190071  cmp      w10, #6
VA 0x40FE7D38: 4a5e8052  mov      w10, #0x2f2
VA 0x40FE7D3C: 5501891a  csel     w21, w10, w9, eq
VA 0x40FE7D40: 8b0200b9  str      w11, [x20]
VA 0x40FE7D44: 801d0c4e  mov      v0.s[1], w12
VA 0x40FE7D48: eb031f32  mov      w11, #2
VA 0x40FE7D4C: e003152a  mov      w0, w21
VA 0x40FE7D50: 8b1a00b9  str      w11, [x20, #0x18]
VA 0x40FE7D54: 800a00fd  str      d0, [x20, #0x10]
VA 0x40FE7D58: b7cdf297  bl       #0x40c9b434
VA 0x40FE7D5C: 0a188d52  mov      w10, #0x68c0
VA 0x40FE7D60: 15fb05b9  str      w21, [x24, #0x5f8]
VA 0x40FE7D64: 09008d52  mov      w9, #0x6800
VA 0x40FE7D68: 801e00b9  str      w0, [x20, #0x1c]
VA 0x40FE7D6C: 8a020a8b  add      x10, x20, x10
VA 0x40FE7D70: 88020391  add      x8, x20, #0xc0
VA 0x40FE7D74: 895200b9  str      w9, [x20, #0x50]
VA 0x40FE7D78: 09388f52  mov      w9, #0x79c0
VA 0x40FE7D7C: 8a2e00f9  str      x10, [x20, #0x58]
VA 0x40FE7D80: 0ab98ad2  mov      x10, #0x55c8
VA 0x40FE7D84: c900a072  movk     w9, #6, lsl #16
VA 0x40FE7D88: 882600f9  str      x8, [x20, #0x48]
VA 0x40FE7D8C: 0a80a8f2  movk     x10, #0x4400, lsl #16
VA 0x40FE7D90: 8902098b  add      x9, x20, x9
VA 0x40FE7D94: 0a00c0f2  movk     x10, #0, lsl #32
VA 0x40FE7D98: 0a00e0f2  movk     x10, #0, lsl #48
VA 0x40FE7D9C: 0c188d52  mov      w12, #0x68c0
VA 0x40FE7DA0: 894600f9  str      x9, [x20, #0x88]
VA 0x40FE7DA4: 0e188f52  mov      w14, #0x78c0
VA 0x40FE7DA8: 09588f52  mov      w9, #0x7ac0
VA 0x40FE7DAC: 400140fd  ldr      d0, [x10]
VA 0x40FE7DB0: cc00a072  movk     w12, #6, lsl #16
VA 0x40FE7DB4: ce00a072  movk     w14, #6, lsl #16
VA 0x40FE7DB8: e8031832  mov      w8, #0x100
VA 0x40FE7DBC: c900a072  movk     w9, #6, lsl #16
VA 0x40FE7DC0: eb070f32  mov      w11, #0x60000
VA 0x40FE7DC4: 8c020c8b  add      x12, x20, x12
VA 0x40FE7DC8: 888200b9  str      w8, [x20, #0x80]
VA 0x40FE7DCC: ed031432  mov      w13, #0x1000
VA 0x40FE7DD0: 889200b9  str      w8, [x20, #0x90]
VA 0x40FE7DD4: 8e020e8b  add      x14, x20, x14
VA 0x40FE7DD8: 8b6200b9  str      w11, [x20, #0x60]
VA 0x40FE7DDC: 8902098b  add      x9, x20, x9
VA 0x40FE7DE0: 8c3600f9  str      x12, [x20, #0x68]
VA 0x40FE7DE4: ea031032  mov      w10, #0x10000
VA 0x40FE7DE8: 8d7200b9  str      w13, [x20, #0x70]
VA 0x40FE7DEC: 08631991  add      x8, x24, #0x658
VA 0x40FE7DF0: 8e3e00f9  str      x14, [x20, #0x78]
VA 0x40FE7DF4: 894e00f9  str      x9, [x20, #0x98]
VA 0x40FE7DF8: 09831d91  add      x9, x24, #0x760
VA 0x40FE7DFC: 8aa200b9  str      w10, [x20, #0xa0]
VA 0x40FE7E00: e0031f2a  mov      w0, wzr
VA 0x40FE7E04: 000703fd  str      d0, [x24, #0x608]
VA 0x40FE7E08: c00e084e  dup      v0.2d, x22
VA 0x40FE7E0C: 080b03f9  str      x8, [x24, #0x610]
VA 0x40FE7E10: 28808252  mov      w8, #0x1401
VA 0x40FE7E14: 6840a872  movk     w8, #0x4203, lsl #16
VA 0x40FE7E18: 090f03f9  str      x9, [x24, #0x618]
VA 0x40FE7E1C: 140303f9  str      x20, [x24, #0x600]
VA 0x40FE7E20: 131f03f9  str      x19, [x24, #0x638]
VA 0x40FE7E24: 13831891  add      x19, x24, #0x620
VA 0x40FE7E28: 084306b9  str      w8, [x24, #0x640]
VA 0x40FE7E2C: e003803d  str      q0, [sp]
VA 0x40FE7E30: e80740f9  ldr      x8, [sp, #8]
VA 0x40FE7E34: 082b03f9  str      x8, [x24, #0x650]
VA 0x40FE7E38: e80340f9  ldr      x8, [sp]
VA 0x40FE7E3C: 082703f9  str      x8, [x24, #0x648]
VA 0x40FE7E40: 7d88f297  bl       #0x40c8a034
VA 0x40FE7E44: e10313aa  mov      x1, x19
VA 0x40FE7E48: 4f88f297  bl       #0x40c89f84
VA 0x40FE7E4C: f37b44a9  ldp      x19, x30, [sp, #0x40]
VA 0x40FE7E50: f55343a9  ldp      x21, x20, [sp, #0x30]
VA 0x40FE7E54: f75b42a9  ldp      x23, x22, [sp, #0x20]
VA 0x40FE7E58: f96341a9  ldp      x25, x24, [sp, #0x10]
VA 0x40FE7E5C: e0030032  mov      w0, #1
VA 0x40FE7E60: ff430191  add      sp, sp, #0x50
```

Differences vs the 0x1F builder (everything else is the same shape) [A]:

| item | 0x1F (animal) | 0x20 (vehicle) |
|---|---|---|
| entry | `0x40FE73C8` | `0x40FE7B84` |
| global job record | `base+0x3F8` | `base+0x5C0` |
| job `+0x08` opcode | `0x1F` (`str w10,[x24,#0x400]`, `w10=0x1f`) | `0x20` (`str w10,[x24,#0x5c8]`, `w10=0x20`) |
| parameter block | `base+0x430` | `base+0x5F8` |
| `param+0x40` (callback) | `arg1`, tag `0x42031001` (`str w8,[x24,#0x478]`, `w8=0x42031001`) | `arg1`, tag `0x42031401` (`str w8,[x24,#0x640]`, `w8=0x42031401`) |
| `param+0x18` | `base+0x490` | `base+0x658` |
| `param+0x20` | `base+0x598` | `base+0x760` |
| type (`param+0x00`) | `0x2E4` (mode≠5) / `0x2E8` (mode==5) | `0x2EE` (else) / `0x2F2` (mode==6) / `0x302` (mode==7) |
| allocation | `0x78AC0` | `0x77AC0` |
| first `{ptr,len}` pair | `0x7800` | `0x6800` |
| call before submit | `0x40FE8D1C(5, 0x40FEB41C, mode, 0)` | `0x40FE8D1C(4, 0x40FEB41C, mode, 0)` |

Type selection for 0x20 is at `VA 0x40FE7D18`…`0x40FE7D3C`:
`cmp w10,#7; csel w9,w9,w11,eq` (`w9=0x302`, `w11=0x2ee`), then
`cmp w10,#6; csel w21,w10,w9,eq` (`w10=0x2f2`) — i.e.
`[frame+0x38] == 7 → 0x302`, `== 6 → 0x2F2`, else `0x2EE`. [A]

---

## 6. Callers — where the image pointer and W/H come from

### 6.1 The wrapper functions and the frame dispatcher

There are **no BL callers** of the builders; they are reached by tail branches
from two wrappers, which are themselves called from the per-frame state
machine `0x40FE9F8C`. [A]

| wrapper | target builder | arg0 passed | arg1 passed | mode |
|---|---|---|---|---|
| `0x40FEA40C` | `0x40FE73C8` (0x1F) | `ctx+0x29A8` | `0x40FEB41C` | `w2` from caller (0) |
| `0x40FEA340` | `0x40FE7B84` (0x20) | `ctx+0x29F8` | `0x40FEB41C` | `w2` from caller (0) |

Evidence: `VA 0x40FEA4D4: bdf3ff17  b #0x40fe73c8` and
`VA 0x40FEA408: dff5ff17  b #0x40fe7b84`, with
`mov x1,#0xb41c / movk x1,#0x40fe,lsl#16` (`VA 0x40FEA4B0`, `VA 0x40FEA3E4`).


**0x40FEA340 — wrapper that launches the 0x20 builder (fills ctx+0x29F8…)**

```
VA 0x40FEA340: f60f1df8  str      x22, [sp, #-0x30]!
VA 0x40FEA344: f55301a9  stp      x21, x20, [sp, #0x10]
VA 0x40FEA348: f37b02a9  stp      x19, x30, [sp, #0x20]
VA 0x40FEA34C: f40301aa  mov      x20, x1
VA 0x40FEA350: f50300aa  mov      x21, x0
VA 0x40FEA354: 88c20091  add      x8, x20, #0x30
VA 0x40FEA358: 890a40b9  ldr      w9, [x20, #8]
VA 0x40FEA35C: 0b418552  mov      w11, #0x2a08
VA 0x40FEA360: 8a4e40f9  ldr      x10, [x20, #0x98]
VA 0x40FEA364: f303022a  mov      w19, w2
VA 0x40FEA368: a80215f9  str      x8, [x21, #0x2a00]
VA 0x40FEA36C: a9fa29b9  str      w9, [x21, #0x29f8]
VA 0x40FEA370: 49418552  mov      w9, #0x2a0a
VA 0x40FEA374: 48714079  ldrh     w8, [x10, #0x38]
VA 0x40FEA378: 4a6d4079  ldrh     w10, [x10, #0x36]
VA 0x40FEA37C: a86a2978  strh     w8, [x21, x9]
VA 0x40FEA380: aa6a2b78  strh     w10, [x21, x11]
VA 0x40FEA384: 88f244f9  ldr      x8, [x20, #0x9e0]
VA 0x40FEA388: 09394ff9  ldr      x9, [x8, #0x1e70]
VA 0x40FEA38C: a91615f9  str      x9, [x21, #0x2a28]
VA 0x40FEA390: 09354ff9  ldr      x9, [x8, #0x1e68]
VA 0x40FEA394: a91215f9  str      x9, [x21, #0x2a20]
VA 0x40FEA398: 08314ff9  ldr      x8, [x8, #0x1e60]
VA 0x40FEA39C: a80e15f9  str      x8, [x21, #0x2a18]
VA 0x40FEA3A0: 083f8552  mov      w8, #0x29f8
VA 0x40FEA3A4: 800a40b9  ldr      w0, [x20, #8]
VA 0x40FEA3A8: b602088b  add      x22, x21, x8
VA 0x40FEA3AC: cf0c0094  bl       #0x40fed6e8
VA 0x40FEA3B0: 88f244f9  ldr      x8, [x20, #0x9e0]
VA 0x40FEA3B4: aa820191  add      x10, x21, #0x60
VA 0x40FEA3B8: a92640f9  ldr      x9, [x21, #0x48]
VA 0x40FEA3BC: e103132a  mov      w1, w19
VA 0x40FEA3C0: e3031f2a  mov      w3, wzr
VA 0x40FEA3C4: 02956cb9  ldr      w2, [x8, #0x2c94]
VA 0x40FEA3C8: a00a15f9  str      x0, [x21, #0x2a10]
VA 0x40FEA3CC: 28610091  add      x8, x9, #0x18
VA 0x40FEA3D0: e0031e32  mov      w0, #4
VA 0x40FEA3D4: aa1e15f9  str      x10, [x21, #0x2a38]
VA 0x40FEA3D8: a2322ab9  str      w2, [x21, #0x2a30]
VA 0x40FEA3DC: a82215f9  str      x8, [x21, #0x2a40]
```

**0x40FEA40C — wrapper that launches the 0x1F builder (fills ctx+0x29A8…)**

```
VA 0x40FEA40C: f60f1df8  str      x22, [sp, #-0x30]!
VA 0x40FEA410: f55301a9  stp      x21, x20, [sp, #0x10]
VA 0x40FEA414: f37b02a9  stp      x19, x30, [sp, #0x20]
VA 0x40FEA418: f40301aa  mov      x20, x1
VA 0x40FEA41C: f50300aa  mov      x21, x0
VA 0x40FEA420: 88c20091  add      x8, x20, #0x30
VA 0x40FEA424: 890a40b9  ldr      w9, [x20, #8]
VA 0x40FEA428: 0b378552  mov      w11, #0x29b8
VA 0x40FEA42C: 8a4e40f9  ldr      x10, [x20, #0x98]
VA 0x40FEA430: f303022a  mov      w19, w2
VA 0x40FEA434: a8da14f9  str      x8, [x21, #0x29b0]
VA 0x40FEA438: a9aa29b9  str      w9, [x21, #0x29a8]
VA 0x40FEA43C: 49378552  mov      w9, #0x29ba
VA 0x40FEA440: 48714079  ldrh     w8, [x10, #0x38]
VA 0x40FEA444: 4a6d4079  ldrh     w10, [x10, #0x36]
VA 0x40FEA448: a86a2978  strh     w8, [x21, x9]
VA 0x40FEA44C: aa6a2b78  strh     w10, [x21, x11]
VA 0x40FEA450: 88f244f9  ldr      x8, [x20, #0x9e0]
VA 0x40FEA454: 09394ff9  ldr      x9, [x8, #0x1e70]
VA 0x40FEA458: a9ee14f9  str      x9, [x21, #0x29d8]
VA 0x40FEA45C: 09354ff9  ldr      x9, [x8, #0x1e68]
VA 0x40FEA460: a9ea14f9  str      x9, [x21, #0x29d0]
VA 0x40FEA464: 08314ff9  ldr      x8, [x8, #0x1e60]
VA 0x40FEA468: a8e614f9  str      x8, [x21, #0x29c8]
VA 0x40FEA46C: 08358552  mov      w8, #0x29a8
VA 0x40FEA470: 800a40b9  ldr      w0, [x20, #8]
VA 0x40FEA474: b602088b  add      x22, x21, x8
VA 0x40FEA478: 9c0c0094  bl       #0x40fed6e8
VA 0x40FEA47C: 88f244f9  ldr      x8, [x20, #0x9e0]
VA 0x40FEA480: aa820191  add      x10, x21, #0x60
VA 0x40FEA484: a92640f9  ldr      x9, [x21, #0x48]
VA 0x40FEA488: e103132a  mov      w1, w19
VA 0x40FEA48C: e3031f2a  mov      w3, wzr
VA 0x40FEA490: 02956cb9  ldr      w2, [x8, #0x2c94]
VA 0x40FEA494: a0e214f9  str      x0, [x21, #0x29c0]
VA 0x40FEA498: 28610091  add      x8, x9, #0x18
VA 0x40FEA49C: a0008052  mov      w0, #5
VA 0x40FEA4A0: aaf614f9  str      x10, [x21, #0x29e8]
VA 0x40FEA4A4: a2e229b9  str      w2, [x21, #0x29e0]
VA 0x40FEA4A8: a8fa14f9  str      x8, [x21, #0x29f0]
```

Field map written by the wrappers (`x20` = the caller's frame record, `ctx` =
stream context) [A]:

| wrapper field | source | 0x1F ctx off | 0x20 ctx off |
|---|---|---|---|
| stream id | `[x20+0x08]` | +0x29A8 | +0x29F8 |
| frame ptr | `x20+0x30` | +0x29B0 | +0x2A00 |
| **W** | `ldrh [x20+0x98]+0x36` | +0x29B8 (u16) | +0x2A08 (u16) |
| **H** | `ldrh [x20+0x98]+0x38` | +0x29BA (u16) | +0x2A0A (u16) |
| stream object | `0x40FED6E8([x20+8])` | +0x29C0 | +0x2A10 |
| 3 qwords | `[x20+0x9e0]+0x1E60/0x1E68/0x1E70` | +0x29C8/+0x29D0/+0x29D8 | +0x2A18/+0x2A20/+0x2A28 |
| scalar | `[x20+0x9e0]+0x2C94` | +0x29E0 | +0x2A30 |
| ptr | `ctx+0x60` | +0x29E8 | +0x2A38 |
| ptr | `[ctx+0x48]+0x18` | +0x29F0 | +0x2A40 |

The builders then read `arg0+0x18` (= the *stream object* at ctx+0x29C0 /
ctx+0x2A10) and take:

* `image_ptr = [stream_object + 0x50]`  (64-bit pointer) [A]
* `W        = ldrsh [stream_object + 0x36]` (signed 16-bit) [A]
* `H        = ldrsh [stream_object + 0x38]` (signed 16-bit) [A]
* `dim3     = ldrsh [stream_object + 0x28]` (used only on the 0x1F mode==1 path) [A]

`0x40FED6E8(id)` resolves the stream object as
`0xA3BD4340 + (id mod 6)*0x1A0 + 0x120`, or NULL
(`0x40FED628`: `smull/lsr/msub` → `%6`, `smaddl x17,w16,#0x1a0,x9`,
`ldr w16,[x17,#8]!`, then `add x8,x0,#0x120` / `csel x0,xzr,x8,eq`
at `VA 0x40FED6E8`). [A]

### 6.2 The frame state machine

`0x40FE9F8C` drives the pipeline from a bitmask `[ctx+0x28]`; the relevant
calls are:

* `VA 0x40FEA240: mov x0,x19 / mov x1,x20 / mov w2,wzr / bl #0x40fea340`
  → 0x20 builder (bit 3 of the mask)
* `VA 0x40FEA25C: … bl #0x40fea40c`
  → 0x1F builder (bit 5 of the mask)

Both are passed `w2 = 0` (allocate path) from here. The `mode == 1` re-arm path
must be entered from a different call site; **UNKNOWN** which (it is not a
static branch to `0x40FE73C8`/`0x40FE7B84`, and no static caller passes `w2=1`). [A for the observation]

---

## 7. What the DSP actually runs (ELF3 evidence)

### 7.1 The model blobs, and which command loads which

`0x40C9233C(cmd, &ptr, &len)` is a **hard-coded 3-way lookup** that returns the
model blob for the two inference commands. [A]


**0x40C9233C — hard-coded blob lookup for cmd 0x17 / 0x1F / 0x20**

```
VA 0x40C9233C: 1f5c0071  cmp      w0, #0x17
VA 0x40C92340: c0020054  b.eq     #0x40c92398
VA 0x40C92344: 1f800071  cmp      w0, #0x20
VA 0x40C92348: a0040054  b.eq     #0x40c923dc
VA 0x40C9234C: 1f7c0071  cmp      w0, #0x1f
VA 0x40C92350: 81060054  b.ne     #0x40c92420
VA 0x40C92354: 087d80d2  mov      x8, #0x3e8
VA 0x40C92358: 085da0f2  movk     x8, #0x2e8, lsl #16
VA 0x40C9235C: 4801c0f2  movk     x8, #0xa, lsl #32
VA 0x40C92360: 0800e0f2  movk     x8, #0, lsl #48
VA 0x40C92364: 08154039  ldrb     w8, [x8, #5]
VA 0x40C92368: c8050034  cbz      w8, #0x40c92420
VA 0x40C9236C: 087c80d2  mov      x8, #0x3e0
VA 0x40C92370: 085da0f2  movk     x8, #0x2e8, lsl #16
VA 0x40C92374: 4801c0f2  movk     x8, #0xa, lsl #32
VA 0x40C92378: 0800e0f2  movk     x8, #0, lsl #48
VA 0x40C9237C: 090140f9  ldr      x9, [x8]
VA 0x40C92380: 08ee90d2  mov      x8, #0x8770
VA 0x40C92384: 0802a0f2  movk     x8, #0x10, lsl #16
VA 0x40C92388: 0800c0f2  movk     x8, #0, lsl #32
VA 0x40C9238C: 0800e0f2  movk     x8, #0, lsl #48
VA 0x40C92390: 29c17791  add      x9, x9, #0xdf0, lsl #12
VA 0x40C92394: 25000014  b        #0x40c92428
VA 0x40C92398: 087d80d2  mov      x8, #0x3e8
VA 0x40C9239C: 085da0f2  movk     x8, #0x2e8, lsl #16
VA 0x40C923A0: 4801c0f2  movk     x8, #0xa, lsl #32
VA 0x40C923A4: 0800e0f2  movk     x8, #0, lsl #48
VA 0x40C923A8: 080d4039  ldrb     w8, [x8, #3]
VA 0x40C923AC: a8030034  cbz      w8, #0x40c92420
VA 0x40C923B0: 087c80d2  mov      x8, #0x3e0
VA 0x40C923B4: 085da0f2  movk     x8, #0x2e8, lsl #16
VA 0x40C923B8: 4801c0f2  movk     x8, #0xa, lsl #32
VA 0x40C923BC: 0800e0f2  movk     x8, #0, lsl #48
VA 0x40C923C0: 090140f9  ldr      x9, [x8]
VA 0x40C923C4: 080080d2  mov      x8, #0
VA 0x40C923C8: 0800a0f2  movk     x8, #0, lsl #16
VA 0x40C923CC: 0800c0f2  movk     x8, #0, lsl #32
VA 0x40C923D0: 0800e0f2  movk     x8, #0, lsl #48
VA 0x40C923D4: 29c16b91  add      x9, x9, #0xaf0, lsl #12
VA 0x40C923D8: 14000014  b        #0x40c92428
VA 0x40C923DC: 087d80d2  mov      x8, #0x3e8
VA 0x40C923E0: 085da0f2  movk     x8, #0x2e8, lsl #16
VA 0x40C923E4: 4801c0f2  movk     x8, #0xa, lsl #32
VA 0x40C923E8: 0800e0f2  movk     x8, #0, lsl #48
VA 0x40C923EC: 08114039  ldrb     w8, [x8, #4]
VA 0x40C923F0: 88010034  cbz      w8, #0x40c92420
VA 0x40C923F4: 087c80d2  mov      x8, #0x3e0
VA 0x40C923F8: 085da0f2  movk     x8, #0x2e8, lsl #16
VA 0x40C923FC: 4801c0f2  movk     x8, #0xa, lsl #32
VA 0x40C92400: 0800e0f2  movk     x8, #0, lsl #48
VA 0x40C92404: 090140f9  ldr      x9, [x8]
VA 0x40C92408: 08369dd2  mov      x8, #0xe9b0
VA 0x40C9240C: e801a0f2  movk     x8, #0xf, lsl #16
VA 0x40C92410: 0800c0f2  movk     x8, #0, lsl #32
VA 0x40C92414: 0800e0f2  movk     x8, #0, lsl #48
VA 0x40C92418: 29c17191  add      x9, x9, #0xc70, lsl #12
VA 0x40C9241C: 03000014  b        #0x40c92428
VA 0x40C92420: e9031faa  mov      x9, xzr
VA 0x40C92424: e8031f2a  mov      w8, wzr
VA 0x40C92428: 290000f9  str      x9, [x1]
VA 0x40C9242C: 480000b9  str      w8, [x2]
VA 0x40C92430: c0035fd6  ret      
```

Resulting constants:

| cmd | flag checked | base offset | returned **len** | firmware object with that exact size |
|---:|---|---:|---:|---|
| 0x1F | `[0xA2E803E8+5]` | `+0xDF0000` | `0x108770` = 1,083,248 | **`qdata_animal` @ file 0x1CAF7E0**, 1,083,248 B |
| 0x20 | `[0xA2E803E8+4]` | `+0xC700000` | `0xFE9B0` = 1,042,864 | **`qdata_vehicle` @ file 0x1BB0E30**, 1,042,864 B |
| 0x17 | `[0xA2E803E8+3]` | `+0xAF0000` | `0` | (disabled/zero-length) |

Both lengths are exact matches for the two `XM6NeuPro` model blobs embedded in
the firmware — that is the proof that **0x1F = animal network, 0x20 = vehicle
network**. [A]

Command 0x1D (`0x40FE85E4`) is the **download/attach** job: it fetches *both*
blobs and passes them to the DSP together. [A]


**0x40FE85E4 — cmd 0x1D job: passes both model blobs to the DSP**

```
VA 0x40FE85E4: ff0301d1  sub      sp, sp, #0x40
VA 0x40FE85E8: f75b01a9  stp      x23, x22, [sp, #0x10]
VA 0x40FE85EC: f55302a9  stp      x21, x20, [sp, #0x20]
VA 0x40FE85F0: f37b03a9  stp      x19, x30, [sp, #0x30]
VA 0x40FE85F4: 17bd83d2  mov      x23, #0x1de8
VA 0x40FE85F8: b777a0f2  movk     x23, #0x3bd, lsl #16
VA 0x40FE85FC: 5701c0f2  movk     x23, #0xa, lsl #32
VA 0x40FE8600: 1700e0f2  movk     x23, #0, lsl #48
VA 0x40FE8604: f30300aa  mov      x19, x0
VA 0x40FE8608: f40240f9  ldr      x20, [x23]
VA 0x40FE860C: e00314aa  mov      x0, x20
VA 0x40FE8610: 5c780694  bl       #0x41186780
VA 0x40FE8614: f50300aa  mov      x21, x0
VA 0x40FE8618: 02098052  mov      w2, #0x48
VA 0x40FE861C: e00314aa  mov      x0, x20
VA 0x40FE8620: e1031f2a  mov      w1, wzr
VA 0x40FE8624: 47490a94  bl       #0x4127ab40
VA 0x40FE8628: e0130032  mov      w0, #0x1f
VA 0x40FE862C: ff0700f9  str      xzr, [sp, #8]
VA 0x40FE8630: e1230091  add      x1, sp, #8
VA 0x40FE8634: ff0700b9  str      wzr, [sp, #4]
VA 0x40FE8638: e2130091  add      x2, sp, #4
VA 0x40FE863C: 40a7f297  bl       #0x40c9233c
VA 0x40FE8640: e80740f9  ldr      x8, [sp, #8]
VA 0x40FE8644: e0031b32  mov      w0, #0x20
VA 0x40FE8648: e90740b9  ldr      w9, [sp, #4]
VA 0x40FE864C: e1230091  add      x1, sp, #8
VA 0x40FE8650: e2130091  add      x2, sp, #4
VA 0x40FE8654: 88a601a9  stp      x8, x9, [x20, #0x18]
VA 0x40FE8658: 39a7f297  bl       #0x40c9233c
VA 0x40FE865C: e80740f9  ldr      x8, [sp, #8]
VA 0x40FE8660: e0031f2a  mov      w0, wzr
VA 0x40FE8664: e90740b9  ldr      w9, [sp, #4]
VA 0x40FE8668: 88a600a9  stp      x8, x9, [x20, #8]
VA 0x40FE866C: c80300b4  cbz      x8, #0x40fe86e4
VA 0x40FE8670: 880e40f9  ldr      x8, [x20, #0x18]
VA 0x40FE8674: 880300b4  cbz      x8, #0x40fe86e4
VA 0x40FE8678: 08008152  mov      w8, #0x800
VA 0x40FE867C: 2800a072  movk     w8, #1, lsl #16
VA 0x40FE8680: 0cdf90d2  mov      x12, #0x86f8
VA 0x40FE8684: cc1fa8f2  movk     x12, #0x40fe, lsl #16
VA 0x40FE8688: 0aa08952  mov      w10, #0x4d00
VA 0x40FE868C: 880200b9  str      w8, [x20]
VA 0x40FE8690: 0c00c0f2  movk     x12, #0, lsl #32
VA 0x40FE8694: a9020291  add      x9, x21, #0x80
VA 0x40FE8698: 0a07a072  movk     w10, #0x38, lsl #16
VA 0x40FE869C: eb031f32  mov      w11, #2
VA 0x40FE86A0: 0c00e0f2  movk     x12, #0, lsl #48
VA 0x40FE86A4: a8038052  mov      w8, #0x1d
VA 0x40FE86A8: 89aa03a9  stp      x9, x10, [x20, #0x38]
VA 0x40FE86AC: 01098052  mov      w1, #0x48
VA 0x40FE86B0: ebb203b9  str      w11, [x23, #0x3b0]
VA 0x40FE86B4: e00314aa  mov      x0, x20
VA 0x40FE86B8: ecee01f9  str      x12, [x23, #0x3d8]
VA 0x40FE86BC: e8ba03b9  str      w8, [x23, #0x3b8]
VA 0x40FE86C0: f6c20e91  add      x22, x23, #0x3b0
VA 0x40FE86C4: ffd203b9  str      wzr, [x23, #0x3d0]
VA 0x40FE86C8: f5e201f9  str      x21, [x23, #0x3c0]
VA 0x40FE86CC: ffe601f9  str      xzr, [x23, #0x3c8]
VA 0x40FE86D0: 7a0cf597  bl       #0x40d2b8b8
VA 0x40FE86D4: e00316aa  mov      x0, x22
VA 0x40FE86D8: f3f601f9  str      x19, [x23, #0x3e8]
VA 0x40FE86DC: b3a0f297  bl       #0x40c909a8
VA 0x40FE86E0: e0030032  mov      w0, #1
VA 0x40FE86E4: f37b43a9  ldp      x19, x30, [sp, #0x30]
```

Job 0x1D layout: `param = [0xA3BD1DE8]` (a fixed global descriptor), with
`param+0x08 / +0x10 = animal blob ptr/len`, `param+0x18 / +0x20 = vehicle blob
ptr/len`, `param+0x00 = 0x18000`, `param+0x38 = 0x41186780(param)+0x80`,
`param+0x40 = 0x384D00`; callback `0x40FE86F8`, opcode `0x1D`
(`str w8,[x23,#0x3b8]` with `w8=0x1d` @ `VA 0x40FE86BC`). [A]

### 7.2 The DSP firmware contains a complete box decoder

Parsed from ELF3's `.symtab` (34,678 symbols) — all [A]:

| ELF3 VA | size | symbol |
|---|---|---|
| `0x41D147A0` | `0x11DA` | `CAnimalDetectionPostprocess_Main` |
| `0x41D17B40` | `0x14DE` | `CVehicleDetectionPostprocess_Main` |
| `0x41FB3320` | `0x0504` | `MathXM6DecodeBoundingBoxes<true>(_decodeBoundingBoxesParams*)` |
| `0x41FB3840` | `0x078C` | `MathXM6DecodeBoundingBoxes<false>(_decodeBoundingBoxesParams*)` |
| `0x41E6ED00` | `0x03EC` | `decodeBoundingBoxes(_decodeBoundingBoxesParams*)` |
| `0x41E6E7E0` | `0x028E` | `decodeBoundingBox(short*,short*,unsigned short*,short,uchar,uchar,uchar,bool)` |
| `0x41FB3FE0` | `0x09E8` | `MathXM6DetectionOutputNmsVec(short*,short const*,short const*,short const*,void*,_nmsParams*)` |
| `0x41DE29E0` | `0x4C04` | `DetectionOutputLayer::forward()` |
| `0x41DE76C0` | `0x05DA` | `DetectionOutputLayer::decodeLayerParameters(void**,unsigned char**,void*,unsigned int)` |
| `0x41D15980` | `0x001A` | `CAnimalDetectionPostProcess_CompareTmpBoxProbScore(void const*,void const*)` |
| `0x41D19020` | `0x001A` | `CVehicleDetectionPostProcess_CompareTmpBoxProbScore(void const*,void const*)` |
| `0x41D13EA0` | `0x08FC` | `CAnimalDetectionApi` |
| `0x41D17280` | `0x08B8` | `CVehicleDetectionApi` |
| `0x41D139E0` | `0x04AA` | `CAnimalDetection_SetOutputDataBuffer(tagCdnnNetwork_Private*)` |
| `0x41D16DE0` | `0x0484` | `CVehicleDetection_SetOutputDataBuffer(tagCdnnNetwork_Private*)` |
| `0x41D13660` | `0x01BC` | `CAnimalDetection_Initialize(...)` |
| `0x41D16AA0` | `0x01B8` | `CVehicleDetection_Initialize(...)` |
| `0x41D15F20` | `0x02A8` | `CMdcskNp_Initialize(...)` |
| `0x41D163C0` | `0x02FA` | `CMdcskNp_SetOutputDataBuffer(...)` |
| `0x41D161E0` | `0x01C2` | `CMdcskNp_Release(...)` |
| `0x41D22320` | `0x0324` | `CDNNNetworkInference` |

Source-file symbols present: `AnimalDetectionPostprocess.c`,
`VehicleDetectionPostprocess.c`, `DecodeBBoxesVecC.cpp`, `DetectionOutputLayer.cpp`,
`DetectionOutputNms.cpp`, `DetectionOutputC.cpp`, `XM6DetectionOutputKernel.cpp`,
`CvPostprocessTable.c`.

Hard-coded post-process tables (ELF3 `.data.external`, `shndx=11`) [A]:

| ELF3 VA | size | symbol |
|---|---|---|
| `0x421FD3B4` | `0x01F400` (128,000 B) | `cVehicleDetectionPostprocess_Cv_Table` |
| `0x421F17DC` | `0x00BB80` (48,000 B) | `cAnimalDetectionPostprocess_Cv_Table` |
| `0x421FD374` | `0x10` | `cVehicleDetectionPostprocess_AnchorBox_Table` |
| `0x421F17BC` / `0x421F1794` | `0x14` / `0x10` | animal class-ref / anchor-box tables |
| `0x4221C7B4` | `0x40` | `cVehicleDetectionPostprocess_CvIndex_Table` |
| `0x421F17A8` | `0x14` | `cAnimalDetectionPostprocess_ClassEffectiveTh_Table` |

### 7.3 The shipped graphs contain **no** detection layer

The two model blobs are CEVA "XM6NeuPro" serialized networks. Header [A]:

```
+0x000 u32   9                      ; format/version
+0x004 char  "XM6NeuPro\0"
+0x040 u32   0x30C0 veh / 0x3380 ani   ; UNKNOWN meaning
+0x044 u32   0xFB8B0 veh / 0x1053B0 ani ; UNKNOWN meaning
+0x048 u32   2
+0x04C u32   0x7E6
+0x050 u32   0x0E                    ; strlen of the network name
+0x054 char  "Darkent2Caffe\0"       ; network name   (sic, vendor typo)
+0x0AF char  "UserInputBuffer\0"   ; network user-buffer name (16 bytes; a u32 length 0x10 precedes it at +0x0A8)
+0x0CB char  "data\0"               ; Input layer name
```

String census over the full blobs [A]:

| string | vehicle (0xFE9B0 B) | animal (0x108770 B) |
|---|---:|---:|
| `conv` | 123 | 132 |
| `pool` | 5 | 5 |
| `bn` | 26 | 28 |
| `scale` | 26 | 28 |
| `Input` | 1 | 1 |
| `DetectionOutput` | 0 | 0 |
| `PriorBox` / `detection_out` / `region` / `yolo` / `anchor` / `box` / `nms` | 0 | 0 |

Last named layers: **`layer19-conv`** (vehicle, blob+0x2F15) and
**`layer20-conv`** (animal, blob+0x31B8). [A]

=> the serialized graphs are plain CNN stacks (conv/bn/scale/activation/pool)
ending in a conv layer. There is no in-graph box decoder, so the box decoding
**must** be the Nikon app-level post-processor listed in §7.2. [B, high
confidence]

### 7.4 What the ARM64 side reads back

The completion path only signals (§3.2). The results are consumed by the frame
state machine `0x40FE9F8C` through the per-stream fields it maintains
(`ctx+0x28B0`, `ctx+0x2928`, `ctx+0x2940`, `ctx+0x2A00`, …) and by
`0x40FE8568` which publishes six 16-bit values from `0xA3BD1DE8+0x7D0..0x7D5`
into `[x0+0x20]` and memcpy's `0x20` bytes from `[0xA3BD1DE8+0x780]+0x80`
(`VA 0x40FE8590`…`0x40FE85C8`). [A]

Exact instruction that shows the DSP output landing in a small fixed buffer:

```
VA 0x40FE85A0: 4aa14f79  ldrh  w10,[x10,#0x7d0]     ; x10 = 0xA3BD1DE8 + i, i = 0,2,4
VA 0x40FE85A4: 0a692978  strh  w10,[x8,x9]          ; 3 x u16 -> caller's record
VA 0x40FE85C8: ce480a94  bl    #0x4127a900          ; memcpy(x9+0x2a0, [x8+0x80], 0x20)
```

**UNKNOWN:** which exact instruction copies the *box array* out of the
`0x100`/`0x1000`/`0x10000`-byte buffers; the readback is spread over the state
machine and no single load with a decoded-box layout could be isolated.

---

## 8. Hard-coding analysis (question 4)

| candidate | present in ARM64? | present in ELF3 data? | present in model blobs? |
|---|---|---|---|
| `"Darkent2Caffe"` | no | **no** | **yes** — vehicle blob+0x54, animal blob+0x54 [A] |
| `"UserInputBuffer"` | no | **yes** — ELF3 VA `0x4221D4D2` (file 0x1A9EC12) [A] | **yes** — both blobs +0xAF [A] |
| `"layer19-conv"` | no | no | **yes** — vehicle blob+0xFED/+0x2F15, animal blob+0xFF7/+0x2F59 [A] |
| `"layer20-conv"` | no | no | **yes** — animal blob+0x1109/+0x31B8 [A] |
| blob sizes `0x108770` / `0xFE9B0` | **yes** — immediates in `0x40C9233C` [A] | n/a | n/a |
| blob offsets `0xDF0000` / `0xC700000` | **yes** — same function [A] | n/a | n/a |
| output-layer names | no | no | only as generic layer names [A] |

`"UserInputBuffer"` is a C string literal in ELF3's `.data.external`, in the
same literal run as the application's `"Start inference #layers "`
(VA 0x4221D193) and `"EXTERNAL_USER_MEM"` (VA 0x4221D524) — i.e. the DSP
**application** binds the network input buffer by that name. [B, strong]

No 32-bit pointer to VA `0x4221D4D2` exists anywhere in the image (exhaustive
`u32` search returned 0 hits), so the reference is either PC-relative or built
at run time; the string is nevertheless firmware-resident and not part of any
model blob. [A for the search, UNKNOWN for the exact reference site]

`0x40FE8D1C` — the command issuer — uses a **descriptor table at
`0x4400521C` with 16-byte records for commands 0…0x2F**, plus two 64-bit
validity bitmaps (`0x6FAF981CF980`, `0xFE0F9FA0F9FB`) and a per-command lock
array at `0xA3BD25D0+0x58+8*cmd`. [A]


**NP2K command descriptor table at 0x4400521C (commands 0x00…0x0B, 16-byte records)** — 48 little-endian u32 at VA 0x4400521C (file off 0x3EA521C):

| idx | VA | file off | raw u32 | decimal |
|---:|---|---|---|---|
| 0 | 0x4400521C | 0x3EA521C | 0x00000000 | 0 |
| 1 | 0x44005220 | 0x3EA5220 | 0x00000007 | 7 |
| 2 | 0x44005224 | 0x3EA5224 | 0x00000000 | 0 |
| 3 | 0x44005228 | 0x3EA5228 | 0x00000000 | 0 |
| 4 | 0x4400522C | 0x3EA522C | 0x00000001 | 1 |
| 5 | 0x44005230 | 0x3EA5230 | 0x00000008 | 8 |
| 6 | 0x44005234 | 0x3EA5234 | 0x00000000 | 0 |
| 7 | 0x44005238 | 0x3EA5238 | 0x00000000 | 0 |
| 8 | 0x4400523C | 0x3EA523C | 0xFFFFFFFF | 4294967295 |
| 9 | 0x44005240 | 0x3EA5240 | 0xFFFFFFFF | 4294967295 |
| 10 | 0x44005244 | 0x3EA5244 | 0xFFFFFFFF | 4294967295 |
| 11 | 0x44005248 | 0x3EA5248 | 0x00000000 | 0 |
| 12 | 0x4400524C | 0x3EA524C | 0x00000002 | 2 |
| 13 | 0x44005250 | 0x3EA5250 | 0x00000009 | 9 |
| 14 | 0x44005254 | 0x3EA5254 | 0x00000000 | 0 |
| 15 | 0x44005258 | 0x3EA5258 | 0x00000000 | 0 |
| 16 | 0x4400525C | 0x3EA525C | 0x00000003 | 3 |
| 17 | 0x44005260 | 0x3EA5260 | 0x0000000A | 10 |
| 18 | 0x44005264 | 0x3EA5264 | 0x00000000 | 0 |
| 19 | 0x44005268 | 0x3EA5268 | 0x00000000 | 0 |
| 20 | 0x4400526C | 0x3EA526C | 0x00000004 | 4 |
| 21 | 0x44005270 | 0x3EA5270 | 0x0000000B | 11 |
| 22 | 0x44005274 | 0x3EA5274 | 0x00000000 | 0 |
| 23 | 0x44005278 | 0x3EA5278 | 0x00000000 | 0 |
| 24 | 0x4400527C | 0x3EA527C | 0x00000005 | 5 |
| 25 | 0x44005280 | 0x3EA5280 | 0xFFFFFFFF | 4294967295 |
| 26 | 0x44005284 | 0x3EA5284 | 0x00000000 | 0 |
| 27 | 0x44005288 | 0x3EA5288 | 0x00000000 | 0 |
| 28 | 0x4400528C | 0x3EA528C | 0x00000006 | 6 |
| 29 | 0x44005290 | 0x3EA5290 | 0xFFFFFFFF | 4294967295 |
| 30 | 0x44005294 | 0x3EA5294 | 0x00000000 | 0 |
| 31 | 0x44005298 | 0x3EA5298 | 0x00000001 | 1 |
| 32 | 0x4400529C | 0x3EA529C | 0x00000008 | 8 |
| 33 | 0x440052A0 | 0x3EA52A0 | 0xFFFFFFFF | 4294967295 |
| 34 | 0x440052A4 | 0x3EA52A4 | 0x00000000 | 0 |
| 35 | 0x440052A8 | 0x3EA52A8 | 0x00000001 | 1 |
| 36 | 0x440052AC | 0x3EA52AC | 0xFFFFFFFF | 4294967295 |
| 37 | 0x440052B0 | 0x3EA52B0 | 0xFFFFFFFF | 4294967295 |
| 38 | 0x440052B4 | 0x3EA52B4 | 0xFFFFFFFF | 4294967295 |
| 39 | 0x440052B8 | 0x3EA52B8 | 0x00000000 | 0 |
| 40 | 0x440052BC | 0x3EA52BC | 0xFFFFFFFF | 4294967295 |
| 41 | 0x440052C0 | 0x3EA52C0 | 0xFFFFFFFF | 4294967295 |
| 42 | 0x440052C4 | 0x3EA52C4 | 0xFFFFFFFF | 4294967295 |
| 43 | 0x440052C8 | 0x3EA52C8 | 0x00000000 | 0 |
| 44 | 0x440052CC | 0x3EA52CC | 0x0000000E | 14 |
| 45 | 0x440052D0 | 0x3EA52D0 | 0xFFFFFFFF | 4294967295 |
| 46 | 0x440052D4 | 0x3EA52D4 | 0x00000000 | 0 |
| 47 | 0x440052D8 | 0x3EA52D8 | 0x00000001 | 1 |

Entries of interest (record = `{u32 id; u32 id2; u32 kind; u32 flag}`) [A]:

| cmd | id | id2 | kind | flag |
|---:|---|---|---:|---:|
| 0x1D | `0xFFFFFFFF` | `0xFFFFFFFF` | `0xFFFFFFFF` | 0 |
| 0x1F | `0x0E` | `0xFFFFFFFF` | 1 | 1 |
| 0x20 | `0x10` | `0xFFFFFFFF` | 1 | 1 |

(0x1D is *not* in this table — further evidence that 0x1D belongs to the job
queue path, not to the `0x40FE8D1C` command space.)

---

## 9. The 46-entry `getSupportedLayerSize` table

Symbol: `.Lswitch.table._ZN10CDNNTarget21getSupportedLayerSizeEi`,
ELF3 VA `0x42228000`, size `0xB8` = 46 u32, section `.data.external`
(file 0x1AA9740; `0x43C620 + (0x42228000-0x421F0000) + 0x1635120`). [A]


**`.Lswitch.table._ZN10CDNNTarget21getSupportedLayerSizeEi` — raw values** — 46 little-endian u32 at file offset 0x1AA9740:

| idx | file off | raw u32 | decimal |
|---:|---|---|---|
| 0 | 0x1AA9740 | 0x00000264 | 612 |
| 1 | 0x1AA9744 | 0x000001D4 | 468 |
| 2 | 0x1AA9748 | 0x00000218 | 536 |
| 3 | 0x1AA974C | 0x0000021C | 540 |
| 4 | 0x1AA9750 | 0x00000214 | 532 |
| 5 | 0x1AA9754 | 0x00000490 | 1168 |
| 6 | 0x1AA9758 | 0x000001F8 | 504 |
| 7 | 0x1AA975C | 0x000001E8 | 488 |
| 8 | 0x1AA9760 | 0x000001DC | 476 |
| 9 | 0x1AA9764 | 0x000001FC | 508 |
| 10 | 0x1AA9768 | 0xFFFFFFFF | 4294967295 |
| 11 | 0x1AA976C | 0xFFFFFFFF | 4294967295 |
| 12 | 0x1AA9770 | 0xFFFFFFFF | 4294967295 |
| 13 | 0x1AA9774 | 0xFFFFFFFF | 4294967295 |
| 14 | 0x1AA9778 | 0xFFFFFFFF | 4294967295 |
| 15 | 0x1AA977C | 0xFFFFFFFF | 4294967295 |
| 16 | 0x1AA9780 | 0xFFFFFFFF | 4294967295 |
| 17 | 0x1AA9784 | 0xFFFFFFFF | 4294967295 |
| 18 | 0x1AA9788 | 0xFFFFFFFF | 4294967295 |
| 19 | 0x1AA978C | 0xFFFFFFFF | 4294967295 |
| 20 | 0x1AA9790 | 0xFFFFFFFF | 4294967295 |
| 21 | 0x1AA9794 | 0xFFFFFFFF | 4294967295 |
| 22 | 0x1AA9798 | 0xFFFFFFFF | 4294967295 |
| 23 | 0x1AA979C | 0xFFFFFFFF | 4294967295 |
| 24 | 0x1AA97A0 | 0x00000200 | 512 |
| 25 | 0x1AA97A4 | 0x00000204 | 516 |
| 26 | 0x1AA97A8 | 0x000001DC | 476 |
| 27 | 0x1AA97AC | 0x00000200 | 512 |
| 28 | 0x1AA97B0 | 0x000001F0 | 496 |
| 29 | 0x1AA97B4 | 0x0000022C | 556 |
| 30 | 0x1AA97B8 | 0xFFFFFFFF | 4294967295 |
| 31 | 0x1AA97BC | 0x000001FC | 508 |
| 32 | 0x1AA97C0 | 0x000001D8 | 472 |
| 33 | 0x1AA97C4 | 0x000001E0 | 480 |
| 34 | 0x1AA97C8 | 0x000001D4 | 468 |
| 35 | 0x1AA97CC | 0xFFFFFFFF | 4294967295 |
| 36 | 0x1AA97D0 | 0xFFFFFFFF | 4294967295 |
| 37 | 0x1AA97D4 | 0x000001E4 | 484 |
| 38 | 0x1AA97D8 | 0x000001FC | 508 |
| 39 | 0x1AA97DC | 0x00000210 | 528 |
| 40 | 0x1AA97E0 | 0x000001E8 | 488 |
| 41 | 0x1AA97E4 | 0x0000024C | 588 |
| 42 | 0x1AA97E8 | 0xFFFFFFFF | 4294967295 |
| 43 | 0x1AA97EC | 0x00000204 | 516 |
| 44 | 0x1AA97F0 | 0x0000020C | 524 |
| 45 | 0x1AA97F4 | 0x00000254 | 596 |

Reading: index = CDNN layer type (0…45), value = layer-object size in bytes,
`0xFFFFFFFF` = layer type not supported by this target. The three values
`0x1D4` (468) / `0x1E8` (488) / `0x264` (612) etc. are byte counts, not
offsets — they are all far below the 4 GB VA space and the largest
(`0x490` = 1168) matches a plausible C++ object size. [B]

Supported indices: 0–9, 24–29, 31–34, 37–41, 43–45 (**28 of 46**); values
range 468…1168. The **18** `0xFFFFFFFF` entries (10–23, 30, 35, 36, 42) are
layer types the NeuPro-S target rejects. [A]

---

## 10. Compiler / runtime readiness

### 10.1 What a PyTorch → XM6NeuPro compiler can rely on [A/B]

1. The **model container** is a CEVA `XM6NeuPro` serialized network
   (magic at offset +4, version 9 at +0, network name at +0x54, buffer names
   at +0xAF and repeated layer/buffer name pairs afterwards). The two shipped
   blobs are 1,083,248 B and 1,042,864 B. [A]
2. The **operator set actually used** is small: conv, bn, scale, activation,
   maxpool (123/132 convs, 26/28 bn, 26/28 scale, 5 pools). A compiler that
   emits only these will match the deployed graphs. [A]
3. The **graph must end in a plain conv/feature layer**; the shipped ones end
   at `layer19-conv` / `layer20-conv`. [A]
4. The DSP runtime (`CDNN`) is generic: it has `CDNNNetworkInference`,
   `CDNNNetwork::getOutputBuffer`, user-buffer binding by name, and explicit
   errors for "user output buffer smaller than the network output"
   (ELF3 strings at 0x4223E6A4, 0x422322B4, 0x422326D4). So the *runtime*
   is not the limitation. [A]
5. **The limitation is the NP2K firmware path**: blob address and size are
   hard-coded (`0x40C9233C`), the parameter blocks live at fixed absolute
   addresses under `0xA3BD1DE8`, and the frame input descriptor carries only
   one data pointer + W + H + two opaque tags. [A]

### 10.2 The concrete DSP-side post-processing constraint [A]

* The NP2K firmware **does not return raw tensors**. After the CNN runs, the
  DSP application post-processes the last feature maps into detections using
  per-model, hard-coded tables and thresholds:
  * animal: `CAnimalDetectionPostprocess_Main` @ ELF3 `0x41D147A0`,
    `cAnimalDetectionPostprocess_Cv_Table` (48,000 B), `AnchorNo_Table`,
    `AnchorBox_Table`, `Threshold_Table`, `ClassReferenceTh_Table`,
    `ClassEffectiveTh_Table`, `OutmapSet_Table`, `CvIndex_Table`;
  * vehicle: `CVehicleDetectionPostprocess_Main` @ ELF3 `0x41D17B40`,
    `cVehicleDetectionPostprocess_Cv_Table` (128,000 B) + the same table family.
* Therefore the output of commands 0x1F/0x20 is a **list of decoded boxes /
  scores**, not INT16/FP16/FP32 feature maps. There is no evidence of a
  raw-tensor NP2K opcode, and the ARM64 builder allocates small fixed buffers
  (0x100 / 0x100 / 0x1000 / 0x10000) rather than the multi-megabyte buffers a
  raw feature-map readback would need. [A + B]
* Consequence for a custom model: to get raw tensors or keypoints you cannot
  simply point the firmware at a new blob — the firmware would still run
  `*_Postprocess_Main` on the last layer and interpret it with the animal /
  vehicle table layout. A custom model must either
  (a) reproduce the expected output layout so the existing post-processor is a
  1:1 identity/pass-through, or
  (b) replace the DSP application (not just the blob), or
  (c) add a new NP2K opcode that copies a named CDNN output buffer to DDR
  without post-processing (the CDNN runtime already supports the copy).

### 10.3 Minimum contract a compiler must satisfy

| item | value / constraint | tag |
|---|---|---|
| container | `XM6NeuPro` v9, network name at +0x54, input buffer named `UserInputBuffer` | [A] |
| blob size | must match the hard-coded `0x108770` (animal slot) / `0xFE9B0` (vehicle slot) or the lookup must be patched | [A] |
| input | one 64-bit buffer pointer + `s16` W + `s16` H + opaque tags 3 and 2 | [A] |
| input layout | single data pointer, no per-plane pointers, so a planar Y+UV layout would have to be addressed with one base + stride, which the descriptor does not carry | [B] |
| precision | INT16/INT8 quantized conv per CDNN (`MathXM6...16Bit`/`8Bit` kernels present) | [A] |
| outputs | decoded detections (per-model post-processor), not tensors | [A] |

---

## 11. UNKNOWN list (and what would settle each)

1. **Pixel format of the 0x1F/0x20 input** — YUV420 vs NV12 vs YUV422 vs
   planar vs RGB. The ARM64 side only passes `+0x00 = 3` and `+0x18 = 2`.
   *Settle by:* disassembling the CEVA function that consumes the 0xA8-byte
   descriptor (the Input-layer `dataOrder`/`transpose` path), or parsing the
   `Input` layer record of the qdata blob (dims/channels).
2. **Meaning of tag `3` and tag `2`.** *Settle by:* the same DSP routine, or a
   variant firmware that uses other values (a comparison would bracket them).
3. **Which entry point calls `0x40C91684` with opcodes 0x1D/0x1F/0x20.** Only
   one static caller exists and it sends `0x10000001`. *Settle by:* finding the
   runtime-registered handler table (the image builds jump tables in RAM at
   `0x42A2xxxx`/`0x42A4xxxx`, so the registration is dynamic) or by tracing at
   run time.
4. **The `mode == 1` re-arm caller** of the builders (`w2 = 1`). *Settle by:*
   the same dynamic tracing.
5. **Exact readback instruction / layout of the box array.** *Settle by:*
   decoding the `CAnimalDetectionPostprocess_Main` prologue and the
   `*_SetOutputDataBuffer` functions (CEVA disassembly).
6. **`0xA3BD1DE8+0x480/+0x490/+0x598/+0x658/+0x760` sub-block layouts**
   (pointed to by `param+0x18` / `param+0x20`). *Settle by:* tracing writers of
   those offsets.
7. **Whether a patched/unsigned model blob would be accepted** (signature or
   licence check). ELF3 contains the string `"Failed to validate customer node
   license"` (VA 0x4221D1FA) and `CDNNCreateNetwork`; whether the NP2K path
   enforces it is UNKNOWN.
8. **Whether the `0x40C91684` Path A is even live** on this firmware build, or
   dead code left over from a generic driver (its only caller sends a single
   fixed opcode).

---

## 12. Reproduction

All scripts are in `partA_scratch/` (this directory):

| script | purpose |
|---|---|
| `csdis.py` | VA↔file mapping + Capstone AArch64 listing with raw bytes |
| `blscan.py` / `bscan.py` | BL / B / B.cond target scan |
| `adrp.py` | ADRP+ADD/LDR reference finder |
| `movscan.py` | MOVZ/MOVK constant-chain finder |
| `elf3.py` | ELF3 section + `.symtab` parser → `elf3.pkl` |
| `gen_doc.py` | regenerates this document (all listings are emitted from capstone, never retyped) |

Example:

```
python partA_scratch/csdis.py 0x40C91684 0x140
python partA_scratch/blscan.py 0x40FE9F8C
python partA_scratch/elf3.py
```

---

## 13. Addendum — the NP2K model registry (`0x2E4`/`0x2EE` are **model IDs**, not sizes)

This addendum was produced by an independent pass over the same image after the
main document was written. It **refines** §4.2/§5 (the `+0x00` row of the
descriptor table is mis-attributed there) and strengthens §7.1.

### 13.1 `0x40C9B434` is a 9-entry model-ID lookup, not an allocator

`VA 0x40C9B434` (called by both builders immediately before storing
`param+0x1C`) walks a 9 x 20-byte table at **VA `0xA02813330`**
(= `0xA02808000 + 0xB330`; file `0x4B1E330` — the `DATA_OFF=0x04B13000`,
`DATA_VA=0xA02808000` data region). It compares `w0` against `entry+0` and
`w1` against `entry+4`, and returns `entry+0xC`. [A]

```
VA 0x40C9B434: 096686d2  mov  x9,#0x3330
VA 0x40C9B438: 2950a0f2  movk x9,#0x281,lsl#16   ; x9 = 0xA02813330
VA 0x40C9B43C: 4901c0f2  movk x9,#0xa,lsl#32
VA 0x40C9B440: 0900e0f2  movk x9,#0,lsl#48
VA 0x40C9B444: e8031faa  mov  x8,xzr
VA 0x40C9B448: 2a110091  add  x10,x9,#4
VA 0x40C9B44C: 4bc15fb8  ldur w11,[x10,#-4]      ; model_id
VA 0x40C9B450: 7f01006b  cmp  w11,w0
VA 0x40C9B454: 81000054  b.ne #0x40c9b464
VA 0x40C9B458: 4b0140b9  ldr  w11,[x10]          ; arg1 / mode
VA 0x40C9B45C: 7f01016b  cmp  w11,w1
VA 0x40C9B460: a0000054  b.eq #0x40c9b474
VA 0x40C9B464: 08050091  add  x8,x8,#1
VA 0x40C9B468: 4a510091  add  x10,x10,#0x14      ; 20-byte records
VA 0x40C9B46C: 1f2500f1  cmp  x8,#9
VA 0x40C9B470: e3feff54  b.lo #0x40c9b44c
VA 0x40C9B474: 8a028052  mov  w10,#0x14
VA 0x40C9B478: 0825aa9b  umaddl x8,w8,w10,x9
VA 0x40C9B47C: 000d40b9  ldr  w0,[x8,#0xc]        ; returns registry index
VA 0x40C9B480: c0035fd6  ret
```

Table contents [A] (file `0x4B1E330`, 10 records shown; the 10th is past the
9-record loop and is a default/guard record):

| # | `+0x00` model_id | `+0x04` mode | `+0x08` | `+0x0C` index | `+0x10` |
|---:|---:|---:|---:|---:|---:|
| 0 | 700 | 0 | 3 | 0 | 0 |
| 1 | 710 | 0 | 3 | 1 | 0 |
| 2 | 720 | 0 | 3 | 2 | 0 |
| 3 | **740** | 0 | 3 | **3** | 0 |
| 4 | **750** | 0 | 3 | **4** | 0 |
| 5 | 760 | 0 | 3 | 5 | 0 |
| 6 | **744** | 0 | 3 | **6** | 0 |
| 7 | **754** | 0 | 3 | **7** | 0 |
| 8 | **770** | 0 | 3 | **8** | 0 |
| 9 | 910 | 0 | 0 | 2560 | 0 |

### 13.2 The builders select a model ID by mode, then store its index

`0x1F` builder (`0x40FE73C8`), allocate path [A]:

```
VA 0x40FE7550: 8b5c8052  mov  w11,#0x2e4        ; 740
VA 0x40FE7570: 3f150071  cmp  w9,#5             ; w9 = [frame+0x38] (mode)
VA 0x40FE7574: 095d8052  mov  w9,#0x2e8         ; 744
VA 0x40FE7580: 34018b1a  csel w20,w9,w11,eq     ; mode==5 ? 744 : 740
VA 0x40FE7584: e003142a  mov  w0,w20            ; lookup(model_id, 0)
VA 0x40FE7588: aa0200b9  str  w10,#3,[x21]      ; param+0x00 = 3
VA 0x40FE7590: a00a00fd  str  d0,[x21,#0x10]    ; param+0x10 = W, +0x14 = H
VA 0x40FE7594: aa1a00b9  str  w10,#2,[x21,#0x18]; param+0x18 = 2
VA 0x40FE7598: a7cff297  bl   #0x40c9b434
VA 0x40FE75A0: 143304b9  str  w20,[x24,#0x430]  ; global+0x430 = model_id
VA 0x40FE75A8: a01e00b9  str  w0,[x21,#0x1c]    ; param+0x1C = registry index
```

`0x20` builder (`0x40FE7B84`) [A]:

```
VA 0x40FE7D04: cb5d8052  mov  w11,#0x2ee        ; 750
VA 0x40FE7D24: 49608052  mov  w9,#0x302         ; 770
VA 0x40FE7D38: 4a5e8052  mov  w10,#0x2f2        ; 754
VA 0x40FE7D18: 5f1d0071  cmp  w10,#7            ; w10 = [frame+0x38]
VA 0x40FE7D28: 29018b1a  csel w9,w9,w11,eq      ; mode==7 ? 770 : 750
VA 0x40FE7D34: 5f190071  cmp  w10,#6
VA 0x40FE7D3c: 5501891a  csel w21,w10,w9,eq     ; mode==6 ? 754 : previous
```

So:

| cmd | mode | model ID | registry index |
|---:|---:|---:|---:|
| 0x1F | 5 | **744** (bird) | 6 |
| 0x1F | ≠5 | **740** (animal) | 3 |
| 0x20 | 7 | **770** (global) | 8 |
| 0x20 | 6 | **754** (airplane) | 7 |
| 0x20 | else | **750** (vehicle) | 4 |

This is consistent with §7.1 (0x1F loads the 1,083,248-byte `qdata_animal`
slot; 0x20 loads the 1,042,864-byte `qdata_vehicle` slot) and with the
expeed7-models catalog (740 animal, 744 bird, 750 vehicle, 754 airplane,
770 global).  It also shows the **model identity is a hard-coded numeric ID
selected by the frame mode**, not a string in the blob. [A]

### 13.3 Correction to the descriptor table

In §4.2/§5 the row labelled `+0x00` with `0x2E4`/`0x2EE` is a mis-attribution:
`param+0x00` is the constant **3** (`str w10,[x21]` with `w10=3`).  The
`0x2E4`/`0x2E8`/`0x2EE`/`0x2F2`/`0x302` values are the **model IDs** stored at
`global+0x430`, and the value stored at `param+0x1C` is the returned
**registry index 0..8**, not an opaque allocator handle.

Everything else in §4.2/§5 (one image pointer at `[obj+0x50]`, `s16` W/H at
`[obj+0x36]/[obj+0x38]`, `param+0x00=3`, `+0x08=ptr`, `+0x10=W`, `+0x14=H`,
`+0x18=2`) stands.
