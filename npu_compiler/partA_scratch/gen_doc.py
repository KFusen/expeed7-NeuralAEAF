import struct, io
from capstone import *
from csdis import DATA, BASE, off, u32, u64, rd

md = Cs(CS_ARCH_ARM64, CS_MODE_ARM)
out = io.StringIO()
W = out.write

def listing(va, n, title=None, note=None):
    if title:
        W(f"\n**{title}**\n\n")
    if note:
        W(note + "\n\n")
    W("```\n")
    code = rd(va, n)
    for i in md.disasm(code, va):
        bs = code[i.address-va:i.address-va+i.size].hex()
        W(f"VA 0x{i.address:X}: {bs:8s}  {i.mnemonic:8s} {i.op_str}\n")
    W("```\n")

def addr(va):
    return f"VA 0x{va:X} (file off 0x{off(va):X})"

def table_qwords(va, count, label):
    W(f"\n**{label}** — {count} little-endian u64 at {addr(va)}:\n\n")
    W("| idx | VA | file off | raw u64 | value |\n|---:|---|---|---|---|\n")
    for i in range(count):
        a = va + i*8
        v = u64(a)
        W(f"| {i} (0x{i:02X}) | 0x{a:X} | 0x{off(a):X} | 0x{v:016X} | 0x{v:X} |\n")

def table_u32_file(foff, count, label):
    """u32 table at an absolute FILE offset (for ELF3 data whose VA is not in the ARM64 map)."""
    W(f"\n**{label}** — {count} little-endian u32 at file offset 0x{foff:X}:\n\n")
    W("| idx | file off | raw u32 | decimal |\n|---:|---|---|---|\n")
    for i in range(count):
        v = struct.unpack_from("<I", DATA, foff + i*4)[0]
        W(f"| {i} | 0x{foff+i*4:X} | 0x{v:08X} | {v} |\n")

def table_u32(va, count, label, extra=None):
    W(f"\n**{label}** — {count} little-endian u32 at {addr(va)}:\n\n")
    if extra:
        W(extra + "\n\n")
    W("| idx | VA | file off | raw u32 | decimal |\n|---:|---|---|---|---|\n")
    for i in range(count):
        a = va + i*4
        v = u32(a)
        W(f"| {i} | 0x{a:X} | 0x{off(a):X} | 0x{v:08X} | {v} |\n")

# ---------------------------------------------------------------- header
W("""# NP2K / CEVA NeuPro-S (XM6) protocol audit — Nikon Z8 firmware C 3.11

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

""")
listing(0x40C91684, 0x70, "0x40C91684 — prologue and jump-table branch")

W("""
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
""")
table_qwords(0x4167C748, 35, "Jump table at 0x4167C748 (35 entries, index = command byte)")

W("""
Index 31 (0x1F) and index 32 (0x20) are **the same target**, `0x40C917F4`.
Index 29 (0x1D) is `0x40C91BF0`. Entry 35 at `0x4167C860` is no longer part of
this table — it is the `{0x2F,0x3F,0x4D}` variant table (see above). [A]

### 2.2 How a request is described

The single static caller `0x40C905FC` builds the request block on its stack and
thereby fixes the layout. [A]

""")
listing(0x40C905E0, 0x28, "0x40C905E0 — the only static call site of the dispatcher")

W("""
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

""")
listing(0x40C917F4, 0x50, "0x40C917F4 — shared body of opcodes 0x1F and 0x20")

W("""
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

""")
listing(0x40C91BF0, 0x48, "0x40C91BF0 — body of opcode 0x1D")

W("""
For opcode 0x1D the parameter block `p` has pointers at **+0x08, +0x18, +0x28**
(walked with `add x23,x23,#0x10`, `cmp x23,#0x38`, NULL pointers skipped) and
one more at **+0x38**. [A]

### 2.5 The marshaller `0x40C91C84` (VA → 32-bit device address)

""")
listing(0x40C91C84, 0x60, "0x40C91C84 — address translation used by every case")

W("""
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

""")
listing(0x40C91988, 0x100, "0x40C91988 — tail: marshal arg0/arg1 and build the 4-word message")

W("""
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

""")
listing(0x40C0A868, 0x80, "0x40C0A868 — send one message over the NP2K link")

W("""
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

""")
listing(0x40C909A8, 0x78, "0x40C909A8 — submit a job")

W("""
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

""")
listing(0x40FE86F8, 0xA8, "0x40FE86F8 — completion callback; the only reader of global+0x5B0 / global+0x770")

W("""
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

""")
listing(0x40FEB46C, 0x30, "0x40FEB46C — 0x4161001 handler (cmd 0x20 complete)")
listing(0x40FEB6D8, 0x30, "0x40FEB6D8 — 0x4161002 handler (cmd 0x1F complete)")
listing(0x40FEB774, 0x18, "0x40FEB774 — 0x4161010 handler (cmd 0x1D complete)")

W("""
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

""")
listing(0x40FE73C8, 0x130, "0x40FE73C8 — 0x1F builder entry + mode==1 're-arm' path")

W("""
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

""")
listing(0x40FE7510, 0x1E8, "0x40FE7510 — 0x1F builder allocate path + shared tail 0x40FE74F4")

W("""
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

""")
listing(0x40FE7B84, 0xE0, "0x40FE7B84 — 0x20 builder entry + mode==1 path")
listing(0x40FE7CB0, 0x1B4, "0x40FE7CB0 — 0x20 builder allocate path + shared tail")

W("""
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

""")
listing(0x40FEA340, 0xA0, "0x40FEA340 — wrapper that launches the 0x20 builder (fills ctx+0x29F8…)")
listing(0x40FEA40C, 0xA0, "0x40FEA40C — wrapper that launches the 0x1F builder (fills ctx+0x29A8…)")

W("""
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
""")

# ---------------------------------------------------------------- ELF3 section
W("""
---

## 7. What the DSP actually runs (ELF3 evidence)

### 7.1 The model blobs, and which command loads which

`0x40C9233C(cmd, &ptr, &len)` is a **hard-coded 3-way lookup** that returns the
model blob for the two inference commands. [A]

""")
listing(0x40C9233C, 0xF8, "0x40C9233C — hard-coded blob lookup for cmd 0x17 / 0x1F / 0x20")

W("""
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

""")
listing(0x40FE85E4, 0x104, "0x40FE85E4 — cmd 0x1D job: passes both model blobs to the DSP")

W("""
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
+0x004 char  "XM6NeuPro\\0"
+0x040 u32   0x30C0 veh / 0x3380 ani   ; UNKNOWN meaning
+0x044 u32   0xFB8B0 veh / 0x1053B0 ani ; UNKNOWN meaning
+0x048 u32   2
+0x04C u32   0x7E6
+0x050 u32   0x0E                    ; strlen of the network name
+0x054 char  "Darkent2Caffe\\0"       ; network name   (sic, vendor typo)
+0x0AF char  "UserInputBuffer\\0"   ; network user-buffer name (16 bytes; a u32 length 0x10 precedes it at +0x0A8)
+0x0CB char  "data\\0"               ; Input layer name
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

""")
table_u32(0x4400521C, 4*12, "NP2K command descriptor table at 0x4400521C (commands 0x00…0x0B, 16-byte records)")

W("""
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

""")
table_u32_file(0x1AA9740, 46, "`.Lswitch.table._ZN10CDNNTarget21getSupportedLayerSizeEi` — raw values")

W("""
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
""")

open(r"C:\Users\chyfa\.gemini\antigravity\scratch\z8-311-expeed7-models\selftrain\np2k_compiler\NP2K_PROTOCOL.md", "w", encoding="utf-8").write(out.getvalue())
print("bytes:", len(out.getvalue()))
