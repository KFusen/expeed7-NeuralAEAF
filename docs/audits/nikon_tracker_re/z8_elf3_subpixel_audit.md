# Nikon Z8 C 3.11 — ELF3 (CEVA NeuPro-S) Sub-Pixel Audit
## Can `0x1F` (People skeleton) / `0x20` (Bird skeleton) emit Q4 `x,y` without extra runtime latency?

**Audit type:** read-only, byte-verified reverse engineering  
**Primary input:** `/tmp/eg311.bin` (WSL `z8build`), 81,807,711 bytes  
**SHA-256:** `f85e0138e2f5e660ece8560de62e0d12cb795e0e14983e50f20b61dce906c46c`  
**Load base:** `0x40160000` (flat ARM64 image; ELF3 is embedded at EG offset `0x01635120`)  
**Secondary input (hashed, never modified):** `E:\3059\Z_8_0311.bin`, 99,051,117 bytes, SHA-256 `d67413c2ede6b9ce8887175f20700bd9fbad2a973a4820968c45503d15d80d96`

> **Important input distinction.** The official `E:\3059\Z_8_0311.bin` package is encoded/containerised: it contains **no `\x7fELF` byte sequence at all** (`count = 0`). All ELF3 VAs, EG offsets and bytes in this report come from the extracted EG image `/tmp/eg311.bin`, which is the only artifact that contains the `\x7fELF` at `0x01635120`. The E: file was only opened read-only for size/hash verification.

---

## 0. Verdict (unambiguous)

| Option | Verdict | Why |
|---|---|---|
| **A. Data-only patch** (`.data.external` / `.data.internal` floats, `AnchorBox_Table`, `OutmapSet_Table`, clamps) | **NO-GO** | The custom post-processor has **no image-size / stride / Q4 scale constants in data**. `AnchorBox_Table` contains only `(w,h)` anchors and cannot scale `x,y`. `OutmapSet_Table` only declares the feature-map grids; changing it breaks feature-map indexing. The only float tables are thresholds, score LUTs, and generic debug data. |
| **B. Read a raw float / pre-truncation buffer from shared DDR at H2** | **NO-GO for zero-latency Q4** | The final object is the 12-byte `{u16 x,y,w,h,score,cls}` array at `desc+8`. The big `0x60000` work buffer is CDNN **int16** tensor memory, not a float box buffer. H2 reads one additional `0xD0`-byte block, but it is not the box array and its format is unverified. Reconstructing boxes from raw maps on ARM would duplicate the DSP post-processing (sigmoid/exp/NMS) and add latency. |
| **C. CEVA-XM6 instruction patch** | **Required for any real Q4, but not byte-verified here — do not ship a guess** | The image has no checksum in the ELF3 loader, so a code patch is *possible in principle*, but the proprietary `ceva-elf-objdump` (CEVA-ToolBox V18.0.3) is not installed on this host and `win-lab` is not reachable. No exact instruction bytes are proposed without a decoder. |
| **Overall** | **NO-GO for zero-latency Q4 in C 3.11 as shipped** | Only C can produce it, and C cannot be certified from the available toolchain. A is impossible; B adds latency and is not a float/Q4 source. |

**What would change the verdict:** a CEVA-XM6 disassembly of `CAnimalDetectionPostprocess_Main` / `CVehicleDetectionPostprocess_Main` (and the inlined `DetectBoundingBoxes`) showing the final float→u16 conversion and stores, **or** a runtime dump proving that the `0xD0`-byte shared-DDR block contains Q4/float coordinates.

---

## 1. Inputs, method, and hard tool limitation

### 1.1 Inputs

| File | Size | SHA-256 | Use |
|---|---:|---|---|
| `/tmp/eg311.bin` | 81,807,711 | `f85e0138…c46c` | all byte offsets, ELF3 parse, table bytes, ARM64 disassembly |
| `E:\3059\Z_8_0311.bin` | 99,051,117 | `d67413c2…0d96` | read-only size/hash check; **no ELF magic**, not used for offsets |

### 1.2 Method

* `readelf` was run on an in-memory `memfd` slice of `/tmp/eg311.bin` (no temporary ELF file was created).
* ELF headers, program headers, section headers, `.symtab`, `.strtab` were parsed with Python `struct`.
* ARM64 code was disassembled with Capstone 5.0.7 in WSL `z8build`.
* CEVA-XM6 code was **not** disassembled: the CEVA-ToolBox binary (`ceva-elf-objdump.exe`, `ceva-elf-readelf.exe`) is absent from `C:\CEVA`, `C:\Program Files`, `E:\Tools`, and WSL; `ssh win-lab` cannot resolve/reach the lab host.

> **Strictness rule applied:** every CEVA instruction-level claim that could not be produced by a real CEVA decoder is marked **[UNVERIFIED]**. No opcode, patch byte or register-level effect was guessed. This is why the code-patch section deliberately stops at a verified patch *plan*, not fabricated bytes.

---

## 2. ELF3 structure and byte-exact mapping

### 2.1 ELF header at EG `0x01635120`

```
e_ident     7f 45 4c 46 01 01 01 00 00 00 00 00 00 00 00 00
e_type      2      (ET_EXEC)
e_machine   0xF5   (CEVA Processor Architecture Family)
e_version   1
e_entry     0x0
e_phoff     52
e_shoff     0x57B9E8
e_flags     0
e_ehsize    52
e_phentsize 32
e_phnum     11
e_shentsize 40
e_shnum     20
e_shstrndx  19
```

* ELF3 spans EG `0x01635120` … `0x01BB0E28` — **`0x57BD08` = 5,751,048 bytes**.
* Immediately after it: 8 zero bytes, then vehicle qdata at `0x01BB0E30`; animal qdata at `0x01CAF7E0`.
* Vehicle qdata size `0xFE9B0` (`1,042,864`) ends exactly at `0x01CAF7E0`; animal qdata size `0x108770` (`1,083,248`) ends at `0x01DB7F50`, inside the 81,807,711-byte image.

### 2.2 Program headers (`readelf -l`)

| # | Type | File off | VirtAddr | FileSiz | MemSiz | Flg | Section mapping |
|---:|---|---:|---:|---:|---:|---|---|
| 0 | LOAD | `0x0001A0` | `0x0` | `0x300` | `0x300` | R E | `.inttbl` |
| 1 | LOAD | `0x0004A0` | `0x0` | `0` | `0x4` | RW | `null_addr` |
| 2 | LOAD | `0x0004A0` | `0x10` | `0` | `0x3FF0` | RW | `__STACK_SECT` |
| 3 | LOAD | `0x0004A0` | `0x300` | `0x3A20` | `0x3A20` | R E | `.text.fw.internal` |
| 4 | LOAD | `0x003EC0` | `0x4000` | `0x42C9` | `0x42C9` | RW | `.data.internal` |
| 5 | LOAD | `0x0081C0` | `0x9000` | `0` | `0x37000` | RW | `FW_APP_WORKBUF`, `.data.internal.cdnn.memory` |
| 6 | LOAD | `0x0081A0` | `0x41CF0000` | `0x434480` | `0x434480` | R E | `.text.fw.external` + `.text` |
| 7 | LOAD | `0x43C640` | `0x42170000` | `0` | `0x80000` | RW | `FW_EXT_WORKBUF` |
| 8 | LOAD | `0x43C620` | `0x421F0000` | `0x4F9B8` | `0x4F9B8` | RW | `.data.external` |
| 9 | LOAD | `0x48BFE0` | `0x4223F9C0` | `0` | `0xBC` | RW | `.bss` |
| 10 | LOAD | `0x48BFE0` | `0x4223FA80` | `0` | `0x539B8` | RW | `__MALLOC_SECT`, `.data.external.clone` |

### 2.3 Section headers (`readelf -S`)

| # | Name | Addr | File off | Size | Flg |
|---:|---|---:|---:|---:|---|
| 1 | `.inttbl` | `0x0` | `0x1A0` | `0x300` | AX |
| 2 | `.text.fw.internal` | `0x300` | `0x4A0` | `0x3A20` | AX |
| 3 | `null_addr` | `0x0` | `0x4A0` | `0x4` | WA (NOBITS) |
| 4 | `__STACK_SECT` | `0x10` | `0x4A0` | `0x3FF0` | WA (NOBITS) |
| 5 | `.data.internal` | `0x4000` | `0x3EC0` | `0x42C9` | WA |
| 6 | `FW_APP_WORKBUF` | `0x9000` | `0x81C0` | `0x10000` | WA (NOBITS) |
| 7 | `.data.internal.cdnn.memory` | `0x19000` | `0x81C0` | `0x27000` | WA (NOBITS) |
| 8 | `.text.fw.external` | `0x41CF0000` | `0x81A0` | `0x23660` | AX |
| 9 | `.text` | `0x41D13660` | `0x2B800` | `0x410E20` | AX |
| 10 | `FW_EXT_WORKBUF` | `0x42170000` | `0x43C640` | `0x80000` | WA (NOBITS) |
| 11 | `.data.external` | `0x421F0000` | `0x43C620` | `0x4F9B8` | WA |
| 12 | `.bss` | `0x4223F9C0` | `0x48BFE0` | `0xBC` | WA (NOBITS) |
| 13 | `__ARG_SECT` | `0x4223FA7C` | `0x48BFD8` | `0` | W |
| 14 | `__MALLOC_SECT` | `0x4223FA80` | `0x48BFE0` | `0x4000` | WA (NOBITS) |
| 15 | `.data.external.clone` | `0x42243A80` | `0x48BFE0` | `0x4F9B8` | WA (NOBITS) |
| 16 | `.note.CEVA-arch` | `0x0` | `0x48BFD8` | `0x167EC` | M |
| 17 | `.symtab` | `0x0` | `0x4A27C4` | `0x87760` | — |
| 18 | `.strtab` | `0x0` | `0x529F24` | `0x519C4` | — |
| 19 | `.shstrtab` | `0x0` | `0x57B8E8` | `0xFE` | — |

`.symtab` holds **34,678** 16-byte entries (`0x87760 / 16`).

### 2.4 VA ↔ EG mapping used everywhere below

```
EG = 0x01635120 + (VA - segment_VA) + segment_file_offset

.text.fw.external : VA 0x41CF0000 -> EG 0x0163D2C0  (ELF off 0x0081A0)
.text             : VA 0x41D13660 -> EG 0x01660920  (ELF off 0x02B800)
.data.external    : VA 0x421F0000 -> EG 0x01A71740  (ELF off 0x43C620)
.text.fw.internal : VA 0x00000300 -> EG 0x016355C0  (ELF off 0x0004A0)
.data.internal    : VA 0x00004000 -> EG 0x01638FE0  (ELF off 0x003EC0)
```

The two qdata blobs are not ELF sections:

```
vehicle qdata : EG 0x01BB0E30, size 0x0FE9B0
animal  qdata : EG 0x01CAF7E0, size 0x108770
```

---

## 3. Relevant symbol and string inventory

### 3.1 Custom Animal/Vehicle post-processor (`.text`, `shndx = 9`)

| EG off | ELF off | VA | Size | Symbol |
|---|---:|---:|---:|---|
| `0x01660920` | `0x02B800` | `0x41D13660` | `0x1BC` | `CAnimalDetection_Initialize(tagCdnnNetwork_Private*, tagCdnnNetwork_CdnnQdata const&)` |
| `0x01660AE0` | `0x02BA20` | `0x41D13820` | `0x1A2` | `CAnimalDetection_Release(tagCdnnNetwork_Private*)` |
| `0x01660CA0` | `0x02BB80` | `0x41D139E0` | `0x4AA` | `CAnimalDetection_SetOutputDataBuffer(tagCdnnNetwork_Private*)` |
| `0x01661160` | `0x02C040` | `0x41D13EA0` | `0x8FC` | `CAnimalDetectionApi` |
| `0x01661A60` | `0x02C940` | `0x41D147A0` | `0x11DA` | `CAnimalDetectionPostprocess_Main` |
| `0x01662C40` | `0x02DB20` | `0x41D15980` | `0x1A` | `CAnimalDetectionPostProcess_CompareTmpBoxProbScore(void const*, void const*)` |
| `0x01663D60` | `0x02EC40` | `0x41D16AA0` | `0x1B8` | `CVehicleDetection_Initialize(...)` |
| `0x01663F20` | `0x02EE00` | `0x41D16C60` | `0x180` | `CVehicleDetection_Release(...)` |
| `0x016640A0` | `0x02EF80` | `0x41D16DE0` | `0x484` | `CVehicleDetection_SetOutputDataBuffer(...)` |
| `0x01664540` | `0x02F420` | `0x41D17280` | `0x8B8` | `CVehicleDetectionApi` |
| `0x01664E00` | `0x02FCE0` | `0x41D17B40` | `0x14DE` | `CVehicleDetectionPostprocess_Main` |
| `0x016662E0` | `0x0311C0` | `0x41D19020` | `0x1A` | `CVehicleDetectionPostProcess_CompareTmpBoxProbScore(void const*, void const*)` |

### 3.2 CEVA CDNN box-decode / detection / NMS helpers

| VA | Size | Symbol |
|---|---:|---|
| `0x41E6E7E0` | `0x28E` | `decodeBoundingBox(short*, short*, unsigned short*, short, uchar, uchar, uchar, bool)` |
| `0x41E6ED00` | `0x3EC` | `decodeBoundingBoxes(_decodeBoundingBoxesParams*)` |
| `0x41E6EA80` | `0x26A` | `decodeBoundingBoxForFasterRCNNFixedPt(...)` |
| `0x41FB3320` | `0x504` | `MathXM6DecodeBoundingBoxes<true>(_decodeBoundingBoxesParams*)` |
| `0x41FB3840` | `0x78C` | `MathXM6DecodeBoundingBoxes<false>(_decodeBoundingBoxesParams*)` |
| `0x41FB3FE0` | `0x9E8` | `MathXM6DetectionOutputNmsVec(short*, short const*, short const*, short const*, void*, _nmsParams*)` |
| `0x41FB49E0` | `0x95E` | `nmsVecC(short const*, short const*, short const*, short*, short*, _nmsProposalsParams*)` |
| `0x41EA09E0` | `0x3A2` | `nmsIs<short>(int, short*, short const*, short const*, short const*, short*, _nmsProposalsParams*)` |
| `0x41E70380` | `0x2DE` | `nmsIs<short>(int, short*, short const*, short const*, short const*, _nmsParams*)` |
| `0x41EA0DA0` | `0x1FA` | `nmsReorder(...)` |
| `0x41DE29E0` | `0x4C04` | `DetectionOutputLayer::forward()` |
| `0x41DE76C0` | `0x5DA` | `DetectionOutputLayer::decodeLayerParameters(void**, uchar**, void*, uint)` |
| `0x41D22320` | `0x324` | `CDNNNetworkInference` |

### 3.3 Calibration tables (`.data.external`, `shndx = 11`)

| EG off | VA | Size | Symbol / bytes |
|---|---:|---:|---|
| `0x01A72EC8` | `0x421F1788` | 12 | `..._OutmapSet_Table` `18 00 10 00 02 00 0c 00 08 00 02 00` = `[24,16,2,12,8,2]` |
| `0x01A72ED4` | `0x421F1794` | 16 | `cAnimalDetectionPostprocess_AnchorBox_Table` `07 00 07 00 3c 00 3c 00 a0 00 8c 00 c8 00 c8 00` = `(7,7) (60,60) (160,140) (200,200)` |
| `0x01A72EE4` | `0x421F17A4` | 4 | `..._AnchorNo_Table` `00 01 02 03` |
| `0x01A72EE8` | `0x421F17A8` | 20 | `..._ClassEffectiveTh_Table` `[941,941,801,801,801,801,941,941,801,801]` |
| `0x01A72EFC` | `0x421F17BC` | 20 | `..._ClassReferenceTh_Table` `[300] x 10` |
| `0x01A72F10` | `0x421F17D0` | 12 | `..._Threshold_Table` `[0.3, 0.5, 0.8]` (`9a99993e 0000003f cdcc4c3f`) |
| `0x01A72F1C` | `0x421F17DC` | 48,000 | `cAnimalDetectionPostprocess_Cv_Table` (12 × 1000 float32 blocks) |
| `0x01A7EA9C` | `0x421FD35C` | 24 | `cAnimalDetectionPostprocess_CvIndex_Table` |
| `0x01A7EAB4` | `0x421FD374` | 16 | `cVehicleDetectionPostprocess_AnchorBox_Table` `(11,11) (35,35) (90,90) (175,175)` |
| `0x01A7EAC4` | `0x421FD384` | 4 | `..._AnchorNo_Table` `00 01 02 03` |
| `0x01A7EAC8` | `0x421FD388` | 16 | `..._ClassEffectiveTh_Table` `[981] x 8` |
| `0x01A7EAD8` | `0x421FD398` | 16 | `..._ClassReferenceTh_Table` `[300] x 8` |
| `0x01A7EAE8` | `0x421FD3A8` | 12 | `..._Threshold_Table` `[0.3, 0.5, 0.8]` |
| `0x01A7EAF4` | `0x421FD3B4` | 128,000 | `cVehicleDetectionPostprocess_Cv_Table` (32 × 1000 float32 blocks) |
| `0x01A9DEF4` | `0x4221C7B4` | 64 | `cVehicleDetectionPostprocess_CvIndex_Table` |
| `0x01A9DF3C` | `0x4221C7FC` | 12 | `..._OutmapSet_Table` `[24,16,2,12,8,2]` |

Exact Cv first/last bit patterns:

```
ANI_CV first 0x3A7DC161  last 0x3F7C6562
VEH_CV first 0x3C23DB3C  last 0x3F800000
```

### 3.4 Relevant strings (`.data.external`)

| VA | String |
|---:|---|
| `0x4221D193` | `Start inference #layers ` |
| `0x4221D4D2` | `UserInputBuffer` |
| `0x4221D524` | `EXTERNAL_USER_MEM` |
| `0x42227457` | `Number of Output Buffers:` |
| `0x42227474` | `Number of Outputs in the Buffer:` |
| `0x42227497` | `Output Dimension X:` |
| `0x422274AD` | `Output Dimension Y:` |
| `0x422274C3` | `Num. of output channels maps:` |
| `0x4222762F` | `Scale` |
| `0x42227640` | `Output` |
| `0x42231D8C` | `Error: An output buffer to the network was defined without matching output layer buffer or more than one defined to same output` |
| `0x422321AC` | `Error: User Output buffer doesn't align with network output dimensions` |
| `0x422322B4` | `Error: Defined User Output buffer is small than network output buffer memory size` |
| `0x422323BC` | `Error: Failed to copy network output buffer to user memory buffer` |
| `0x4223E6A4` | `Error: User defined output buffer is too small to contain the network's output` |

There is **no** `AnchorBox` / `YOLO` / `region` / `detection_out` string. The names `AnchorBox`, `OutmapSet`, `Cv` exist only as ELF3 symbol names.

---

## 4. The actual output path: 12-byte box array, descriptor, and work block

### 4.1 ARM64 H2 reads the array (byte-verified)

`H2` starts at VA `0x40FE76A8`, file `0x00E876A8` (`VA - 0x40160000`). The listing below is a **selection of the relevant instructions, not a contiguous dump** (addresses are exact):

```
40fe76d8  f30300aa  mov  x19, x0                 ; stream/frame context
40fe76dc  c8f243b9  ldr  w8, [x22, #0x3f0]       ; mode; 1 = 0x1F People skeleton
40fe76e0  1f050071  cmp  w8, #1
40fe76e4  41120054  b.ne 0x40fe792c              ; other modes use another path
40fe76e8  d50a42f9  ldr  x21, [x22, #0x410]      ; desc = [global + 0x410]
40fe76ec  ad024079  ldrh w13, [x21]              ; count = u16[desc + 0]
40fe76f0  b70640f9  ldr  x23, [x21, #8]          ; boxes = u64[desc + 8]
40fe76f4  cd0a0034  cbz  w13, 0x40fe784c         ; 0 boxes -> skip
...
40fe770c  74420091  add  x20, x19, #0x10         ; bucket base/aux
40fe7710  f91a0091  add  x25, x23, #6            ; x25 = box + 6
40fe771c  280b8079  ldrsh x8, [x25, #4]          ; cls  = i16[box + 10]
40fe7720  1f2500f1  cmp  x8, #9
40fe7724  a8080054  b.hi 0x40fe7838              ; class 0..9
...
40fe7768  2da35f78  ldurh w13, [x25, #-6]        ; x = u16[box + 0]
40fe776c  2fc35f78  ldurh w15, [x25, #-4]        ; y = u16[box + 2]
40fe77c0  2de35f78  ldurh w13, [x25, #-2]        ; w = u16[box + 4]
40fe77ec  2c034079  ldrh  w12, [x25]             ; h = u16[box + 6]
40fe781c  28074079  ldrh  w8,  [x25, #2]         ; score = u16[box + 8]
...
40fe77bc  2d3c0029  stp   w13, w15, [x1]         ; scaled x,y -> bucket entry +0/+4
40fe77e8  6c0900b9  str   w12, [x11, #8]         ; scaled w   -> +8
40fe7818  6c0d00b9  str   w12, [x11, #0xc]       ; scaled h   -> +0xC
40fe7820  681500b9  str   w8,  [x11, #0x14]      ; score      -> +0x14
```

**Proven 12-byte layout** (`[A]`):

```
offset  type  field
0x00    u16   x
0x02    u16   y
0x04    u16   w
0x06    u16   h
0x08    u16   score
0x0A    i16   cls
```

`count` is `u16` at `desc+0` (the `ldrh` at `0x40FE76EC`); `boxes` is a 64-bit pointer at `desc+8` (`0x40FE76F0`). The loop advances the box pointer by `0xC` bytes (`0x40FE783C add x25,x25,#0xC`).

### 4.2 The descriptor is inside the DSP work block

The 0x1F builder at `0x40FE73C8` allocates a 0x78AC0-byte work block and sets:

```
40fe7530  150c40f9  ldr  x21, [x0, #0x18]       ; x21 = work block base (CPU VA)
...
40fe74ec  ab020191  add  x11, x21, #0x40         ; x11 = block + 0x40
40fe7500  0b0b02f9  str  x11, [x24, #0x410]      ; [global + 0x410] = block + 0x40
...
40fe75a4  e90f1532  mov  w9, #0x7800             ; buffer-1 length
40fe75b0  a8020391  add  x8, x21, #0xC0          ; first sub-buffer
40fe75b4  a95200b9  str  w9, [x21, #0x50]        ; block+0x50 = 0x7800
40fe75c8  a82600f9  str  x8, [x21, #0x48]        ; block+0x48 = block+0xC0
```

So:

```
desc       = block + 0x40
desc+0     = count      (DSP writes; H2 reads)
desc+8     = box pointer (DSP writes; H2 reads)
builder sets [block+0x48] = block+0xC0
```

The probe does exactly the same (`z8_probe_np2k.c` lines 1179–1224): reads `[global+0x410]`, `count=u16[desc]`, `boxes=u64[desc+8]`, then writes `u16[desc]=0` so Nikon's H2 loop is skipped. That is why only the probe reads the 0x1F array.

For 0x20 the analogous fields are `[global+0x5D8]` and the same `block+0x40` / `block+0x48` layout; H3 is at `0x40FE7E68`.

### 4.3 Exact work-block layout (from the builder instructions)

0x1F (`block` size `0x78AC0`, `[global+0x438] = block`, `[global+0x410] = block+0x40`):

| Block off | Len | Meaning |
|---:|---:|---|
| `+0x00` | 4 | image descriptor tag `3` |
| `+0x08` | 8 | image data pointer |
| `+0x10` | 8 | `W,H` (u16 pair; 384,256 runtime) |
| `+0x18` | 4 | tag2 `2` |
| `+0x1C` | 4 | opaque handle from `0x40C9B434` |
| `+0x40` | 4 | **box count** (DSP-written) |
| `+0x48` | 8 | **box pointer** (initialized to `block+0xC0`) |
| `+0x50` | 8 | `0x7800` (length of buffer 1) |
| `+0x58` | 8 | pointer `block+0x78C0` (buffer 2) |
| `+0x60` | 8 | `0x60000` (length of buffer 2) |
| `+0x68` | 8 | pointer `block+0x678C0` (buffer 3) |
| `+0x70` | 8 | `0x1000` |
| `+0x78` | 8 | pointer `block+0x688C0` (buffer 4) |
| `+0x80` | 8 | `0x100` |
| `+0x88` | 8 | pointer `block+0x689C0` (buffer 5) |
| `+0x90` | 8 | `0x100` |
| `+0x98` | 8 | pointer `block+0x68AC0` (buffer 6) |
| `+0xA0` | 8 | `0x10000` |

0x20 (`block` size `0x77AC0`, `[global+0x600] = block`, `[global+0x5D8] = block+0x40`):

| Block off | Len | Meaning |
|---:|---:|---|
| `+0x40` | 4 | box count (DSP-written) |
| `+0x48` | 8 | box pointer (initialized to `block+0xC0`) |
| `+0x50` | 8 | `0x6800` |
| `+0x58` | 8 | pointer `block+0x68C0` (buffer 2) |
| `+0x60` | 8 | `0x60000` |
| `+0x68` | 8 | pointer `block+0x668C0` (buffer 3) |
| `+0x70` | 8 | `0x1000` |
| `+0x78` | 8 | pointer `block+0x678C0` (buffer 4) |
| `+0x80` | 8 | `0x100` |
| `+0x88` | 8 | pointer `block+0x679C0` (buffer 5) |
| `+0x90` | 8 | `0x100` |
| `+0x98` | 8 | pointer `block+0x67AC0` (buffer 6) |
| `+0xA0` | 8 | `0x10000` |

All offsets/lengths above are directly encoded in the two builders (`0x40FE74EC..0x40FE763C` and `0x40FE7D5C..0x40FE7DFC`).

### 4.4 H2 truncates to integer before the stock UI sees it

For the mode-1 skeleton path, H2 does not pass the model coordinates through directly. It applies a per-stream scale and offset and shifts right 10:

```
40fe7740  6dba42a9  ldp  x13,x14,[x19,#0x28]
40fe775c  6d1240f9  ldr  x13,[x19,#0x20]
40fe7770  e103c03d  ldr  q1,[sp]              ; offsets {+0x20,+0x28}
40fe777c  cf7d0f9b  mul  x15,x14,x15          ; scale [+0x30] * y
40fe7784  cd7d0d9b  mul  x13,x14,x13          ; scale [+0x30] * x
40fe7790  0084e14e  add  v0.2d,v0.2d,v1.2d
40fe7794  0028a10e  xtn  v0.2s,v0.2d
...
40fe77b0  0004360f  sshr v0.2s,v0.2s,#0xa     ; >> 10
40fe77bc  2d3c0029  stp  w13,w15,[x1]         ; integer x,y
```

This is a second, independent integer truncation point. **Even if ELF3 emitted Q4, stock H2 would produce `Q4 * scale >> 10` and overflow/mis-scale it.** The probe bypasses H2 (it zeroes `count`), so the probe can consume Q4 if ELF3 emitted it — but the stock UI cannot without an H2 change.

### 4.5 Real-run corroboration (C 4.73 probe, same 12-byte contract)

`C:\Users\chyfa\Downloads\Z8BRNP2K.BIN` (2,048 B, SHA-256 `b2d1aab1…9cd30`) contains canonical 16-byte probe boxes at file offset `0x100` (probe format `{u16 x,y,w,h; u32 cls; u32 score}`). The first records are:

```
x=217 y=107 w=27 h=27 cls=5 score=785
x=181 y=107 w=28 h=28 cls=6 score=633
x=202 y= 86 w= 6 h= 6 cls=0 score=592
x=190 y= 89 w= 8 h= 8 cls=4 score=513
x=219 y=134 w=42 h=39 cls=7 score=487
...
```

These are **integer model-pixel coordinates 0..383 / 0..255**, not `x*16`. The probe source (`np2k_unpack_box12`, lines 328–351) copies the 12-byte array verbatim; it does not scale. This is corroboration only (C 4.73 run), not a C 3.11 byte source.

---

## 5. ELF3 data-only Q4 feasibility

### 5.1 Exhaustive constant scan

The only writable data sections are `.data.internal` (`0x4000..0x82C9`) and `.data.external` (`0x421F0000..0x4223F9B8`). A scan for the exact IEEE-754 bit patterns `384.0f`, `256.0f`, `383.0f`, `255.0f`, `16.0f`, `0.0625f`, `6144.0f`, and `4096.0f` gives:

| Constant | `.data.internal` | `.data.external` | `.text` / `.text.fw.external` |
|---|---:|---:|---:|
| `384.0f` (`0x43C00000`) | 0 | 0 | 0 |
| `383.0f` (`0x43BF8000`) | 0 | 0 | 0 |
| `256.0f` (`0x43800000`) | 0 | 0 | 2 (generic `DetectionOutputLayer` code: VA `0x41DE532C`, `0x41E9A1A8`) |
| `255.0f` (`0x437F0000`) | 0 | 0 | 0 |
| `16.0f` (`0x41800000`) | 0 | 0 | 2 outside the custom post-process (VA `0x41CF74EA`, `0x41D0D214`) |
| `0.0625f` (`0x3D800000`) | 0 | 1 **inside `ANI_Cv_Table`** (VA `0x421FC08C`) | 0 |
| `6144.0f` | 0 | 0 | 0 |
| `4096.0f` | 0 | 44 (generic debug table `gmstDebuggerErrorTable`) | 3 (generic helpers) |

The `0.0625f` hit is **not** a scale constant: it is one entry in the monotone `Cv_Table` LUT (neighbouring values `0.062088…`, `0.0625`, `0.062785…`). It has no special role.

There is no `image_width` / `image_height` / `stride_q4` / `q4_scale` symbol or table. The `.data.internal` 16/255/256/383 occurrences are incidental packed bytes (DMA/queue/CDNN data), not a post-process scale table.

### 5.2 Why each data-only candidate fails

* **`AnchorBox_Table` (w,h anchors, model pixels).** It supplies only `w,h`; `x,y` are derived from `(grid_x + sigmoid(tx)) * stride` and `(grid_y + sigmoid(ty)) * stride`. Scaling the anchors cannot scale `x,y`.
* **`OutmapSet_Table` (24×16 and 12×8 grids).** If changed to larger grids, the post-processor would index cells that do not exist in the 24×16 / 12×8 feature maps. If changed to encode Q4 in the low bits, the code still interprets the fields as integer `W,H`.
* **`Cv_Table` / `CvIndex_Table`.** They are per-channel score→probability LUTs (`12 × 1000` and `32 × 1000` float32 blocks, exactly `N_classes` related). They affect scores, not geometry.
* **`Threshold_Table` / `ClassEffectiveTh` / `ClassReferenceTh`.** They affect score thresholds and NMS, not coordinates.
* **Border clamp.** There is no `383` / `255` / `6143` / `4095` data table; the clamp is encoded in CEVA instructions, not in `.data.*`.
* **Input size.** `384×256` is hard-baked in the qdata metadata (`data` descriptor W at `+0x4A`, H at `+0x4E`, u16 mirror at `+0x60`; see §6.2) and in the runtime image descriptor. It is not a post-process scale field.

**Conclusion: no combination of `.data.external` / `.data.internal` writes can turn integer `0..383 / 0..255` into `x*16 / y*16`. Data-only Q4 is NO-GO.**

---

## 6. Shared-DDR / raw-buffer Q4 feasibility

### 6.1 What is actually visible to AArch64

The whole `0x78AC0` (0x1F) / `0x77AC0` (0x20) work block is in shared DDR, and the ARM side already holds its CPU VA (`[global+0x438]` / `[global+0x600]`). H2 can read any byte of it.

The box array itself is the small `u16` array at `desc+8` (initialized `block+0xC0`). That is the only object the probe reads. It is integer-truncated.

### 6.2 The big `0x60000` buffer is CDNN int16 tensor memory

The work block’s second buffer is `0x60000` bytes (`block+0x78C0` for 0x1F, `block+0x68C0` for 0x20). This is the CDNN external tensor/work area. The shipped qdata graphs are **conv/bn/scale/activation/maxpool stacks ending in a plain conv** (`layer13-conv`, `layer19-conv` / `layer20-conv`); their tensors are INT16 quantized, not float. There is no float output tensor in the qdata.

The model metadata is byte-verified at:

| Blob | Base EG | `meta_size` | `weights_size` | `data` descriptor EG | `W` | `H` | `u16 W` |
|---|---:|---:|---:|---:|---:|---:|---:|
| vehicle | `0x01BB0E30` | `0x30C0` | `0x0FB8B0` | `0x01BB1F36` | 384 | 256 | 384 |
| animal | `0x01CAF7E0` | `0x3380` | `0x1053B0` | `0x01CB0A06` | 384 | 256 | 384 |

So the `384×256` input shape is **hard-baked in the qdata `data` descriptor** (and in the runtime image descriptor), not configurable through the post-process tables. Changing it would require a model with matching weights/feature-map shapes, not a post-process patch.

### 6.3 H2’s extra `0xD0`-byte copy is not the box array

At `0x40FE7914` H2 also does:

```
40fe7914  682640f9  ldr  x8, [x19, #0x48]
40fe7918  021a8052  mov  w2, #0xD0
40fe791c  a10e40f9  ldr  x1, [x21, #0x18]       ; x21 = block+0x40; +0x18 = block+0x58
40fe7920  00010491  add  x0, x8, #0x100
40fe7924  f74b0a94  bl   0x4127A900             ; memcpy(dst, block+0x58, 0xD0)
```

`block+0x58` is the **buffer-2 pointer** (`block+0x78C0` for 0x1F), not the 12-byte box pointer at `block+0x48`. This is the only additional shared-DDR block H2 reads. It is a 208-byte Nikon block whose format is **not** known from the available data; it is likely a diagnostic/telemetry record, but that is **[B]**, not proven. It is a legitimate candidate for a future runtime dump, but it is **not** proven to contain Q4 or float boxes.

### 6.4 Why reconstructing from raw maps is not “zero extra latency”

If one read the int16 feature maps from `0x60000` and decoded them on AArch64, one would have to redo:
* per-cell/per-anchor `sigmoid(tx/ty/obj)`, `exp(tw/th)`, anchor multiply;
* border clamp;
* per-class thresholds;
* class-aware NMS;
* score/class packing.

That is the entire DSP post-processor, on the ARM, after the DSP returns. It adds CPU time and a second implementation, and the int16 maps are pre-sigmoid/logit values, not Q4 coordinates. **NO-GO for zero-latency Q4.**

---

## 7. CEVA-XM6 code patch: required, but not byte-certified here

### 7.1 The loader has no checksum

The ARM64 ELF3 loader at `0x40C92194` (called from `0x40C91FC8`) validates `\x7fELF`, walks `PT_LOAD` entries, and copies each segment with `memcpy`/`memset`:

```
40c921bc  a8064039  ldrb w8,[x21,#1]     ; 'E'
40c921c0  1f150171  cmp  w8,#0x45
40c921c4  a10a0054  b.ne 0x40c92318
40c921c8  a80a4039  ldrb w8,[x21,#2]     ; 'L'
40c921cc  1f310171  cmp  w8,#0x4c
40c921d0  410a0054  b.ne 0x40c92318
40c921d4  a80e4039  ldrb w8,[x21,#3]     ; 'F'
40c921d8  1f190171  cmp  w8,#0x46
40c921dc  e1090054  b.ne 0x40c92318
...
40c92248  3f050071  cmp  w9,#1           ; PT_LOAD
40c9224c  01060054  b.ne 0x40c9230c
...
40c922b0  d35c0094  bl   0x40CA95FC       ; memcpy segment
```

There is no hash/signature check on the code bytes. A code patch in the `.text` segment is therefore **loadable in principle**. This does not make it safe or correct.

### 7.2 Where the patch would have to go

The custom path is entirely inside the 0x434480-byte executable segment `0x41CF0000..0x42124480`:

```
CAnimalDetectionPostprocess_Main        0x41D147A0  size 0x11DA
CVehicleDetectionPostprocess_Main       0x41D17B40  size 0x14DE
CAnimalDetectionApi                     0x41D13EA0  size 0x08FC
CVehicleDetectionApi                    0x41D17280  size 0x08B8
CAnimalDetection_SetOutputDataBuffer    0x41D139E0  size 0x04AA
CVehicleDetection_SetOutputDataBuffer   0x41D16DE0  size 0x0484
```

The inlined `CAnimalDetectionPostProcess_DetectBoundingBoxes` / `CVehicleDetectionPostProcess_DetectBoundingBoxes` have no standalone symbol; only their function-local static `OutmapSet_Table` symbols survived, proving the function names. The final `u16` array write is inside one of these `*_Main` bodies (or a helper they call).

The last basic blocks of the animal `Main` are at `.LBB0_68 = 0x41D15910`, `.LBB0_69 = 0x41D1591A`, `.LBB0_70 = 0x41D1591C`, `.LBB0_49 = 0x41D15960`; the function ends at `0x41D1597A`, immediately before the 26-byte comparator at `0x41D15980`. This is the most likely region for the final result pack/store, but it is **[UNVERIFIED]** without a CEVA decoder. The executable segment is exactly `0x434480` bytes (`0x41CF0000..0x42124480`); there is **no slack inside the PT_LOAD** before `.data.external`. A multi-instruction trampoline would have to reuse a dead function (e.g. one of the `CMdcskNp_*` bodies) or a proven code cave, which increases risk substantially.

### 7.3 What the patch would have to do

For Q4, every stored coordinate would have to become:

```
x_q4 = clamp(round(x_float * 16), 0, 6143)
y_q4 = clamp(round(y_float * 16), 0, 4095)
w_q4 = clamp(round(w_float * 16), 0, 6143)
h_q4 = clamp(round(h_float * 16), 0, 4095)
score, cls, count unchanged
```

Alternatively, if the post-processor already has a fixed-point path, change its final right-shift from `>>0` to `>>(0-4)` (i.e. remove a 4-bit truncation) and adjust the clamps. That can only be decided by seeing the actual instructions.

The patch must be applied **after NMS** (or the NMS IoU must be proven scale-invariant; a uniform ×16 is IoU-invariant mathematically, but integer rounding and clamp change candidate geometry, so post-NMS is safer). It must not touch `score` or `cls`.

### 7.4 Why no patch bytes are given

A CEVA-XM6 instruction is not a fixed 32-bit ARM-like word; the code is a VLIW stream with 16/32-bit slots, predicates, and delay/bundle constraints. Without `ceva-elf-objdump`:

* we cannot identify the exact final conversion/store instructions;
* we cannot know whether a `*16` can be folded into an existing immediate or needs an extra slot;
* we cannot guarantee that a byte substitution preserves the bundle/predicate semantics;
* we cannot certify the clamp encodings.

The local host has no CEVA-ToolBox (`C:\CEVA` absent; no `ceva-elf-objdump.exe` anywhere on C:/E:); `win-lab` (the machine named in `build_coexist_nikondma.py`, which used CEVA-ToolBox V18.0.3) does not resolve or accept SSH from this host. **No opcode or patch byte is guessed in this report.**

### 7.5 Risk if an unverified patch is attempted

| Risk | Effect |
|---|---|
| VLIW bundle/predicate corruption | DSP hangs, wrong boxes, or boot/session failure |
| FP rounding/saturation | coordinates off by ±1..±16, negative wrap, or `0xFFFF` |
| Clamp unchanged | `x*16` can exceed 6143/4095, wrapping `u16` and producing false boxes |
| NMS before scaling | IoU/candidate ordering changes; duplicate/suppressed boxes |
| H2 still applies `>>10` | stock UI sees 16×-scaled coordinates, overflow/wrong position |
| No checksum | a bad patch is accepted by the loader and only fails at runtime |
| Detection model coupling | anchors/stride/threshold tables are shared with detection; a global scale can break non-skeleton classes |

---

## 8. What a verified Q4 contract would look like

If a CEVA-XM6 decoder becomes available, the target contract is:

| Field | Stock | Q4 target |
|---|---|---|
| `x` | `u16`, 0..383 | `u16`, 0..6143 (`x*16`) |
| `y` | `u16`, 0..255 | `u16`, 0..4095 (`y*16`) |
| `w` | `u16`, pixels | `u16`, 0..6143 (`w*16`) |
| `h` | `u16`, pixels | `u16`, 0..4095 (`h*16`) |
| `score` | `u16`, unchanged | `u16`, unchanged |
| `cls` | `i16`, unchanged | `i16`, unchanged |
| `count` | `u16`, unchanged | `u16`, unchanged |

The probe’s `np2k_unpack_box12` would then need a Q4-aware consumer (divide by 16 for display or keep 1/16-pixel units). Nikon’s H2 `>>10` path would need a matching change or must continue to be bypassed.

**Verification (once a patch exists):**
1. Boot C 3.11 with the probe and the patched ELF3.
2. Capture `desc`, `count`, `boxes`, and the first 12 bytes of every box for a fixed scene.
3. Confirm `x & 0xF` / `y & 0xF` are non-zero for at least one real detection.
4. Confirm all values are ≤ 6143/4095 and non-decreasing under a slow pan.
5. Compare the Q4/16 values with stock integer boxes on the same frames; the difference must be < 1 pixel.
6. Confirm `score`/`cls`/count are byte-identical to stock for the same detections.
7. Confirm no change for non-0x1F/0x20 IPU classes.

---

## 9. Open questions

1. **Exact CEVA-XM6 instructions** that convert the final float box to `u16` and store it at `desc+8 + 12*i`. Needs `ceva-elf-objdump -d -C`.
2. **Whether the `0xD0`-byte buffer-2 block** (`block+0x58` pointer, copied by H2 at `0x40FE7914`) contains higher-precision/float coordinates. Needs a runtime dump of `block+0x78C0` (0x1F) / `block+0x68C0` (0x20), first 0xD0 bytes.
3. **Whether buffer 3 (`0x1000`) or buffer 6 (`0x10000`)** holds an intermediate candidate list in Q? or float form. Needs a runtime dump or a CEVA decode of `CAnimalDetection_SetOutputDataBuffer` / `*_Main`.
4. **Exact NMS IoU and class-awareness** in `MathXM6DetectionOutputNmsVec` / `nmsVecC`; not decoded here.
5. **Whether the DSP’s internal candidate array** is already fixed-point and could be exposed with a smaller patch than recomputing coordinates.

None of these can be answered from the static ELF3 data alone with the toolchain available on this host.

---

## 10. Commands run (reproducible, read-only)

All commands read `/tmp/eg311.bin`; none write to it or to E:.

### 10.1 Image identity

```powershell
wsl -d z8build -- sha256sum /tmp/eg311.bin
wsl -d z8build -- ls -l /tmp/eg311.bin
Get-FileHash 'E:\3059\Z_8_0311.bin' -Algorithm SHA256
```

### 10.2 ELF3 headers without creating a temp file

```powershell
$code = @'
import os,subprocess
base=0x01635120
d=open("/tmp/eg311.bin","rb").read()
e=d[base:]
fd=os.memfd_create("elf3")
os.write(fd,e)
os.set_inheritable(fd,True)
for a in (["-h"],["-l"],["-S"]):
    r=subprocess.run(["readelf"]+a+[f"/proc/self/fd/{fd}"],pass_fds=(fd,),
                     capture_output=True,text=True)
    print(r.stdout)
'@
$code | wsl -d z8build -- python3 -
```

### 10.3 H2 / builder disassembly

```powershell
$code = @'
import struct
from capstone import *
D=open("/tmp/eg311.bin","rb").read(); B=0x40160000
md=Cs(CS_ARCH_ARM64,CS_MODE_ARM)
for va,n in ((0x40FE76A8,0x7C0),(0x40FE73C8,0x2E0),(0x40FE7B84,0x2E0)):
    c=D[va-B:va-B+n]
    print("---",hex(va))
    for i in md.disasm(c,va):
        print(f"0x{i.address:X}: {c[i.address-va:i.address-va+i.size].hex():8s} {i.mnemonic:8s} {i.op_str}")
'@
$code | wsl -d z8build -- python3 -
```

### 10.4 Calibration table bytes

```powershell
$code = @'
D=open("/tmp/eg311.bin","rb").read()
for off,n in ((0x1A72EC8,12),(0x1A72ED4,16),(0x1A72EE8,20),
              (0x1A72EFC,20),(0x1A72F10,12),(0x1A7EA9C,24),
              (0x1A7EAB4,16),(0x1A7EAC8,16),(0x1A7EAD8,16),
              (0x1A7EAE8,12),(0x1A9DEF4,64),(0x1A9DF3C,12)):
    print(hex(off), D[off:off+n].hex())
'@
$code | wsl -d z8build -- python3 -
```

### 10.5 CEVA disassembly (needs the missing toolchain)

On the lab machine where CEVA-ToolBox V18.0.3 exists:

```powershell
C:\CEVA\CEVA-ToolBox_Tools\cevatools\bin\ceva-elf-objdump.exe -d -C <elf3.elf>
```

The ELF3 slice for that command is `/tmp/eg311.bin[0x01635120:0x01BB0E28]` (not written to disk in this audit).

---

## 11. Key findings summary

1. **ELF3 is a 5,751,048-byte ELF32 at EG `0x01635120`**, with 11 PT_LOADs, 20 sections, 34,678 symbols, and no internal checksum in its loader. It ends at `0x01BB0E28`; the two qdata models follow at `0x01BB0E30` / `0x01CAF7E0`.
2. **The final output is the 12-byte `{u16 x,y,w,h,score,i16 cls}` array**, read by H2 at `0x40FE76EC`/`0x40FE76F0` (count at `desc+0`, pointer at `desc+8`).
3. **The descriptor is `block+0x40`**, and the builder initializes the box pointer to `block+0xC0`; the block is shared DDR and directly visible to AArch64.
4. **The custom post-process tables contain no Q4/image-size/stride scale constant**. `AnchorBox_Table` is only `(w,h)`; `OutmapSet_Table` is only the 24×16 / 12×8 grid; `Cv_Table` is a score LUT; thresholds are scores/NMS. Float `384/256/383/255/16` are absent from `.data.internal`/`.data.external`; the only `0.0625` is an entry inside `Cv_Table`.
5. **`384×256` is hard-baked in the qdata metadata** (`data` descriptor `+0x4A/+0x4E`, u16 mirror `+0x60`) and in the runtime image descriptor, not in a post-process scale field.
6. **H2 independently truncates to integer** via `(coord*scale + offset) >> 10`, so stock H2 cannot preserve Q4 even if ELF3 produced it.
7. **No float box buffer was found.** The `0x60000` work buffer is CDNN int16 tensor memory; H2’s extra `0xD0` copy is a separate 208-byte block, not the 12-byte array, and its format is unverified.
8. **Only a CEVA-XM6 instruction patch can produce Q4**, and it is not certified here because the CEVA-ToolBox/`ceva-elf-objdump` is unavailable and `win-lab` is unreachable. No patch bytes were invented.

---

## 12. Changed path

**Written (only):**

```
E:\z8_reid_train\nikon_tracker_re\z8_elf3_subpixel_audit.md
```

**Not modified:**

```
/tmp/eg311.bin
E:\3059\Z_8_0311.bin
C:\Users\chyfa\.gemini\antigravity\scratch\z8-311-expeed7-models\...
```

No temporary ELF files, no patched firmware, no scripts were created. The report itself is the only new file.
