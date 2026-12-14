# Nikon Z8 04.64.00 - NP2K read-only diagnostic probe

Workspace: `C:\Users\chyfa\.gemini\antigravity\scratch\z8-311-expeed7-models`
Working tree: `selftrain/rel_0464_np2k/` (clean clone of `selftrain/rel_0463_p1/`)
Deliverable: `dist-probe-0464-np2k/Z_8_0464.bin`

## Deliverable

| item | value |
|---|---|
| package | `dist-probe-0464-np2k/Z_8_0464.bin` |
| bytes | **99,051,117** |
| SHA-256 | `df51d5fdd7fc7d0258ec3116d2195f89e14f733619fefab58d938b4319232ab8` |
| identity | `04.64.00` (runtime + trailer) |
| EG module | `eg2070_046400.bi`, 81,807,711 B |
| public display | `C 4.64` |
| `boot_edits` | **0** |
| hooks | exactly **9**, functionally identical to 04.63.00 |
| `sizeof(z8p_control_t)` | **0x2000** (8,192 B) |
| writable `.data` / `.bss` | **0** |
| card outputs | `Z8BRPPL.BIN` (4,096 B) + `Z8BRNP2K.BIN` (1,024 B) |

## Cave usage (first 128 KiB only)

| item | value |
|---|---|
| probe load VA | `0x40BA0000` |
| probe bytes | **130,936** |
| probe end VA | `0x40BBFF78` |
| first-cave limit | 131,072 B |
| spare | **136 B** |
| second cave `0x40BC0000..0x40BE0000` | **0 B written** |
| linked instructions | **15,037** |
| probe SHA-256 | `7043d38a4484cd6fab856d9baa8960691a641da5cc9845624eb6fc0d44edaec8` |

The 04.63.00 probe used 129,608 B (1,464 B spare).  The NP2K probe
(`z8_probe_np2k.c`, 1 KiB file builder + validated DDR copies) needed more
than that, so the 04.63.00 **PPL trace ring was compacted**: one last-event
record per bucket instead of a 24-slot ring with a 48-byte raw box array.
The PPL header/counters/CRC, the 4,096-byte file layout and every AF decision
are unchanged; the fields the verification suites assert (action, the two real
gradients, rec.type/valid, anchor, sequence counter) are still written.

## The NP2K probe

`Z8BRNP2K.BIN` is exactly 1,024 B, magic `NP2K`, version 1, CRC32 trailer at
0x3FC.  It is emitted once, after the probe has seen live non-zero NP2K data
and at least one real output interval (so `change_cnt`/`min_dt` are
meaningful), from CPU1 only.

### Purity guarantees

- Only DDR loads in `0xA00000000..0xA80000000`; every dereference is checked
  for `p >= 0xA00000000`, `p < 0xA80000000`, `(p & 3) == 0` and
  `p + len <= 0xA80000000`.
- **0** MMIO reads: no `0x1FC00000`, `0x1FC02000`, `0x15D80000`, no `at s1e1r`,
  no `par_el1`.
- **0** stores to Nikon NP2K/DSP state: the only writes are the local
  `Z8P_DMA` 1 KiB image and its 128-byte state hole.
- No NEON/FP, no `sdiv`/`udiv`, `-mgeneral-regs-only`.

### Captured fields

| file offset | capture |
|---|---|
| `0x000` | magic/version/total/flags, CNTPCT sample, first/last live tick |
| `0x030` | reserved; fixed verified ctx `0xA03BD1DE8` (parser default), `init_flag` at `+0x1D50`, header pointer and 0x48 B copy |
| `0x090` | `desc780`, `u16[4] @ +0x7D0`, `desc780[0x00..0x27]`, `p80`, 32 B of `*p80` |
| `0x0F0` | 0x1F Animal: d0/d1 pointers, raw 32 B windows at `+0x488`/`+0x590`, change count, min CNTPCT delta, 192 B of `*d0`, 32 B of `*d1` |
| `0x230` | 0x20 Vehicle: the same shape at `+0x650`/`+0x758` |
| `0x370` | first active stream slot: slot/W/H, plane0/1/2 pointers, 16 B of each plane (the parser derives the `p1-p0` / `p2-p1` deltas) |
| `0x3D8` | first 16 B of `0xA02E7FA00` and `0xA02C925A0` |
| `0x3FC` | CRC32 of `0x000..0x3FB` |

The stream W/H fields live at object `+0x36`/`+0x38` and are 2-byte aligned;
the firmware reads the enclosing 4-byte-aligned words at `+0x34` and `+0x38`
so the mandatory `(p & 3) == 0` rule always holds.

## Verification

| suite | result |
|---|---|
| host ASan/UBSan core | **1268/1268** |
| host ASan/UBSan AF + L2 | **1038/1038** |
| host ASan/UBSan/LSan P0 | **143/143** |
| host ASan/UBSan/LSan R20 | **53691/53691** |
| host ASan/UBSan/LSan R22 reversal | **119/119** |
| release host | **356/356** |
| release AF | **231/231** |
| NEON host parity | 18 tiles, `max_abs_diff=0`, PASS |
| aarch64 real-NEON parity | 18 tiles, `max_abs_diff=0`, PASS |
| ASM strict audit | PASS, 15,037 insns, 0 AT/PAR, 0 non-worker SIMD/FP, NEON only in `z8ai_infer_neon.o` |
| link/cave audit | PASS, 130,936 B, 136 B spare, 0 B second cave, no `.data`/`.bss`, 9 trampolines |
| independent firmware verifier | **157/157** |
| QEMU Part B EL1 | **246/246** |
| QEMU Part C 35 s full RTOS | **63/63** |
| final independent checks | **91/91** |
| `parse_z8brnp2k.py --selftest` | PASS (synthetic valid dump + MMIO/unaligned/bad-CRC rejection) |
| `parse_z8brnp2k.py` on the host dump | CRC OK, all pointer/range checks OK |

Part B newly proves on real EL1: the 1,024-byte build, the 0x1D header,
ANI/VEH 192/32-byte copies, raw windows, stream YUV planes, DSPS2, change
timing, MMIO/unaligned/out-of-range rejection (no EL1 exception), the
one-shot write and the no-live silence gate.

Part C newly proves on the full RTOS + FAT32 card: `Z8BRNP2K.BIN` is present,
1,024 B, magic/version/CRC valid, LIVE flag set, ANI d0 length 192, stream
384x256; both card files pass `fsck`; no legacy Z8BR* file/bytes exist.

## 10-second Auto-mode real-camera test

1. Prepare a FAT32 card with `Z_8_0464.bin` at the root and boot the camera
   with this diagnostic build exactly as the verified 04.63.00 release.
2. Set the mode dial to **AUTO** (the probe also works in A); open liveview
   and confirm the live image.
3. Keep a real subject (person or animal/vehicle) fully inside the frame at
   1-3 m.  Half-press to focus, then shoot 2-3 stills and slowly pan across
   the subject for a total of **10 seconds**.  The NP2K detector must be
   active for `init_flag`/the descriptor windows to become non-zero.
4. Power off and mount the card.  Copy `Z8BRNP2K.BIN` and `Z8BRPPL.BIN` from
   the card root.
5. Decode:

   ```
   python parse_z8brnp2k.py Z8BRNP2K.BIN --views --json np2k.json
   ```

   Expected on a healthy Auto shot: `CRC32 OK`, `flags` including
   `LIVE,INIT,HDR,ANI,VEH,STREAM,DESC,P80`, ANI/VEH `d0_len=192`,
   `d1_len=32`, a stream slot with `W=384 H=256` and YUV420-sized plane
   deltas, and `min_dt` in the low tens of milliseconds (30 fps output).

   If `Z8BRNP2K.BIN` is absent, the NP2K descriptor never became live (no
   Auto detection, or the frame was taken before liveview settled); repeat
   the 10-second shot in AUTO with the subject in frame.

## Safety

- `e:\3059\Z_8_0311.bin`, `main-stock.bin`, `selftrain/rel_0456..0463*`,
  `selftrain/rel_0464_p1*`, `dist-probe-0463-p1*` and
  `selftrain/np2k_compiler/` were only read.
- The new tree is `selftrain/rel_0464_np2k/`; the only new package is
  `dist-probe-0464-np2k/`.



