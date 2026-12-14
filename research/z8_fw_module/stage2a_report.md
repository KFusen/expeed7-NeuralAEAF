# Stage 2A — ROM-Embedded BIRD_REFINE v2.1 ARM64 NEON Module

Model: `C:\Users\chyfa\.gemini\antigravity\scratch\z8-311-expeed7-models\selftrain\artifacts\bird_refine_headzoom.z8ai`  
SHA-256: `db2a2024e26ee625bafa8df1fe633252b3c7a8fcbacf8e0ff7b7d00a183119c7`  
ROM blob header: `C:\Users\chyfa\.gemini\antigravity\scratch\z8-311-expeed7-models\selftrain\z8_fw_module\z8_bird_refine_blob.h`

## Build / runtime

| item | value |
|---|---:|
| linked module bytes | 100504 |
| module SHA-256 | `d87a434319322fccf3efd74ec7edfe03b5ccf0ea8337ece8e7bddc678ee582e8` |
| `.text + .text.entry` | 15912 B |
| `.rodata` | 84576 B |
| `.data` | 0 B |
| `.bss` | 0 B |
| undefined symbols | 0 |
| FP arithmetic instructions | 0 |
| NEON SIMD instructions | 156 |
| entry symbol | `0x40ba0000` |
| ROM blob VA | `0x40ba3ea0` |
| ROM blob SHA-256 | `db2a2024e26ee625bafa8df1fe633252b3c7a8fcbacf8e0ff7b7d00a183119c7` |
| linker page end | `0x40bb9000` |

Single translation unit: `z8_bird_refine_runtime.c` includes the reviewed `../c_engine/z8ai_infer.c` and the generated blob. Compiled with `-ffreestanding -fno-builtin -fno-stack-protector -O2 -DZ8AI_ENABLE_NEON=1`.

## Host ASan+UBSan and AArch64 NEON qemu

```
stage2a_host samples=16 q12_mismatches=0 max_q12=0 policy_mismatches=0 crc_mismatches=0 max_rgb=0 max_nv12=0 roi_mismatches=0 entry_ok=1
stage2a_qemu samples=16 q12_mismatches=0 max_q12=0 policy_mismatches=0 crc_mismatches=0 entry_ok=1
```

All 82 Q12 outputs, output CRC32, safe-policy decisions, RGB crops, NV12 BT.601 crops, and `make_roi` matched the Python/reference integer vectors exactly; NV12 max LSB = 0 (limit 1).

Test corpus: **16 real held-out test/val crops** (backlit=4, clean=4, hard_negative=4, lowlight=2, motion_7px=2)
Policy coverage: **1 refined**, **3 recovered**, 8 raw-retained, 4 no-lock.

## EG cave

| item | value |
|---|---:|
| cave | `0x40ba0000` .. `0x40c00000` |
| module page end | `0x40bb9000` |
| module bytes | 100504 |
| page used | 102400 |
| full zero-filled cave | 393216 B |
| end page aligned | True |
| end <= 0x40C00000 | True |

Zero-fill verification (entire 384 KB cave, before insertion):

| image | bytes | all zero |
|---|---:|---:|
| official | 393216 | True |
| v2 | 393216 | True |
| v3 | 393216 | True |

`verify_contract` with the v2/v3 feature set: **PASS** for both, loader end `0x40bb9000`, page aligned, and the module is inside the boot-copied range.

Native model overlap audit: **0 overlapping intervals**. The seven unique native models are:

| model | EG offset | bytes | overlap |
|---|---:|---:|---:|
| qdata_vehicle | `0x1bb0e30` | 1042864 | False |
| qdata_animal | `0x1caf7e0` | 1083248 | False |
| pcnnp700 | `0x1ed0000` | 1301216 | False |
| pcnnp740 | `0x2090000` | 1165824 | False |
| pcnnp744_v2 / pcnnp744_v3 | `0x21b0000` | 1543904 | False |
| pcnnp750 | `0x2330000` | 1130288 | False |
| pcnnp754 | `0x2450000` | 1540736 | False |

`z8af` package offset `97658566`; inside EG: False; overlap: False.

## Exported symbols

| symbol | VA | bytes |
|---|---:|---:|
| `z8_bird_refine_selftest_entry` | `0x40ba0000` | 128 |
| `z8ai_validate` | `0x40ba0080` | 2308 |
| `z8ai_crc32` | `0x40ba0984` | 160 |
| `z8ai_decode_kernel` | `0x40ba0a24` | 96 |
| `z8ai_infer` | `0x40ba0a84` | 7188 |
| `z8ai_crc32_i32` | `0x40ba2698` | 504 |
| `z8_bird_refine_info` | `0x40ba2890` | 204 |
| `z8_bird_refine_make_roi` | `0x40ba295c` | 336 |
| `z8_bird_refine_crop_rgb888` | `0x40ba2aac` | 1192 |
| `z8_bird_refine_crop_nv12` | `0x40ba2f54` | 1516 |
| `z8_bird_refine_run_roi` | `0x40ba3540` | 2028 |
| `z8_bird_refine_apply_safe_policy` | `0x40ba3d2c` | 252 |
| `z8ai_bird_refine_v21_blob` | `0x40ba3ea0` | 84472 |

## Stage 2B boundary

Full firmware .bin package injection and live WSL QEMU 11.1.1 EL1 in-place execution are Stage 2B.

- Repack the EG with this module at 0x40ba0000 and loader copy boundary 0x40bb9000.
- Write the full Z_8_0452 family .bin and boot it under WSL QEMU 11.1.1 EL1.
- Call z8_bird_refine_selftest_entry in place and verify status/CRC.

Real-camera live AF still needs discovery of the Live-View buffer pointer and the PCNNP744 candidate/AF consumer; static anchors 0x40C9B4C0..0x40C9C300 are untouched by Stage 2A.

