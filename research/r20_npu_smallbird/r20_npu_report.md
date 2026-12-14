# Stage R20 — Offline GPU Distant Small-Bird Targeted NPU Distillation

**Verdict: HOLD**

Best candidate evaluated: **`M_a0100_b0100`**; the SHIP gate is not met cleanly. No body is published as R20.

All writes are confined to `selftrain/stage_r20_npu_smallbird/`. The 645 frames, the backlit parrot photo and the CUB official test split were only ever opened read-only for evaluation; the dataset builder never reads them.

## 1. Artifact integrity (best candidate)

HOLD: this body is *not* published as `pcnnp744_r20.bin`. The integrity proof is reported because it is the best candidate and the same proof would be used if it were shipped.

| item | value |
|---|---|
| body bytes | 1543726 |
| body SHA-256 | `ccd524f3c43bf325951943842ff2042451fd4f4ac0f5e479b861c9f6a3c0e4b2` |
| layout | 2941 matrices / 114 batches |
| round-trip byte diff | 0 |
| all weight/bias spans f16-exact | True |
| unmodified `core.py` CPU max abs diff | 0.0 |
| CPU/GPU f16 bit differences | 0 + 0 |
| record sequences equal | True |
| body sha matches file | True |
| S2b-identical bytes outside weight spans | 0 |

## 2. Method (what was actually trained)

- Source body: `pcnnp744_s2b.bin` (SHA-256 `fe7c33deec249b6f3d8d977152acb33df758007cb5bc49d2c38f3d16299f94db`).
- Dataset: 4,600 train / 300 val 384x256 canvases; CUB official train/val rows only (CUB test ids used in training: 0).
- Kind counts: `{"distant_perch": 1100, "distant_flight": 900, "flock": 400, "distant_branch": 500, "distant_shrink": 200, "clean": 300, "lowlight": 250, "blur": 250, "backlit": 150, "negative": 550}`
- Val counts: `{"distant_perch": 90, "distant_flight": 50, "flock": 0, "distant_branch": 40, "distant_shrink": 0, "clean": 30, "lowlight": 20, "blur": 20, "backlit": 0, "negative": 50}`
- Distant modes place CUB birds at 1%–6% of the canvas (median body area 3.4–4.9%, median width 60–82 px), on COCO non-bird backgrounds classified as sky/water/foliage/other. 25% keep a feathered rectangular paste (the 7_small_gull compositing style); 75% use a rounded colour-matched patch. Retention modes (clean/lowlight/blur/backlit) stay at 6–20% area; 550 hard negatives include drawn branch/foliage textures.
- Training: init S2b, lr 2.5e-05, batch 10, 1 epoch, AdamW, cosine, f16 STE weights and activations, S2b head-space retention anchor (`anchor_mask=not_gt`, weight 0.4×0.15).
- Peak allocated VRAM: 0.402 GB (RTX 5070 Ti Laptop, 12 GB, shared with the desktop).
- Saved checkpoints: 10; val distant pos_avg per save: s48=63.98, s96=66.98, s144=71.96, s192=67.10, s240=67.50, s288=70.16, s336=70.18, s384=69.06, s432=69.28, s460=69.48.
- Run A (small/distant): 4,600 samples, 460 steps, lr 2.5e-05. Val (300): pos_avg 55.32→69.48, body_recall 33.2→71.2%, eye 47.2→52.8%, negFP 4→5/50.
- Run C (large-flight add-on): 5,600 = A's 4,600 + 1,000 large flying/perched CUB birds (16–40% area), 560 steps, lr 2.2e-05. ValC (450): pos_avg 63.8108→71.5811, negFP 9→17/80. Large-flight recall fell 78.687→73.875 and clean 96.0→84.667: synthetic large-bird replay did not preserve the real eagle.
- Candidate families: s2b + a·(run-A ckpt − s2b), s2b + a·(run-C ckpt − s2b), v2/s2b/run-C 3-way soups, and multi-direction s2b + a·(run-A − s2b) + b·(run-C − s2b). Negative coefficients of the run-C direction were also screened to test whether subtracting the large-bird cost could restore the eagle.
- Soups are computed from the evaluated f16 bodies, so every row is reproducible from files in this stage.

## 3. Candidate sweep (finalists, deployed 3-core cascade)

| model | recipe | raw score | raw eye% | raw negFP | cas score | Δ cas | cas pos | cas eye% | cas negFP | 5_branch | 7_small | 8_flying | 9_ferry | 2_lowlight | 4_blur |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `stock` | Nikon stock pcnnp_744 baseline | 59.20 | 21.30% | 23 | 68.41 | 2.769 | 75.65 | 58.89% | 19 | 59.33 | 71.00 | 90.25 | 72.58 | 91.33 | 96.33 |
| `v2` | PCNNP744_V2 baseline | 64.12 | 52.78% | 6 | 64.11 | -1.528 | 66.02 | 55.00% | 5 | 61.08 | 38.83 | 73.25 | 29.17 | 94.08 | 97.75 |
| `s2b` | shipped pcnnp744_s2b.bin baseline | 63.93 | 53.15% | 10 | 65.64 | 0.000 | 67.55 | 55.56% | 5 | 63.83 | 50.67 | 74.08 | 30.08 | 91.83 | 97.42 |
| `M_a0100_b0100` | s2b + 0.10*(r20A_final-s2b) + 0.10*(r20C_final-s2b) | 64.66 | 53.33% | 11 | 66.25 | 0.611 | 68.16 | 56.11% | 5 | 60.17 | 56.00 | 68.92 | 36.50 | 94.08 | 97.75 |
| `W3_a0200_b0200` | 0.60*v2 + 0.20*s2b + 0.20*r20C_final | 65.67 | 53.33% | 7 | 66.21 | 0.565 | 68.11 | 56.11% | 5 | 61.08 | 54.17 | 70.25 | 36.50 | 93.25 | 97.75 |
| `W3_a0200_b0100` | 0.70*v2 + 0.20*s2b + 0.10*r20C_final | 65.49 | 53.52% | 7 | 65.43 | -0.214 | 67.71 | 56.48% | 6 | 61.08 | 50.50 | 73.58 | 33.75 | 92.75 | 97.75 |
| `A384_a0220` | s2b + 0.22*(r20A_s0384-s2b) | 64.85 | 53.52% | 11 | 65.69 | 0.053 | 68.36 | 56.11% | 7 | 60.17 | 57.67 | 68.92 | 37.42 | 93.33 | 97.75 |
| `A384_a0300` | s2b + 0.30*(r20A_s0384-s2b) | 64.31 | 53.33% | 13 | 65.69 | 0.045 | 67.97 | 55.37% | 6 | 59.25 | 57.67 | 67.42 | 40.17 | 89.50 | 97.75 |
| `AF_a0300` | s2b + 0.30*(r20A_final-s2b) | 64.15 | 53.33% | 13 | 65.67 | 0.027 | 67.95 | 55.56% | 6 | 59.25 | 58.58 | 67.42 | 38.33 | 90.25 | 97.75 |
| `A288_a0200` | s2b + 0.20*(r20A_s0288-s2b) | 64.80 | 53.52% | 11 | 65.56 | -0.077 | 68.23 | 55.93% | 7 | 60.17 | 57.67 | 68.92 | 37.42 | 92.17 | 97.75 |
| `CF_a0200` | s2b + 0.20*(r20C_final-s2b) | 64.60 | 53.70% | 12 | 65.11 | -0.532 | 68.16 | 56.11% | 8 | 59.25 | 56.00 | 68.92 | 37.42 | 94.08 | 97.75 |

Δ cas is relative to the shipped S2b cascade score 65.6415. `stock` was added after the finalist sweep and re-run on this exact evaluator to reproduce the published 68.4101 / 19-FP reference; it is shown for context, not as an R20 candidate (it fails the ≤6 negFP charter).

Stock context: stock reaches 9_ferry 72.583 and 7_small 71.0 with 199 head→eye locks, but pays 19/105 cascade negFP. The S2b/R20 charter is the low-FP body, so the gate is relative to S2b; stock is not a drop-in replacement under that charter.

Finalist bodies (all 1,543,726 B):

| model | body path | SHA-256 |
|---|---|---|
| `stock` | `repos/expeed7-models/e7_weights/ipu/pcnnp_744_bird.bin (body@0xB0)` | `e8d371e77efc3035d0c633c8c90aa4851f1675e5abcf7999edb23adc6439722b` |
| `s2b` | `selftrain/sony_research/stage_s2b_npu_distill/pcnnp744_s2b.bin` | `fe7c33deec249b6f3d8d977152acb33df758007cb5bc49d2c38f3d16299f94db` |
| `M_a0100_b0100` | `checkpoints\M_a0100_b0100.bin` | `ccd524f3c43bf325951943842ff2042451fd4f4ac0f5e479b861c9f6a3c0e4b2` |
| `W3_a0200_b0200` | `checkpoints\W3_a0200_b0200.bin` | `0b272f1285ec4d9f0b7e432f37c41d03be4bd3289575b495fe47f3226ecd8881` |
| `W3_a0200_b0100` | `checkpoints\W3_a0200_b0100.bin` | `c9b24c9afdfebeab5593baacfa8758729ab941aa1d604af3b0ac7e355f5183ac` |
| `A384_a0220` | `checkpoints\A384_a0220.bin` | `e12c78d8d84f0381dc4d7459f6392f533f4033508b5ceb3c394161e623bac2e3` |
| `A384_a0300` | `checkpoints\A384_a0300.bin` | `d590a74e2fe5e376a030ab24db7d04abce4ba20bbbc213f369238660066f49c8` |
| `AF_a0300` | `checkpoints\AF_a0300.bin` | `2a63b9adbac3bee444aa475a81537a979f887d5e9d1f2197b203f327b5f30a52` |
| `A288_a0200` | `checkpoints\A288_a0200.bin` | `00a79204c85e34af46fd3ebbe52b100ae2d0a1da354f583e7f05f29acdc0a695` |
| `CF_a0200` | `checkpoints\CF_a0200.bin` | `e484c0fb98fb7b5fbd0f1824890d34def0d7a299244b8eb9fadc322eb0bb9420` |

### 3b. Appendix — every screened candidate (5-env raw proxy)

Screening uses the raw NPU rubric on the five decisive environments (5/7/8/9/10) and is the pre-selection signal; the finalists above were then run through the full deployed cascade. Deltas are raw pos_avg vs S2b on the same five environments.

| model | raw score | negFP | 5_branch Δ | 7_small Δ | 8_flying Δ | 9_ferry Δ |
|---|---|---|---|---|---|---|
| `A384_a0300` | 53.51 | 13 | -0.92 | 9.75 | -4.17 | 11.00 |
| `A384_a0220` | 53.16 | 11 | 0.00 | 8.08 | -4.17 | 7.33 |
| `CF_a0200` | 53.10 | 12 | 0.00 | 9.33 | -4.17 | 7.33 |
| `A288_a0200` | 53.08 | 11 | 0.00 | 8.08 | -4.50 | 7.33 |
| `AF_a0300` | 53.05 | 13 | -0.92 | 9.75 | -4.17 | 9.17 |
| `W3_a0200_b0200` | 53.02 | 7 | 0.00 | 0.92 | -2.75 | 6.42 |
| `A192_a0250` | 53.00 | 11 | 0.00 | 5.67 | -5.17 | 10.08 |
| `AF_a0200` | 52.93 | 11 | 0.00 | 8.08 | -4.17 | 6.42 |
| `W32_b0200` | 52.93 | 11 | 0.00 | 8.08 | -4.17 | 6.42 |
| `A288_a0300` | 52.81 | 14 | -0.92 | 9.75 | -5.42 | 11.00 |
| `CF_a0300` | 52.81 | 14 | -1.83 | 11.58 | -6.33 | 11.00 |
| `W3_a0120_b0200` | 52.79 | 7 | 0.00 | 0.00 | -2.75 | 6.42 |
| `M_a0100_b0100` | 52.75 | 11 | 0.00 | 7.33 | -4.17 | 6.42 |
| `AF_a0250` | 52.70 | 12 | 0.00 | 8.08 | -4.50 | 7.33 |
| `M_a0200_b0100` | 52.67 | 14 | -0.92 | 9.75 | -5.08 | 10.08 |
| `CF_a0160` | 52.66 | 12 | 0.00 | 6.58 | -3.17 | 7.33 |
| `M_a0100_b0200` | 52.54 | 14 | -1.83 | 11.42 | -6.33 | 10.08 |
| `W3_a0120_b0100` | 52.44 | 7 | 0.00 | -0.92 | -0.50 | 3.67 |
| `W3_a0200_b0100` | 52.44 | 7 | 0.00 | -0.92 | -0.50 | 3.67 |
| `M_a0200_b0200` | 52.36 | 17 | 0.67 | 12.17 | -6.67 | 11.00 |
| `CF_a0250` | 52.24 | 15 | -0.92 | 9.92 | -4.50 | 9.17 |
| `A288_a0120` | 52.12 | 11 | 0.92 | 3.08 | -1.50 | 4.58 |
| `A192_a0150` | 51.96 | 11 | 0.00 | 1.83 | -1.83 | 6.42 |
| `A384_a0160` | 51.83 | 11 | 0.00 | 4.58 | -4.17 | 5.50 |
| `W3F_a0200_b0080` | 51.79 | 7 | 0.00 | -2.58 | -0.50 | 2.75 |
| `AF_a0160` | 51.75 | 11 | 0.00 | 4.58 | -4.50 | 5.50 |
| `M_a0300_b0100` | 51.71 | 17 | -0.25 | 10.50 | -6.67 | 11.00 |
| `M_a0300_b0200` | 51.62 | 19 | -3.92 | 13.67 | -6.25 | 13.75 |
| `A384_a0100` | 51.59 | 10 | 0.92 | 1.25 | -2.42 | 3.67 |
| `AF_a0400` | 51.54 | 17 | 0.67 | 8.83 | -6.58 | 11.00 |
| `AF_a0120` | 51.48 | 11 | 0.92 | 2.17 | -3.17 | 4.58 |
| `CF_a0120` | 51.43 | 11 | 0.00 | 2.17 | -2.42 | 4.58 |
| `N_a0100_b-050` | 51.43 | 9 | 0.00 | -0.58 | -1.83 | 3.67 |
| `W32_b0100` | 51.40 | 10 | 0.92 | 1.25 | -3.17 | 3.67 |
| `AF_a0080` | 51.36 | 10 | 0.92 | -0.58 | -1.50 | 3.67 |
| `N_a0350_b-200` | 51.25 | 11 | 0.92 | 3.50 | -4.50 | 3.67 |
| `N_a0200_b-100` | 51.23 | 10 | 0.92 | 0.92 | -2.58 | 2.75 |
| `CF_a0080` | 51.13 | 10 | 0.92 | -0.58 | -2.42 | 3.67 |
| `N_a0300_b-150` | 51.02 | 11 | 0.00 | 2.58 | -4.50 | 4.58 |
| `s2b` | 50.73 | 10 | 0.00 | 0.00 | 0.00 | 0.00 |
| `W3F_a0250_b0050` | 50.45 | 8 | 0.00 | -5.00 | -0.08 | 0.92 |
| `N_a0300_b-300` | 50.24 | 9 | 0.92 | -2.58 | 0.00 | -1.83 |
| `W3F_a0200_b0050` | 50.22 | 8 | 0.00 | -5.92 | -0.08 | 0.92 |
| `W3F_a0150_b0050` | 49.81 | 8 | 0.00 | -7.58 | -0.08 | 0.92 |
| `v2` | 48.80 | 6 | -0.92 | -13.17 | 0.25 | 0.00 |

## 4. Per-environment 645 (cascade pos_avg)

| env | s2b | `M_a0100_b0100` | `W3_a0200_b0200` | `W3_a0200_b0100` | `A384_a0220` | `A384_a0300` | `AF_a0300` | `A288_a0200` | `CF_a0200` | `stock` |
|---|---|---|---|---|---|---|---|---|---|---|
| 1_clean_gull | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |
| 2_lowlight_gull | 91.83 | 94.08 | 93.25 | 92.75 | 93.33 | 89.50 | 90.25 | 92.17 | 94.08 | 91.33 |
| 3_extremedark_gull | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| 4_blur_gull | 97.42 | 97.75 | 97.75 | 97.75 | 97.75 | 97.75 | 97.75 | 97.75 | 97.75 | 96.33 |
| 5_branch_gull | 63.83 | 60.17 | 61.08 | 61.08 | 60.17 | 59.25 | 59.25 | 60.17 | 59.25 | 59.33 |
| 6_backlit_gull | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |
| 7_small_gull | 50.67 | 56.00 | 54.17 | 50.50 | 57.67 | 57.67 | 58.58 | 57.67 | 56.00 | 71.00 |
| 8_flying_eagle | 74.08 | 68.92 | 70.25 | 73.58 | 68.92 | 67.42 | 67.42 | 68.92 | 68.92 | 90.25 |
| 9_ferry_scene | 30.08 | 36.50 | 36.50 | 33.75 | 37.42 | 40.17 | 38.33 | 37.42 | 37.42 | 72.58 |

Raw NPU per-environment deltas vs S2b (pos_avg):

- `M_a0100_b0100`: 5_branch_gull +0.00, 7_small_gull +7.33, 8_flying_eagle -4.17, 9_ferry_scene +6.42.
- `W3_a0200_b0200`: 5_branch_gull +0.00, 7_small_gull +0.92, 8_flying_eagle -2.75, 9_ferry_scene +6.42.
- `W3_a0200_b0100`: 5_branch_gull +0.00, 7_small_gull -0.92, 8_flying_eagle -0.50, 9_ferry_scene +3.67.
- `A384_a0220`: 5_branch_gull +0.00, 7_small_gull +8.08, 8_flying_eagle -4.17, 9_ferry_scene +7.33.
- `A384_a0300`: 5_branch_gull -0.92, 7_small_gull +9.75, 8_flying_eagle -4.17, 9_ferry_scene +11.00.
- `AF_a0300`: 5_branch_gull -0.92, 7_small_gull +9.75, 8_flying_eagle -4.17, 9_ferry_scene +9.17.
- `A288_a0200`: 5_branch_gull +0.00, 7_small_gull +8.08, 8_flying_eagle -4.50, 9_ferry_scene +7.33.
- `CF_a0200`: 5_branch_gull +0.00, 7_small_gull +9.33, 8_flying_eagle -4.17, 9_ferry_scene +7.33.
- `stock`: 5_branch_gull -8.58, 7_small_gull +10.25, 8_flying_eagle +7.50, 9_ferry_scene +32.00.

## 5. R20 high-resolution guarded evaluation (highres_body + highres_prev)

This is the Stage-R18 `eval_table3.py` simulation run on this stage's own Stage-1 rows, i.e. the firmware path set: coarse body box → native 64×48 NanoBird crop (`highres_body`), plus the two-window temporal/centre search when the NPU drops every box (`highres_prev` / `highres_center`). Guarded requires geometric plausibility and p_bird ≥ 0.50 on the search path.

`Δ guarded` is the highres gain over the same model's deployed cascade base (so 6.435 for S2b reproduces the published R18 Table 3).

| model | base cas | +highres raw | +highres guarded | guarded eye% | guarded negFP | Δ guarded |
|---|---|---|---|---|---|---|
| `s2b` | 65.64 | 71.25 | 72.08 | 68.70% | 5 | 6.435 |
| `M_a0100_b0100` | 66.25 | 72.66 | 72.74 | 70.37% | 5 | 6.491 |
| `W3_a0200_b0200` | 66.21 | 71.82 | 72.09 | 69.26% | 5 | 5.880 |
| `W3_a0200_b0100` | 65.43 | 71.16 | 71.61 | 69.63% | 6 | 6.185 |
| `A384_a0220` | 65.69 | 71.88 | 72.15 | 70.19% | 7 | 6.454 |
| `A384_a0300` | 65.69 | 72.02 | 71.92 | 69.63% | 6 | 6.231 |
| `AF_a0300` | 65.67 | 72.29 | 71.82 | 69.63% | 6 | 6.148 |
| `A288_a0200` | 65.56 | 71.75 | 72.02 | 70.00% | 7 | 6.454 |
| `CF_a0200` | 65.11 | 71.41 | 71.68 | 70.56% | 8 | 6.574 |

Guarded per-environment deltas vs each model's own base:

- `s2b`: 5_branch_gull pos +0.75 / eye +1.67, 7_small_gull pos +0.75 / eye +1.67, 8_flying_eagle pos +25.58 / eye +56.67, 9_ferry_scene pos +30.83 / eye +58.33.
- `M_a0100_b0100`: 5_branch_gull pos +0.00 / eye +0.00, 7_small_gull pos +1.50 / eye +3.33, 8_flying_eagle pos +22.75 / eye +53.33, 9_ferry_scene pos +33.50 / eye +68.33.
- `W3_a0200_b0200`: 5_branch_gull pos +0.00 / eye +0.00, 7_small_gull pos +0.00 / eye +0.00, 8_flying_eagle pos +22.75 / eye +53.33, 9_ferry_scene pos +30.17 / eye +65.00.
- `W3_a0200_b0100`: 5_branch_gull pos +0.00 / eye +0.00, 7_small_gull pos +0.00 / eye +0.00, 8_flying_eagle pos +24.42 / eye +55.00, 9_ferry_scene pos +31.25 / eye +63.33.
- `A384_a0220`: 5_branch_gull pos +0.00 / eye +0.00, 7_small_gull pos +0.75 / eye +1.67, 8_flying_eagle pos +22.75 / eye +53.33, 9_ferry_scene pos +34.25 / eye +70.00.
- `A384_a0300`: 5_branch_gull pos +0.00 / eye +0.00, 7_small_gull pos +0.00 / eye +0.00, 8_flying_eagle pos +24.25 / eye +56.67, 9_ferry_scene pos +31.50 / eye +70.00.
- `AF_a0300`: 5_branch_gull pos +0.00 / eye +0.00, 7_small_gull pos +0.75 / eye +1.67, 8_flying_eagle pos +24.25 / eye +56.67, 9_ferry_scene pos +30.00 / eye +66.67.
- `A288_a0200`: 5_branch_gull pos +0.00 / eye +0.00, 7_small_gull pos +0.75 / eye +1.67, 8_flying_eagle pos +22.75 / eye +53.33, 9_ferry_scene pos +34.25 / eye +70.00.
- `CF_a0200`: 5_branch_gull pos +0.00 / eye +0.00, 7_small_gull pos +1.50 / eye +3.33, 8_flying_eagle pos +22.75 / eye +53.33, 9_ferry_scene pos +34.25 / eye +70.00.

## 6. Held-out CUB-200 test (1,200 images)

| model | body% | head% | eye presence% | eye≤12px% | eye≤24px% | median eye err px | cascade lock% | cascade eye≤12px% |
|---|---|---|---|---|---|---|---|---|
| `stock` | 98.08% | 97.50% | 73.92% | 71.50% | 72.08% | 1.553 | 87.48% | 84.65% |
| `s2b` | 91.92% | 86.67% | 88.58% | 85.00% | 85.42% | 1.529 | 88.68% | 87.48% |
| `M_a0100_b0100` | 91.42% | 84.92% | 88.17% | 84.58% | 85.08% | 1.522 | 88.34% | 87.31% |
| `W3_a0200_b0200` | 92.58% | 86.08% | 87.92% | 84.42% | 84.83% | 1.508 | 87.99% | 86.96% |
| `W3_a0200_b0100` | 92.42% | 86.42% | 87.58% | 84.00% | 84.50% | 1.506 | 87.91% | 86.88% |

Stock's CUB body recall is higher (98.08%) but its eye@12px is much lower (71.50%): the stock body localises bodies, the S2b/R20 lineage localises eyes. R20 keeps the S2b eye advantage (84.0–84.6%) within ~1 pt.

## 7. Backlit green parrot probe

| model | canvas path | canvas eye err px | native path | native eye err px | best Slim err px |
|---|---|---|---|---|---|
| `s2b` | none | — | none | — | 139.964 |
| `M_a0100_b0100` | none | — | none | — | 141.663 |
| `W3_a0200_b0200` | none | — | none | — | 139.964 |
| `W3_a0200_b0100` | none | — | none | — | 139.964 |

## 8. Leakage / isolation audit

- Exact 384×256 canvas overlap with the 645 benchmark frames: **0**.
- Exact canvas overlap with the parrot photo: **0**.
- Exact canvas overlap with CUB official test canvases: **0**.
- bench645: min dHash64 distance 7 (0 = identical); n=645.
- parrot: min dHash64 distance 16 (0 = identical); n=1.
- cub_test: min dHash64 distance 6 (0 = identical); n=1200.
- CUB image-id overlap train∩test 0, val∩test 0.
- Protected trees modified after stage start and attributable to this stage: **0** files.
- Parallel-dispatch activity (z8_probe firmware build + dist-release-0454 publish) observed in protected trees: 171 files; not attributable to this stage (zero project writes outside the stage in the guard log).
- Project writes outside the stage caught by the R20 write guard: **0**.
- Immutable inputs match: **True** (pcnnp744_s2b, pcnnp744_v2, pcnnp_744_stock, slim_2.52M, vetonet_64).

## 9. SHIP / HOLD gate

| criterion | result |
|---|---|
| isolation_exact_canvas_overlap_zero | PASS |
| isolation_no_project_writes_outside_stage | PASS |
| isolation_no_protected_file_hits | PASS |
| isolation_immutable_inputs_match | PASS |
| isolation_cub_train_val_test_disjoint | PASS |
| artifact_bytes_1543726 | PASS |
| layout_roundtrip_zero_diff | PASS |
| all_spans_f16_exact | PASS |
| cpu_unmodified_core_max_abs_diff_zero | PASS |
| cpu_unmodified_core_bit_differences_zero | PASS |
| body_sha_matches_artifact | PASS |
| artifact_layout_2941x114 | PASS |
| cascade_score_gt_s2b_65.6415 | PASS |
| target_envs_all_strictly_gt_s2b | FAIL |
| info_5_branch_ge_s2b | INFO-FAIL |
| cascade_negFP_le_6 | PASS |
| lowlight_within_2pt | PASS |
| blur_within_2pt | PASS |

## 10. Root cause / limitations

- **Root cause of the HOLD is 8_flying_eagle.** On `M_a0100_b0100` the deployed cascade goes 74.083→68.917 (eye 25→23, body 31→29, miss 1→5); the raw head goes 70.417→66.25 (head 23→20, body 27→25). Four eagle frames lose their last kept box.
- The same direction reaches 56.0 on 7_small_gull (27 eye / 12 body) and 36.5 on 9_ferry_scene. The three target scenes average 53.81 vs 51.61 for S2b, but the gate is per-scene and the eagle fails.
- 5_branch_gull (occluded) also regresses to 60.167 (body 22 kept, 14 miss vs S2b's 26/10): the small-bird objectness shift costs 4 kept body boxes on this environment.
- **Why the large-flight fix did not work.** Run C added 1,000 large flying/perched CUB composites, but its own large-flight validation recall fell and so did clean CUB recall; the synthetic seabird silhouettes do not transfer to the real bald-eagle footage. The multi-direction and negative-C soups were screened precisely to test this; none produced an eagle delta >= 0 together with a 7_small gain.
- **The closest eagle-preserving point** is `W3_a0200_b0100` (eagle −0.50, ferry +3.67, 7_small −0.17, cascade 65.43): it still fails both the eagle and the overall-score criteria.
- CUB-200 test is preserved within ~0.5–1.0 pt (no collapse); the backlit parrot remains unsolved for every body (no final lock), exactly as documented for S2b. LowLight and Blur are within the −2 pt gate for the primary (LowLight +2.25, Blur +0.33).
- Candidate selection used the held-out 645/CUB suites, so the final deltas are selection-aware; every screened and finalist candidate is tabulated above and in `r20_npu_metrics.json`. No gate was loosened and no failing scene was dropped.

## 11. Reproduce

```powershell
# data + anchors + two QAT runs
python scripts/r20_data.py
python scripts/r20_anchor.py
python scripts/r20_data_large.py
python scripts/r20_anchor.py --splits large_train,large_val
python scripts/r20_combine.py
python scripts/r20_train.py --tag r20A --epochs 1 --batch 10 --lr 2.5e-5 --save-every 48
python scripts/r20_train.py --train-split trainC --val-split valC --tag r20C --epochs 1 --batch 10 --lr 2.2e-5 --save-every 60
# soups (all evaluated from the f16 bodies)
python scripts/r20_soup.py --mode 3way --r20 checkpoints/r20C_final.bin --coefs '0.20,0.20' --tag W3
python scripts/r20_soup.py --mode multi --left s2b --dir-a checkpoints/r20A_final.bin --dir-b checkpoints/r20C_final.bin --coefs '0.10,0.10' --tag M
# evaluation
python scripts/r20_eval_645.py --models v2,s2b --extra-body M_a0100_b0100=checkpoints/M_a0100_b0100.bin
python scripts/r20_highres.py --rows-json eval/r20_bench_645.json --models s2b,M_a0100_b0100
python scripts/r20_eval_cub.py --models s2b --extra-body M_a0100_b0100=checkpoints/M_a0100_b0100.bin
python scripts/r20_eval_parrot.py --models s2b --extra-body M_a0100_b0100=checkpoints/M_a0100_b0100.bin
python scripts/r20_verify.py --body s2b --body-path checkpoints/M_a0100_b0100.bin --out eval/r20_verify_r20.json
python scripts/r20_isolation_audit.py
python scripts/r20_report.py --candidates eval/r20_candidates.json --screen eval/r20_screen_merged.json
```

