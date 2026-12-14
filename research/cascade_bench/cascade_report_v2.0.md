# Step 1C — End-to-End PCNNP744 V2/V3 + BIRD_REFINE Head-Zoom Cascade

## Headline (isp_fullres, Veto+Refine, tau_veto=0.35)

| model | baseline eye | +Refine eye | +Recover eye | vetoed TP | recovered |
|---|---:|---:|---:|---:|---:|
| V2 | 52.037% | 35.926% | 39.63% | 87 | 20 |
| V3 | 43.148% | 27.778% | 31.481% | 83 | 20 |

## Hard negatives (105 frames)

| model | mode | baseline any-cam clean | slot3 vetoed | slot3 survived | recovered FP | cascade eye-clean | cascade any-cam clean | eye FP/img |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| V2 | isp_fullres | 94.286% | 0 | 2 | 1 | 97.143% | 94.286% | 0.0286 |
| V2 | ipu_384x256 | 94.286% | 1 | 1 | 1 | 98.095% | 94.286% | 0.019 |
| V3 | isp_fullres | 99.048% | 0 | 1 | 0 | 99.048% | 99.048% | 0.0095 |
| V3 | ipu_384x256 | 99.048% | 0 | 1 | 0 | 99.048% | 99.048% | 0.0095 |

## Per-environment eye lock (headline V2/V3, isp_fullres; ipu in JSON)

| env | V2 alone | V2 Refine | V2 Recover | V3 alone | V3 Refine | V3 Recover |
|---|---:|---:|---:|---:|---:|---:|
| Clean | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| Low light | 88.333% | 88.333% | 91.667% | 58.333% | 58.333% | 78.333% |
| Extreme | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| Blur | 95.0% | 53.333% | 53.333% | 88.333% | 50.0% | 50.0% |
| Branch | 40.0% | 40.0% | 40.0% | 38.333% | 38.333% | 41.667% |
| Backlit | 100.0% | 0.0% | 0.0% | 100.0% | 0.0% | 0.0% |
| Small | 33.333% | 30.0% | 43.333% | 3.333% | 3.333% | 8.333% |
| Eagle | 10.0% | 10.0% | 26.667% | 0.0% | 0.0% | 5.0% |
| Ferry | 1.667% | 1.667% | 1.667% | 0.0% | 0.0% | 0.0% |

## Recall cost by environment (headline V2/V3, isp_fullres)

| env | V2 baseline | V2 Refine | V2 vetoed TP | V2 recovered | V3 baseline | V3 Refine | V3 vetoed TP | V3 recovered |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Clean | 100.0% | 100.0% | 0 | 0 | 100.0% | 100.0% | 0 | 0 |
| Low light | 88.333% | 88.333% | 0 | 2 | 58.333% | 58.333% | 0 | 12 |
| Extreme | 0.0% | 0.0% | 0 | 0 | 0.0% | 0.0% | 0 | 0 |
| Blur | 95.0% | 53.333% | 25 | 0 | 88.333% | 50.0% | 23 | 0 |
| Branch | 40.0% | 40.0% | 0 | 0 | 38.333% | 38.333% | 0 | 2 |
| Backlit | 100.0% | 0.0% | 60 | 0 | 100.0% | 0.0% | 60 | 0 |
| Small | 33.333% | 30.0% | 2 | 8 | 3.333% | 3.333% | 0 | 3 |
| Eagle | 10.0% | 10.0% | 0 | 10 | 0.0% | 0.0% | 0 | 3 |
| Ferry | 1.667% | 1.667% | 0 | 0 | 0.0% | 0.0% | 0 | 0 |

## Hard-negative exact FP inventory (headline isp_fullres)

### V2

- baseline camera FP boxes: 11 (0.1048/img)
- baseline eye-clean frames: 98.095% (slot3 FP frames 2)
- slot3 eye FP boxes: 2; vetoed 0; survived 2
- recovery new FPs: 1
- cascade eye-clean frames: 97.143%
- cascade eye FP boxes: 3; residual camera boxes: 11 (0.1048/img)
- vetoed slot3 FPs: **none at tau_veto=0.35**
- survived slot3 FPs: frame 44 p=0.778; frame 63 p=0.990
- recovery new FPs: frame 92 p=0.669

### V3

- baseline camera FP boxes: 3 (0.0286/img)
- baseline eye-clean frames: 99.048% (slot3 FP frames 1)
- slot3 eye FP boxes: 1; vetoed 0; survived 1
- recovery new FPs: 0
- cascade eye-clean frames: 99.048%
- cascade eye FP boxes: 1; residual camera boxes: 3 (0.0286/img)
- vetoed slot3 FPs: **none at tau_veto=0.35**
- survived slot3 FPs: frame 63 p=0.993
- recovery new FPs: none

## Key finding

The BIRD_REFINE binary head classifier is a strong standalone head detector, but a **hard veto** on PCNNP744 eye detections is not safe on this suite: **backlit** loses 60/60 V2 eye locks and **motion-blur** loses 25/57, while recovery recovers only 20 and 0 respectively. On the primary isp_fullres mode, no V2/V3 hard-negative slot3 FP is vetoed at tau=0.35 (the V2 ipu mode vetoes one), so the veto hurt recall without improving primary hard-negative precision. This is a real domain-gap finding, not a threshold-only artifact: tau=0.20 still loses 66/281 V2 eye locks and still vetoes 0 hard-neg slot3 FPs on the primary fullres mode.

## Temporal eye jitter (384x256 px, consecutive locked frames)

`matched_pairs` are frames where both the raw PCNNP eye and the BIRD_REFINE-refined eye are locked; the raw/refined columns use that same pair set.

| model | mode | env | pairs | raw median | refined median | raw p90 | refined p90 |
|---|---|---|---:|---:|---:|---:|---:|
| V2 | isp_fullres | 1_clean_gull | 59 | 5.099 | 5.449 | 8.726 | 7.684 |
| V2 | isp_fullres | 2_lowlight_gull | 47 | 5.385 | 5.386 | 8.567 | 7.617 |
| V2 | isp_fullres | 8_flying_eagle | 0 | n/a | n/a | n/a | n/a |
| V2 | isp_fullres | 9_ferry_scene | 0 | n/a | n/a | n/a | n/a |
| V2 | ipu_384x256 | 1_clean_gull | 59 | 5.099 | 5.264 | 8.726 | 7.635 |
| V2 | ipu_384x256 | 2_lowlight_gull | 47 | 5.385 | 5.520 | 8.567 | 8.553 |
| V2 | ipu_384x256 | 8_flying_eagle | 0 | n/a | n/a | n/a | n/a |
| V2 | ipu_384x256 | 9_ferry_scene | 0 | n/a | n/a | n/a | n/a |
| V3 | isp_fullres | 1_clean_gull | 59 | 5.099 | 5.557 | 8.726 | 8.328 |
| V3 | isp_fullres | 2_lowlight_gull | 23 | 4.123 | 5.033 | 7.704 | 7.083 |
| V3 | isp_fullres | 8_flying_eagle | 0 | n/a | n/a | n/a | n/a |
| V3 | isp_fullres | 9_ferry_scene | 0 | n/a | n/a | n/a | n/a |
| V3 | ipu_384x256 | 1_clean_gull | 59 | 5.099 | 5.485 | 8.726 | 8.718 |
| V3 | ipu_384x256 | 2_lowlight_gull | 23 | 4.123 | 5.623 | 7.704 | 17.084 |
| V3 | ipu_384x256 | 8_flying_eagle | 0 | n/a | n/a | n/a | n/a |
| V3 | ipu_384x256 | 9_ferry_scene | 0 | n/a | n/a | n/a | n/a |

## Runtime

| item | value |
|---|---:|
| Host C BR per-crop ms | 2.2603 |
| V2 isp_fullres ROI crops/frame mean / p95 | 0.665 / 1.000 |
| V2 isp_fullres added Host C ms/frame | 1.5034 |
| V2 ipu_384x256 ROI crops/frame mean / p95 | 0.665 / 1.000 |
| V2 ipu_384x256 added Host C ms/frame | 1.5034 |
| V3 isp_fullres ROI crops/frame mean / p95 | 0.510 / 1.000 |
| V3 isp_fullres added Host C ms/frame | 1.1529 |
| V3 ipu_384x256 ROI crops/frame mean / p95 | 0.510 / 1.000 |
| V3 ipu_384x256 added Host C ms/frame | 1.1529 |

## Integrity / baseline parity

- Baseline V2/V3 verification: **True**
- V2 eye_cam: 52.037 (expected 52.037)
- V2 clean: 94.286 (expected 94.286)
- Four-engine parity inherited from Gate 1B; this benchmark uses the real Host C INT8 model.

## Caveats

- Camera frames have no ground-truth eye coordinate; eye-lock rate is the established benchmark proxy, and the visual sheet is the honesty audit.
- The `isp_fullres` motion-blur environment uses the native-size upscale of the exact 384x256 9 px-blurred frame: the PSF removes native detail, so this is the faithful full-res source.
- Low-light, branch, backlit, small-paste and negative full-res frames are rebuilt at native resolution; backlit uses a resolution-scaled implementation of the benchmark's exact haze/bloom/sun formula. The 384x256 IPU mode uses the benchmark frame byte-for-byte.
- The camera slot-1 box is used directly as the head box; when it is not linked to a slot-3 eye, a 4x slot-3 expansion is used. A body-like slot-1 box can therefore make a valid eye crop harder.
- Thresholds are fixed (tau_veto=0.35, tau_recover=0.65) and swept; no per-environment tuning.
- Hard-negative 'any-camera clean' is the benchmark-comparable metric; 'eye-clean' is the cascade output KPI.
- **Gate 1C conclusion:** the veto policy is not production-safe on backlit/motion-blur without a BIRD_REFINE domain adaptation or a scene-quality-aware abstention rule. The recovery policy adds real eyes but does not offset the veto recall cost.

