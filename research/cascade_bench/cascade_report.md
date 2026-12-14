# Step 1C-v2.1 — Production-Safe Cascade Re-Benchmark

Headline: **Safe Refine + Head-to-Eye Recovery** with `bird_refine_headzoom.z8ai` v2.1 (`db2a2024e26e…`, 84,472 B). No hard veto of a 744 `slot3>=801` lock.

## Baseline parity

| model | eye_cam | hard-neg clean | FP |
|---|---:|---:|---:|
| V2 | 52.037% | 94.286% | 11 |
| V3 | 43.148% | 99.048% | 3 |

## Headline safe policy — positive eye lock (isp_fullres)

| model | baseline | Safe lock | Refined active | Recovered | Raw retained | recall delta |
|---|---:|---:|---:|---:|---:|---:|
| V2 | 52.037% | 55.37% | 111 | 18 | 170 | +3.333 pp |
| V3 | 43.148% | 46.296% | 98 | 17 | 135 | +3.148 pp |

## Hard-negative audit (105 frames, isp_fullres)

| model | baseline eye FP frames | safe eye FP frames | safe eye-clean | recovered new FP |
|---|---:|---:|---:|---:|
| V2 | 2 | 3 | 97.143% | 1 |
| V3 | 1 | 1 | 99.048% | 0 |

## Per-environment eye lock — isp_fullres and ipu_384x256

### isp_fullres

| env | V2 alone | V2 Safe | V3 alone | V3 Safe |
|---|---:|---:|---:|---:|
| Clean | 100.0% | 100.0% | 100.0% | 100.0% |
| Low light | 88.333% | 95.0% | 58.333% | 73.333% |
| Extreme | 0.0% | 0.0% | 0.0% | 0.0% |
| Blur | 95.0% | 95.0% | 88.333% | 88.333% |
| Branch | 40.0% | 40.0% | 38.333% | 41.667% |
| Backlit | 100.0% | 100.0% | 100.0% | 100.0% |
| Small | 33.333% | 46.667% | 3.333% | 10.0% |
| Eagle | 10.0% | 16.667% | 0.0% | 3.333% |
| Ferry | 1.667% | 5.0% | 0.0% | 0.0% |
| 10_nonbird_neg (eye-clean) | 98.095% | 97.143% | 99.048% | 99.048% |

### ipu_384x256

| env | V2 alone | V2 Safe | V3 alone | V3 Safe |
|---|---:|---:|---:|---:|
| Clean | 100.0% | 100.0% | 100.0% | 100.0% |
| Low light | 88.333% | 93.333% | 58.333% | 76.667% |
| Extreme | 0.0% | 0.0% | 0.0% | 0.0% |
| Blur | 95.0% | 95.0% | 88.333% | 88.333% |
| Branch | 40.0% | 40.0% | 38.333% | 41.667% |
| Backlit | 100.0% | 100.0% | 100.0% | 100.0% |
| Small | 33.333% | 43.333% | 3.333% | 15.0% |
| Eagle | 10.0% | 13.333% | 0.0% | 0.0% |
| Ferry | 1.667% | 1.667% | 0.0% | 0.0% |
| 10_nonbird_neg (eye-clean) | 98.095% | 96.19% | 99.048% | 99.048% |

## Exact hard-negative eye FP inventory (isp_fullres)

### V2

- baseline slot3 FP boxes: 2 in 2 frames
- baseline FPs: frame 44 score=846 p21=0.622 (raw_retained); frame 63 score=848 p21=0.970 (raw_retained)
- recovery NEW FPs: frame 16 score=808 p21=0.973

### V3

- baseline slot3 FP boxes: 1 in 1 frames
- baseline FPs: frame 63 score=826 p21=0.996 (raw_retained)
- recovery NEW FPs: none

## Refinement activation on Backlit / Blur

| model | env | baseline locks | v2.0 active | v2.0 rate | v2.1 active | v2.1 rate |
|---|---|---:|---:|---:|---:|---:|
| V2 | 6_backlit_gull | 60 | 0 | 0.0% | 30 | 50.0% |
| V2 | 4_blur_gull | 57 | 0 | 0.0% | 14 | 24.561% |
| V3 | 6_backlit_gull | 60 | 0 | 0.0% | 31 | 51.667% |
| V3 | 4_blur_gull | 53 | 0 | 0.0% | 14 | 26.415% |

## Legacy hard veto tau=0.35 — v2.0 vs v2.1 (diagnostic)

| model | env | v2.0 locks | v2.0 vetoed TP | v2.1 locks | v2.1 vetoed TP |
|---|---|---:|---:|---:|---:|
| V2 | 6_backlit_gull | 0.0% | 60 | 100.0% | 0 |
| V2 | 4_blur_gull | 53.333% | 25 | 93.333% | 1 |
| V3 | 6_backlit_gull | 0.0% | 60 | 100.0% | 0 |
| V3 | 4_blur_gull | 50.0% | 23 | 86.667% | 1 |

| model | hard-neg v2.0 slot3 vetoed / survived | v2.1 slot3 vetoed / survived | v2.0 eye FP | v2.1 eye FP |
|---|---:|---:|---:|---:|
| V2 | 0 / 2 | 0 / 2 | 3 | 3 |
| V3 | 0 / 1 | 0 / 1 | 1 | 1 |

## Confidence-gated marginal veto (v2.1)

Only `801 <= slot3 < 850` with `p_bird < 0.15` may be vetoed; all other locks are retained.

| model | mode | positive baseline | after marginal veto | lost TP | hard-neg baseline slot3 FP | kept | pruned |
|---|---|---:|---:|---:|---:|---:|---:|
| V2 | isp_fullres | 281 | 280 | 1 | 2 | 2 | 0 |
| V2 | ipu_384x256 | 281 | 280 | 1 | 2 | 1 | 1 |
| V3 | isp_fullres | 233 | 233 | 0 | 1 | 1 | 0 |
| V3 | ipu_384x256 | 233 | 233 | 0 | 1 | 1 | 0 |

## Temporal jitter (384x256 px, consecutive active-refine pairs)

| model | mode | env | pairs | raw median | refined median | raw p90 | refined p90 |
|---|---|---|---:|---:|---:|---:|---:|
| V2 | isp_fullres | 1_clean_gull | 16 | 5.550 | 5.654 | 8.641 | 7.381 |
| V2 | isp_fullres | 2_lowlight_gull | 10 | 5.242 | 5.176 | 7.464 | 7.581 |
| V2 | isp_fullres | 8_flying_eagle | 0 | n/a | n/a | n/a | n/a |
| V2 | isp_fullres | 9_ferry_scene | 0 | n/a | n/a | n/a | n/a |
| V2 | ipu_384x256 | 1_clean_gull | 19 | 5.000 | 5.002 | 6.522 | 7.579 |
| V2 | ipu_384x256 | 2_lowlight_gull | 8 | 5.378 | 4.675 | 7.666 | 6.945 |
| V2 | ipu_384x256 | 8_flying_eagle | 0 | n/a | n/a | n/a | n/a |
| V2 | ipu_384x256 | 9_ferry_scene | 0 | n/a | n/a | n/a | n/a |
| V3 | isp_fullres | 1_clean_gull | 14 | 5.000 | 5.382 | 6.521 | 6.975 |
| V3 | isp_fullres | 2_lowlight_gull | 2 | 6.451 | 6.532 | 6.947 | 6.737 |
| V3 | isp_fullres | 8_flying_eagle | 0 | n/a | n/a | n/a | n/a |
| V3 | isp_fullres | 9_ferry_scene | 0 | n/a | n/a | n/a | n/a |
| V3 | ipu_384x256 | 1_clean_gull | 13 | 6.000 | 5.596 | 6.276 | 6.740 |
| V3 | ipu_384x256 | 2_lowlight_gull | 4 | 5.708 | 5.625 | 9.378 | 6.121 |
| V3 | ipu_384x256 | 8_flying_eagle | 0 | n/a | n/a | n/a | n/a |
| V3 | ipu_384x256 | 9_ferry_scene | 0 | n/a | n/a | n/a | n/a |

## Runtime

| item | value |
|---|---:|
| Host C v2.1 ms/crop | 2.2157 |
| Host C v2.0 ms/crop | 2.2061 |
| V2 isp_fullres crops/frame mean / p95 | 0.665 / 1.000 |
| V2 isp_fullres added Host C v2.1 ms/frame | 1.4737 |
| V2 ipu_384x256 crops/frame mean / p95 | 0.665 / 1.000 |
| V2 ipu_384x256 added Host C v2.1 ms/frame | 1.4737 |
| V3 isp_fullres crops/frame mean / p95 | 0.510 / 1.000 |
| V3 isp_fullres added Host C v2.1 ms/frame | 1.1302 |
| V3 ipu_384x256 crops/frame mean / p95 | 0.510 / 1.000 |
| V3 ipu_384x256 added Host C v2.1 ms/frame | 1.1302 |

## Integrity

- v2.1 SHA256: `db2a2024e26ee625bafa8df1fe633252b3c7a8fcbacf8e0ff7b7d00a183119c7`
- v2.0 SHA256: `ccd58271322e275d4fa6306d0e0ab20029285355f0c01c7d612569830ec47b22`
- 645 frames = 540 positive + 105 hard-negative; baseline parity checks all `True`.
- Real Host C INT8, pure-integer 3-tap parabolic SimCC decoding; no FP32 substitution.

## Caveats

- Camera frames have no ground-truth eye coordinate; eye-lock rate and temporal jitter are the established proxies.
- Safe refine cannot reduce recall; it can retain a raw eye when BIRD_REFINE is uncertain. Recovery may add new hard-negative FPs; they are enumerated.
- `isp_fullres` motion-blur full-res frames use the native-size upscale of the exact 384x256 9 px-blurred frame; other environments are rebuilt at native resolution (backlit uses a resolution-scaled bench formula).
- Marginal veto is a diagnostic, not the headline; it only acts on score 801..849 and p_bird<0.15.

