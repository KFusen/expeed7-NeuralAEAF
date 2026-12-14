# Slim-2 — Seven-Way Bird-Eye Recognition Comparison

**Status: COMPLETE.** Real Host C INT8 slim vs Stock/V2/V3 and 5.70M under the same Safe Refine + Head-to-Eye Recovery policy, 645 frames (540 positive + 105 hard-negative), 10 environments. Both feeds are in `seven_way_comparison.json`; the table below is `isp_fullres` (headline).

## Verified catches

| item | expected | observed |
|---|---:|---:|
| Stock pooled eye lock | 21.296% | 21.296% |
| Stock hard-neg clean | 78.095% | 78.095% |
| V2 pooled eye lock | 52.037% | 52.037% |
| V2 hard-neg clean | 94.286% | 94.286% |
| V3 pooled eye lock | 43.148% | 43.148% |
| V3 hard-neg clean | 99.048% | 99.048% |

Stock/V2/V3 are the verified upstream 744 benchmark aggregate; 5.70M is `cascade_benchmark.json`; slim is this run. The upstream benchmark has a single aggregate, so its raw bars are used for both feeds; the 5.70M/slim cascade values are measured for both feeds.

## Pooled / challenging / hard-negative — isp_fullres

| configuration | Pooled | Low light | Backlit | Small | Eagle | Hard-neg clean | Neg FP boxes |
|---|---:|---:|---:|---:|---:|---:|---:|
| Stock (原厂) | 21.296% | 18.333% | 60.000% | 0.000% | 0.000% | 78.095% | 44 |
| V2 | 52.037% | 88.333% | 100.000% | 33.333% | 10.000% | 94.286% | 11 |
| V3 | 43.148% | 58.333% | 100.000% | 3.333% | 0.000% | 99.048% | 3 |
| V2 + 5.70M | 55.370% | 95.000% | 100.000% | 46.667% | 16.667% | 97.143% | 3 |
| V3 + 5.70M | 46.296% | 73.333% | 100.000% | 10.000% | 3.333% | 99.048% | 1 |
| V2 + 2.52M Slim | 54.630% | 91.667% | 100.000% | 38.333% | 21.667% | 97.143% | 3 |
| V3 + 2.52M Slim | 46.111% | 75.000% | 100.000% | 5.000% | 6.667% | 99.048% | 1 |

## All 9 positive environments — isp_fullres eye lock (%)

| env | Stock | V2 | V3 | V2+5.70M | V3+5.70M | V2+Slim | V3+Slim |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1_clean_gull | 55.000 | 100.000 | 100.000 | 100.000 | 100.000 | 100.000 | 100.000 |
| 2_lowlight_gull | 18.333 | 88.333 | 58.333 | 95.000 | 73.333 | 91.667 | 75.000 |
| 3_extremedark_gull | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 4_blur_gull | 43.333 | 95.000 | 88.333 | 95.000 | 88.333 | 95.000 | 88.333 |
| 5_branch_gull | 15.000 | 40.000 | 38.333 | 40.000 | 41.667 | 40.000 | 40.000 |
| 6_backlit_gull | 60.000 | 100.000 | 100.000 | 100.000 | 100.000 | 100.000 | 100.000 |
| 7_small_gull | 0.000 | 33.333 | 3.333 | 46.667 | 10.000 | 38.333 | 5.000 |
| 8_flying_eagle | 0.000 | 10.000 | 0.000 | 16.667 | 3.333 | 21.667 | 6.667 |
| 9_ferry_scene | 0.000 | 1.667 | 0.000 | 5.000 | 0.000 | 5.000 | 0.000 |

## Both feeds — pooled / hard-negative

| configuration | isp positive | ipu positive | isp hard-neg | ipu hard-neg |
|---|---:|---:|---:|---:|
| Stock (原厂) | 21.296% | 21.296% | 78.095% | 78.095% |
| V2 | 52.037% | 52.037% | 94.286% | 94.286% |
| V3 | 43.148% | 43.148% | 99.048% | 99.048% |
| V2 + 5.70M | 55.370% | 54.074% | 97.143% | 96.190% |
| V3 + 5.70M | 46.296% | 46.852% | 99.048% | 99.048% |
| V2 + 2.52M Slim | 54.630% | 54.630% | 97.143% | 97.143% |
| V3 + 2.52M Slim | 46.111% | 46.481% | 99.048% | 99.048% |

Per-environment values for both feeds are in `seven_way_comparison.json`.

## Runtime / refinement

| configuration | .z8ai B | MMACs | Host C ms/crop | crops/frame | added ms/frame | Backlit refine | Blur refine |
|---|---:|---:|---:|---:|---:|---:|---:|
| Stock (原厂) | 0 | 0.000 | 0.0000 | 0.0000 | 0.0000 | 0.000% | 0.000% |
| V2 | 0 | 0.000 | 0.0000 | 0.0000 | 0.0000 | 0.000% | 0.000% |
| V3 | 0 | 0.000 | 0.0000 | 0.0000 | 0.0000 | 0.000% | 0.000% |
| V2 + 5.70M | 84472 | 5.698 | 2.2157 | 0.6651 | 1.4737 | 50.000% | 24.561% |
| V3 + 5.70M | 84472 | 5.698 | 2.2157 | 0.5101 | 1.1302 | 51.667% | 26.415% |
| V2 + 2.52M Slim | 41096 | 2.520 | 1.2867 | 0.6651 | 0.8558 | 38.333% | 14.035% |
| V3 + 2.52M Slim | 41096 | 2.520 | 1.2867 | 0.5101 | 0.6563 | 43.333% | 18.868% |

Stock/V2/V3 have no refiner (0 bytes / 0 MMACs / 0 added ms). 5.70M uses the verified Host C 2.215704 ms/crop and cascade crop counts; slim used real Host C 1.286710 ms/crop in this run.

## Honest verdict

- Slim is close but **not equal** to 5.70M: V2 **54.630%** vs **55.370%** (-0.740 pp); V3 **46.111%** vs **46.296%** (-0.185 pp).
- Hard negatives do **not** improve: V2+Slim 97.143% / 3 FP boxes vs V2+5.70M 97.143% / 3; V3 both 99.048% / 1 FP.
- Slim activates refinement less often on Backlit/Blur (V2: 38.3% / 14.0% vs 5.70M 50.0% / 24.6%).
- Runtime: **0.8558 ms/frame** (V2+Slim) vs **1.4737** (V2+5.70M); **0.6563** (V3+Slim) vs **1.1302** (V3+5.70M). File size **41,096 B** vs **84,472 B**; MACs **2.520M** vs **5.698M**.

Slim-2 is an apples-to-apples measured comparison, not a claim that slim replaces 5.70M. A deployment choice should use the V2 or V3 upstream based on the hard-negative/recall tradeoff, then accept the slim ~0.2–0.7 pp positive lock loss if the 1.67x refiner speed / 51% size reduction matters.

**Stop point: no Stage 4B work was started.**
