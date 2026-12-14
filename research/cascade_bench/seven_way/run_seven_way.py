#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Slim-2: seven-way bird-eye cascade comparison."""
from __future__ import annotations
import hashlib, importlib.util, json, math, pathlib, sys, time
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
SEVEN = ROOT / "selftrain" / "cascade_bench" / "seven_way"
V21_PATH = ROOT / "selftrain" / "cascade_bench" / "run_cascade_benchmark_v21.py"
spec = importlib.util.spec_from_file_location("cascade_v21", V21_PATH)
V = importlib.util.module_from_spec(spec); spec.loader.exec_module(V)
base = V.base; B = base.B
base.BUILD = SEVEN / "build"
base.CACHE_DIR = SEVEN / "cache"
base.CASCADE = SEVEN
BIRD_SLIM = ROOT / "selftrain" / "artifacts" / "bird_refine_headzoom_slim.z8ai"
SHA_SLIM = "d992d1759a59573ef30444f12adcc4a2d58fe8d9db27534e216967d3f4b963cd"
TAG_SLIM = "slim"
OUT = SEVEN / "seven_way_comparison.json"
CHART = SEVEN / "seven_way_chart.png"
REPORT = SEVEN / "seven_way_report.md"
BASELINE = ROOT / "bench_v2_v3" / "v2_vs_v3_benchmark.json"
CASCADE = ROOT / "selftrain" / "cascade_bench" / "cascade_benchmark.json"
MODES = ("isp_fullres", "ipu_384x256")
ENVS = [s["key"] for s in B.ENV_SPECS if s["kind"] == "positive"]

def sha(p): return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()

def main():
    for p, h in ((BIRD_SLIM,SHA_SLIM),):
        assert p.is_file() and sha(p)==h, f"bad {p}"
    baseline = json.loads(BASELINE.read_text(encoding="utf-8"))
    cascade = json.loads(CASCADE.read_text(encoding="utf-8"))
    assert cascade["baseline_verification"]["passed"]
    assert cascade["models"]["v2.1"]["sha256"] == "db2a2024e26ee625bafa8df1fe633252b3c7a8fcbacf8e0ff7b7d00a183119c7"
    # exact baseline catches requested by the user
    m = baseline["aggregate_positive"]["models"]
    assert abs(m["stock"]["eye_cam_pct"] - 21.296) < 1e-9 and abs(m["stock"]["eye_raw_pct"] - 28.333) < 1e-9
    assert abs(m["v2"]["eye_cam_pct"] - 52.037) < 1e-9 and abs(m["v3"]["eye_cam_pct"] - 43.148) < 1e-9
    n = baseline["aggregate_negative"]["metrics"]
    assert abs(n["stock"]["clean_frame_pct"] - 78.095) < 1e-9
    assert abs(n["v2"]["clean_frame_pct"] - 94.286) < 1e-9
    assert abs(n["v3"]["clean_frame_pct"] - 99.048) < 1e-9

    # Rebuild the exact 645-frame environment/crop corpus (same 744 + same ROIs).
    models, consumer, body_shas = base.load_detection_models(__import__("logging").getLogger("seven"))
    source_info = B.inspect_source_directory(__import__("logging").getLogger("seven"))
    negative_data = B.build_negative_dataset(__import__("logging").getLogger("seven"))
    overlay = B.make_branch_overlay()
    env_cache = {}
    logger = __import__("logging").getLogger("seven")
    for specenv in B.ENV_SPECS:
        env_cache[specenv["key"]] = B.build_environment_images(specenv, negative_data, overlay, logger)
    for specenv in B.ENV_SPECS:
        key = specenv["key"]
        assert env_cache[key]["sequence_sha256"] == baseline["environments"][key]["sequence_sha256"], key
    records_by_env = {}
    for specenv in B.ENV_SPECS:
        key = specenv["key"]
        records, _ = B.run_environment_benchmark(models, consumer, env_cache[key]["images"], key, logger)
        records_by_env[key] = records
    base.baseline_verify(records_by_env, baseline)
    base.B_ENV_CACHE = env_cache
    crops, states, build_info, _ = base.build_frame_state(
        records_by_env, {k: env_cache[k]["images"] for k in env_cache}, negative_data, overlay)
    base.CROPS_CACHE = crops
    binary = base.build_host_batch()
    raw = SEVEN / "_tmp_slim.raw"; csv = SEVEN / "_tmp_slim.csv"
    try:
        with raw.open("wb") as f:
            for crop in crops: f.write(np.ascontiguousarray(crop["image"]).tobytes())
        cmd = (f"cd {base.verify.q(base.verify.to_wsl(base.BUILD))} && "
               f"{base.verify.q(base.verify.to_wsl(binary))} "
               f"{base.verify.q(base.verify.to_wsl(BIRD_SLIM))} "
               f"{base.verify.q(base.verify.to_wsl(raw))} {len(crops)} "
               f"{base.verify.q(base.verify.to_wsl(csv))} 300")
        result = base.verify.wsl(cmd, timeout=1800)
        if result.returncode != 0: raise RuntimeError(result.stderr)
        if "AddressSanitizer" in result.stderr or "runtime error:" in result.stderr: raise RuntimeError(result.stderr)
        data = np.loadtxt(csv, delimiter=",", skiprows=1)
        assert data.shape == (len(crops),83), data.shape
        outputs = data[:,1:].astype(np.int32)
        timing = {}
        for line in result.stdout.splitlines():
            fields = dict(tok.split("=",1) for tok in line.split() if "=" in tok)
            if line.startswith("frames="): timing.update(frames=int(fields["frames"]), inference_ms=float(fields["inference_ms"]), ms_per_frame=float(fields["ms_per_frame"]))
            if line.startswith("bench_frames="): timing.update(bench_frames=int(fields["bench_frames"]), bench_ms_per_frame=float(fields["bench_ms_per_frame"]))
    finally:
        raw.unlink(missing_ok=True); csv.unlink(missing_ok=True)
    for crop in crops:
        row = outputs[crop["crop_id"]]
        p = float(base.sigmoid(row[0]/4096.0))
        coords = base.decode_int(row[2:2+base.BINS_X], row[2+base.BINS_X:2+base.BINS_X+base.BINS_Y])[0]
        gate, peak = base.peak_gate(row)
        full, eye384 = base.project_eye((float(coords[0]),float(coords[1])), tuple(crop["box_mode"]), crop["mode"], tuple(crop["native_size"]))
        crop[TAG_SLIM] = {"p_bird":p,"eye_norm":[float(coords[0]),float(coords[1])],
                          "eye_full":[float(full[0]),float(full[1])],"eye_384":[float(eye384[0]),float(eye384[1])],
                          "gate_ok":bool(gate),"peak":peak}
    base.CROPS_CACHE = crops
    safe_slim = V.aggregate_safe(states, TAG_SLIM)
    safe_570 = cascade["safe"]
    # runtime crop counts from the verified v2.1 cascade, reused for the same V2/V3 ROI set
    rt = cascade["runtime"]
    def cfg_raw(name, model, bytes_, macs, refiner=None):
        p = baseline["aggregate_positive"]["models"][model]
        neg = baseline["aggregate_negative"]["metrics"][model]
        per = {}
        for key in ENVS:
            per[key] = {"frames": baseline["environments"][key]["metrics"][model]["frames"],
                        "eye_cam_pct": baseline["environments"][key]["metrics"][model]["eye_cam_pct"],
                        "eye_raw_pct": baseline["environments"][key]["metrics"][model]["eye_raw_pct"]}
        base_block = {"positive_pooled": {"frames": p["frames"], "eye_cam_pct": p["eye_cam_pct"], "eye_raw_pct": p["eye_raw_pct"]},
                      "positive_per_env": per,
                      "negative": {"frames": 105, "eye_clean_pct": neg["clean_frame_pct"], "fp_boxes": neg["fp_total_boxes"]}}
        return {"name": name, "bytes": bytes_, "macs": macs, "refiner": refiner,
                "positive_pooled": base_block["positive_pooled"], "positive_per_env": per,
                "negative": base_block["negative"],
                "feeds": {mode: {**base_block, "runtime": {"host_c_ms_per_crop":0.0,"crops_per_frame":0.0,"added_ms_per_frame":0.0}}
                          for mode in MODES},
                "refinement": None, "runtime": {"host_c_ms_per_crop":0.0,"crops_per_frame":0.0,"added_ms_per_frame":0.0}}
    def cfg_safe(name, model, safe, bytes_, macs, timing, cropcount):
        headline = safe[model]["isp_fullres"]
        p = headline["positive_pooled"]
        per = {}
        for key in ENVS:
            e = headline["positive_per_env"][key]
            per[key] = {"frames": e["frames"], "eye_cam_pct": e["safe_eye_pct"],
                        "baseline_eye_pct": e["baseline_eye_pct"],
                        "refined_active": e["refined_active"], "recovered": e["recovered"]}
        neg = headline["negative_pooled"]
        ms = timing.get("bench_ms_per_frame", 0.0)
        cpf = cropcount / 645.0
        feeds = {}
        for mode in MODES:
            m = safe[model][mode]
            mp = m["positive_pooled"]
            mn = m["negative_pooled"]
            feeds[mode] = {
                "positive_pooled": {"frames": mp["frames"], "eye_cam_pct": mp["safe_eye_pct"], "eye_raw_pct": mp["baseline_eye_pct"]},
                "positive_per_env": {k: {"frames": m["positive_per_env"][k]["frames"], "eye_cam_pct": m["positive_per_env"][k]["safe_eye_pct"],
                                          "baseline_eye_pct": m["positive_per_env"][k]["baseline_eye_pct"],
                                          "refined_active": m["positive_per_env"][k]["refined_active"], "recovered": m["positive_per_env"][k]["recovered"]} for k in ENVS},
                "negative": {"frames": mn["frames"], "eye_clean_pct": mn["safe_eye_clean_pct"], "fp_boxes": mn["safe_eye_fp_boxes"]},
                "runtime": {"host_c_ms_per_crop":ms,"crops_per_frame":cpf,"added_ms_per_frame":ms*cpf},
            }
        return {"name": name, "bytes": bytes_, "macs": macs, "refiner":"Safe Refine + Head-to-Eye Recovery",
                "positive_pooled": {"frames": p["frames"], "eye_cam_pct": p["safe_eye_pct"], "eye_raw_pct": p["baseline_eye_pct"]},
                "positive_per_env": per,
                "negative": {"frames": neg["frames"], "eye_clean_pct": neg["safe_eye_clean_pct"], "fp_boxes": neg["safe_eye_fp_boxes"]},
                "feeds": feeds,
                "refinement": {k: {"active": headline["positive_per_env"][k]["refined_active"],
                                    "rate_pct": headline["positive_per_env"][k]["refine_rate_on_locked_pct"]}
                                for k in ("4_blur_gull","6_backlit_gull")},
                "runtime": {"host_c_ms_per_crop":ms,"crops_per_frame":cpf,"added_ms_per_frame":ms*cpf}}
    cfgs = {
      "Stock (原厂)": cfg_raw("Stock (原厂)", "stock", 0, 0),
      "V2": cfg_raw("V2", "v2", 0, 0),
      "V3": cfg_raw("V3", "v3", 0, 0),
      "V2 + 5.70M": cfg_safe("V2 + 5.70M", "v2", safe_570, 84472, 5697792,
                              {"bench_ms_per_frame": rt["host_c_v21"]["bench_ms_per_frame"]}, rt["models"]["v2"]["isp_fullres"]["crops_total"]),
      "V3 + 5.70M": cfg_safe("V3 + 5.70M", "v3", safe_570, 84472, 5697792,
                              {"bench_ms_per_frame": rt["host_c_v21"]["bench_ms_per_frame"]}, rt["models"]["v3"]["isp_fullres"]["crops_total"]),
      "V2 + 2.52M Slim": cfg_safe("V2 + 2.52M Slim", "v2", safe_slim, 41096, 2519712, timing, rt["models"]["v2"]["isp_fullres"]["crops_total"]),
      "V3 + 2.52M Slim": cfg_safe("V3 + 2.52M Slim", "v3", safe_slim, 41096, 2519712, timing, rt["models"]["v3"]["isp_fullres"]["crops_total"]),
    }
    payload = {"schema":"z8-bird-eye-seven-way/v1",
      "meta":{"frames":645,"positive_frames":540,"negative_frames":105,
              "environments":ENVS,"policy":{"tau_refine":0.35,"tau_recover":0.65,"peak_gate":256},
              "created_utc":time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime())},
      "sources":{"baseline":str(BASELINE),"baseline_sha256":sha(BASELINE),
                 "cascade":str(CASCADE),"cascade_sha256":sha(CASCADE),
                 "slim":str(BIRD_SLIM),"slim_sha256":sha(BIRD_SLIM)},
      "baseline_verification":{"stock":{"eye_cam_pct":m["stock"]["eye_cam_pct"],"clean_pct":n["stock"]["clean_frame_pct"]},
          "v2":{"eye_cam_pct":m["v2"]["eye_cam_pct"],"clean_pct":n["v2"]["clean_frame_pct"]},
          "v3":{"eye_cam_pct":m["v3"]["eye_cam_pct"],"clean_pct":n["v3"]["clean_frame_pct"]}},
      "configurations":cfgs,
      "slim_safe":{"v2":safe_slim["v2"]["isp_fullres"],"v3":safe_slim["v3"]["isp_fullres"]},
      "slim_runtime":timing,
      "crops_total":len(crops),
      "mode_note":"Both feeds use the same ROI crop list and the same safe policy; isp_fullres is the headline. The upstream 744 metrics are identical for isp_fullres and ipu_384x256 in this benchmark."}
    OUT.write_text(json.dumps(payload,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    print("wrote",OUT,"crops",len(crops),"slim timing",timing)
    return 0
if __name__=="__main__": raise SystemExit(main())
