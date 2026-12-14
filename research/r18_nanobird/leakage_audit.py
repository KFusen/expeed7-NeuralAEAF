#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Zero-leakage audit for stage_r18_nanobird.

Proves:
  * CUB official train/val/test image-id disjointness and that the 1,200-image
    benchmark is entirely official-test.
  * training/val manifests never contain a CUB official-test image.
  * exact 384x256 canvas-hash disjointness between the 1,200 CUB canvases and
    the 645 benchmark canvases (+ the backlit parrot canvas).
  * the 645 benchmark's COCO/fly source ids never appear in train/val/test.
  * no training image path is the parrot photo.
"""

from __future__ import annotations

import hashlib
import json
import pathlib
import sys

import numpy as np
from PIL import Image

HERE = pathlib.Path(__file__).resolve().parent
PROJ = HERE.parents[1]
if str(PROJ) not in sys.path:
    sys.path.insert(0, str(PROJ))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from nb_common import BENCH_FRAMES, ENVS, PARROT, read_json  # noqa: E402
from nb_data import (  # noqa: E402
    benchmark_source_exclusions,
    load_cub1200,
    make_train_dataset,
    make_val_dataset,
)
from selftrain.train.bird_head_dataset import read_jsonl  # noqa: E402

DATASETS = PROJ / "selftrain/datasets"
BIRD_HEAD = DATASETS / "bird_head_zoom"


def sha_rgb(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr, np.uint8).tobytes()).hexdigest()


def official_split() -> dict[int, int]:
    out = {}
    path = DATASETS / "cub/train_test_split.txt"
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) == 2:
            out[int(parts[0])] = int(parts[1])
    return out


def main() -> int:
    meta = read_json(
        PROJ / "selftrain/sony_research/stage_s2b_npu_distill/cache/test/meta.json"
    )
    cub1200 = load_cub1200()
    ids_1200 = set(cub1200["cub_ids"])
    split = official_split()

    pos = {
        s: read_jsonl(BIRD_HEAD / f"bird_head_{s}.jsonl")
        for s in ("train", "val", "test")
    }
    neg = {
        s: read_jsonl(BIRD_HEAD / f"hard_neg_{s}.jsonl")
        for s in ("train", "val", "test")
    }
    pos_ids = {
        s: {int(r["image_id"]) for r in pos[s] if r.get("image_id") is not None}
        for s in pos
    }
    neg_cub_ids = {
        s: {
            int(r["source_image_id"])
            for r in neg[s]
            if r.get("source") == "cub_nonhead" and r.get("source_image_id") is not None
        }
        for s in neg
    }

    checks: dict[str, object] = {}
    checks["cub1200_all_official_test"] = all(split[int(i)] == 0 for i in ids_1200)
    checks["cub1200_unique"] = len(ids_1200) == 1200
    checks["train_vs_test_id_overlap"] = sorted(pos_ids["train"] & pos_ids["test"])
    checks["val_vs_test_id_overlap"] = sorted(pos_ids["val"] & pos_ids["test"])
    checks["train_vs_val_id_overlap"] = sorted(pos_ids["train"] & pos_ids["val"])
    checks["cub1200_vs_train_ids"] = sorted(ids_1200 & pos_ids["train"])
    checks["cub1200_vs_val_ids"] = sorted(ids_1200 & pos_ids["val"])
    checks["cub1200_vs_train_nonhead_ids"] = sorted(ids_1200 & neg_cub_ids["train"])
    checks["train_pos_ids_all_official_train"] = all(split[int(i)] == 1 for i in pos_ids["train"])
    checks["val_pos_ids_all_official_train"] = all(split[int(i)] == 1 for i in pos_ids["val"])
    checks["test_pos_ids_all_official_test"] = all(split[int(i)] == 0 for i in pos_ids["test"])

    # exact canvas hashes
    canvas_1200 = set()
    images = np.load(
        PROJ / "selftrain/sony_research/stage_s2b_npu_distill/cache/test/images_u8.npy",
        mmap_mode="r",
    )
    for i in range(len(meta)):
        canvas_1200.add(sha_rgb(np.asarray(images[i])))
    bench_hashes = set()
    bench_count = 0
    for env in ENVS + ["10_nonbird_neg"]:
        folder = BENCH_FRAMES / env
        for path in sorted(folder.glob("*.png")):
            with Image.open(path) as handle:
                arr = np.asarray(handle.convert("RGB"), np.uint8)
            bench_hashes.add(sha_rgb(arr))
            bench_count += 1
    checks["cub1200_unique_canvas_hashes"] = len(canvas_1200)
    checks["bench_frames"] = bench_count
    checks["bench_unique_canvas_hashes"] = len(bench_hashes)
    checks["cub1200_vs_645_canvas_collisions"] = len(canvas_1200 & bench_hashes)

    with Image.open(PARROT) as handle:
        parrot = handle.convert("RGB").resize((384, 256), Image.Resampling.BILINEAR)
        parrot_hash = sha_rgb(np.asarray(parrot, np.uint8))
        parrot_full_hash = hashlib.sha256(parrot.tobytes()).hexdigest()
    checks["parrot_canvas_hash"] = parrot_hash
    checks["parrot_vs_645_canvas_collisions"] = int(parrot_hash in bench_hashes)
    checks["parrot_vs_1200_canvas_collisions"] = int(parrot_hash in canvas_1200)

    manifest = read_json(PROJ / "selftrain/sony_research/stage_s1_bench/frames_manifest.json")
    bench_coco = set(int(x) for x in manifest["negative_audit"]["selected_coco_ids"])
    bench_coco.add(int(manifest["negative_audit"]["background_coco_id"]))
    train_coco = set()
    for s in ("train", "val", "test"):
        for r in neg[s]:
            if r.get("source") == "coco_nonbird" and r.get("source_image_id") is not None:
                train_coco.add(int(r["source_image_id"]))
    checks["bench_coco_ids"] = len(bench_coco)
    checks["train_coco_ids"] = len(train_coco)
    checks["raw_manifest_bench_coco_vs_train_coco"] = len(bench_coco & train_coco)

    # Effective training/validation sets after the benchmark-source filter.
    fly_names = set(manifest["negative_audit"]["fly_files_used"])
    eff = {}
    for split, factory in (("train", make_train_dataset), ("val", make_val_dataset)):
        ds = factory().dataset
        coco_left = sum(
            1
            for r in ds.negative_rows
            if r.get("source") == "coco_nonbird"
            and r.get("source_image_id") is not None
            and int(r["source_image_id"]) in bench_coco
        )
        fly_left = sum(
            1
            for r in ds.negative_rows
            if r.get("source") == "fly"
            and pathlib.Path(str(r.get("source_image", r.get("image_path", "")))).name
            in fly_names
        )
        eff[split] = {
            "negatives": len(ds.negative_rows),
            "benchmark_coco_left": coco_left,
            "benchmark_fly_left": fly_left,
        }
    checks["effective_sets"] = eff

    fly_names = set(manifest["negative_audit"]["fly_files_used"])
    train_fly = set()
    for s in ("train", "val", "test"):
        for r in neg[s]:
            if r.get("source") == "fly":
                train_fly.add(pathlib.Path(str(r.get("source_image", r.get("image_path")))).name)
    checks["bench_fly_files"] = sorted(fly_names)
    checks["train_fly_files"] = sorted(train_fly)
    checks["bench_fly_vs_train_fly"] = sorted(fly_names & train_fly)

    all_paths = [str(r.get("image_path", "")) for s in neg for r in neg[s]]
    all_paths += [str(r.get("image_path", "")) for s in pos for r in pos[s]]
    checks["parrot_path_in_training"] = sum(1 for p in all_paths if "media_1796853446310" in p)

    protected_ok = {
        "no_1200_overlap": not checks["cub1200_vs_train_ids"] and not checks["cub1200_vs_val_ids"],
        "no_645_canvas_overlap": checks["cub1200_vs_645_canvas_collisions"] == 0,
        "no_coco_overlap": all(
            eff[s]["benchmark_coco_left"] == 0 for s in eff
        ),
        "no_fly_overlap": all(eff[s]["benchmark_fly_left"] == 0 for s in eff),
        "no_parrot": checks["parrot_path_in_training"] == 0 and not checks["parrot_vs_645_canvas_collisions"],
        "official_split_respected": bool(
            checks["cub1200_all_official_test"]
            and checks["train_pos_ids_all_official_train"]
            and checks["val_pos_ids_all_official_train"]
            and checks["test_pos_ids_all_official_test"]
        ),
    }
    report = {
        "schema": "stage-r18/leakage-v1",
        "checks": checks,
        "protected_ok": protected_ok,
        "pass": all(protected_ok.values()),
        "counts": {
            "train_pos": len(pos["train"]),
            "train_neg": len(neg["train"]),
            "val_pos": len(pos["val"]),
            "val_neg": len(neg["val"]),
            "cub1200": len(meta),
        },
    }
    (HERE / "eval/leakage.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(protected_ok, indent=2))
    print(json.dumps({k: checks[k] for k in checks if isinstance(checks[k], (int, bool))}, indent=2))
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
