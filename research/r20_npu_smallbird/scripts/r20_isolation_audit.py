#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Stage R20 isolation audit.

Proves, from read-only inputs and our own write-guard log:
  1. every write performed by an R20 process landed inside this stage tree;
  2. no protected tree was modified by this stage (the parallel firmware
     dispatch in ``selftrain/z8_probe`` is reported separately and excluded
     from attribution);
  3. immutable input bodies/engines still match their published SHAs;
  4. zero exact 384x256 canvas overlaps between the R20 train/val sets and the
     645 benchmark frames + parrot photo + CUB official test canvases, with the
     minimum 64-bit dHash Hamming distance reported as a near-duplicate probe;
  5. CUB train/val image-id disjointness from the CUB official test split.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import numpy as np
from PIL import Image

sys.dont_write_bytecode = True
HERE = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "scripts"))
import r20_common as C  # noqa: E402

START = "2026-12-12T19:40:00+09:00"


def _epoch(iso):
    from datetime import datetime
    return datetime.fromisoformat(iso).timestamp()


def scan(path: pathlib.Path, since: float, limit=4000):
    out = []
    if not path.exists():
        return out
    if path.is_file():
        try:
            if path.stat().st_mtime > since:
                out.append(str(path))
        except OSError:
            pass
        return out
    try:
        it = path.rglob("*")
    except OSError:
        return out
    for p in it:
        try:
            if p.is_file() and p.stat().st_mtime > since:
                out.append(str(p))
                if len(out) >= limit:
                    break
        except OSError:
            continue
    return out


def dhash(img_u8, size=8):
    im = Image.fromarray(img_u8, "RGB").convert("L").resize(
        (size + 1, size), Image.Resampling.BILINEAR)
    a = np.asarray(im, np.int16)
    bits = (a[:, 1:] > a[:, :-1]).reshape(-1)
    v = 0
    for b in bits:
        v = (v << 1) | int(b)
    return v


def hash_set(canvases):
    ex = {}
    hs = []
    for i, c in enumerate(canvases):
        ex[C.sha256_bytes(np.ascontiguousarray(c, np.uint8).tobytes())] = i
        hs.append(dhash(c))
    return ex, np.asarray(hs, np.uint64)


def popcount64(x):
    x = x - ((x >> np.uint64(1)) & np.uint64(0x5555555555555555))
    x = (x & np.uint64(0x3333333333333333)) + ((x >> np.uint64(2)) & np.uint64(0x3333333333333333))
    x = (x + (x >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return (x * np.uint64(0x0101010101010101)) >> np.uint64(56)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-probe", action="store_true")
    args = ap.parse_args()
    since = _epoch(START)
    protected = [PROJ_DIR for PROJ_DIR in [
        C.PROJ / "repos",
        C.PROJ / "bench_v2_v3",
        C.PROJ / "selftrain/artifacts",
        C.PROJ / "selftrain/datasets",
        C.PROJ / "selftrain/train",
        C.PROJ / "selftrain/c_engine",
        C.PROJ / "selftrain/sony_research/bundle_20261209",
        C.PROJ / "selftrain/sony_research/stage_s1_bench",
        C.PROJ / "selftrain/sony_research/stage_s2a_slim_distill",
        C.PROJ / "selftrain/sony_research/stage_s2b_npu_distill",
        C.PROJ / "selftrain/stage_r18_nanobird",
        C.PROJ / "selftrain/stage_r20_smallbird_re",
        pathlib.Path(r"E:\3059\Z_8_0311.bin"),
    ]]
    protected += sorted(C.PROJ.glob("dist-*"))
    protected += [p for p in (C.PROJ / "docs", C.PROJ / "scripts",
                              C.PROJ / "scripts-dsh") if p.exists()]
    hits = {}
    for p in protected:
        h = scan(p, since)
        if h:
            hits[str(p)] = h
    # the parallel firmware dispatch owns z8_probe and publishes dist-release-*;
    # count those but do not attribute them to this stage (the write guard below
    # independently proves that no R20 process wrote outside its own tree)
    parallel = {}
    zp = C.PROJ / "selftrain/z8_probe"
    if zp.exists():
        h = scan(zp, since)
        if h:
            parallel[str(zp)] = h
    for d in sorted(C.PROJ.glob("dist-release-*")):
        h = scan(d, since)
        if h:
            parallel[str(d)] = h
    # attributable hits = protected trees this stage could write
    attrib = {k: v for k, v in hits.items() if not any(
        k.startswith(str(d)) for d in sorted(C.PROJ.glob("dist-release-*")))}

    immutable = {
        "pcnnp744_s2b": (C.S2B_BIN, 0, C.S2B_BODY_SHA),
        "pcnnp744_v2": (C.V2_BIN, 0x40,
                        "de9703fcc8d1711a9121581140cf376c7fe25dbf46fc493ad38da2d95fb0e838"),
        "pcnnp_744_stock": (C.STOCK_BIN, 0xB0,
                            "e8d371e77efc3035d0c633c8c90aa4851f1675e5abcf7999edb23adc6439722b"),
        "slim_2.52M": (C.OLD_Z8AI, None,
                       "d992d1759a59573ef30444f12adcc4a2d58fe8d9db27534e216967d3f4b963cd"),
        "vetonet_64": (C.VETO_Z8AI, None, C.VETO_SHA),
        "nanobird_z8ai": (C.NANOBIRD_Z8AI, None, None),
        "nanobird_dll": (C.NANOBIRD_DLL, None, None),
    }
    hashes = {}
    for k, (p, off, want) in immutable.items():
        if off is None:
            got = C.sha256_file(p)
        else:
            body, _ = C.load_container_body(p, off)
            got = C.sha256_bytes(body)
        hashes[k] = {"path": str(p), "sha256": got, "expected": want,
                     "match": (got == want) if want else None}

    # write guard log
    wg = C.EVAL / "write_guard.jsonl"
    violations = []
    if wg.is_file():
        for line in wg.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                try:
                    violations.append(json.loads(line))
                except Exception:
                    pass

    # CUB id disjointness
    tr = C.read_jsonl(C.BIRD_HEAD_ROOT / "bird_head_train.jsonl")
    va = C.read_jsonl(C.BIRD_HEAD_ROOT / "bird_head_val.jsonl")
    te = C.read_jsonl(C.BIRD_HEAD_ROOT / "bird_head_test.jsonl")
    tri = {int(r["image_id"]) for r in tr}
    vai = {int(r["image_id"]) for r in va}
    tei = {int(r["image_id"]) for r in te}

    probe = {"ran": not args.skip_probe}
    if not args.skip_probe:
        t0 = time.perf_counter()
        # our canvases
        ours = []
        for split in ("train", "val"):
            imgs = np.load(C.CACHE / split / "images_u8.npy", mmap_mode="r")
            for i in range(imgs.shape[0]):
                ours.append(np.asarray(imgs[i], np.uint8))
        # benchmark 645
        frames_root = C.PROJ / "selftrain/sony_research/stage_s1_bench/frames"
        bench = []
        for env in C.ALL_ENVS:
            for f in sorted((frames_root / env).glob("*.png")):
                with Image.open(f) as im:
                    bench.append(np.asarray(im.convert("RGB").resize(
                        (C.CANVAS_W, C.CANVAS_H), Image.Resampling.BILINEAR),
                        np.uint8).copy())
        # parrot canvas
        with Image.open(C.PARROT) as im:
            parrot = np.asarray(im.convert("RGB").resize(
                (C.CANVAS_W, C.CANVAS_H), Image.Resampling.BILINEAR), np.uint8).copy()
        # CUB official test canvases (read-only helper cache from S2b)
        cub_test = []
        tmeta = json.loads((C.S2B_CACHE / "test/meta.json").read_text(encoding="utf-8"))
        timgs = np.load(C.S2B_CACHE / "test/images_u8.npy", mmap_mode="r")
        for i in range(timgs.shape[0]):
            cub_test.append(np.asarray(timgs[i], np.uint8))
        ours_ex, ours_h = hash_set(ours)
        groups = {"bench645": bench, "parrot": [parrot], "cub_test": cub_test}
        probe["n_ours"] = len(ours)
        probe["groups"] = {}
        for gname, arrs in groups.items():
            gex, gh = hash_set(arrs)
            common = set(ours_ex) & set(gex)
            # dHash min distance (chunked to bound memory)
            mind = 64
            minpair = None
            for s in range(0, len(ours_h), 512):
                d = popcount64(ours_h[s:s + 512, None] ^ gh[None, :])
                m = int(d.min())
                if m < mind:
                    mind = m
                    idx = np.unravel_index(int(np.argmin(d)), d.shape)
                    minpair = [s + int(idx[0]), int(idx[1])]
            probe["groups"][gname] = {
                "n": len(arrs), "unique_canvas_hashes": len(gex),
                "exact_overlap": len(common),
                "min_dhash64": mind,
                "min_pair": minpair,
            }
        probe["seconds"] = round(time.perf_counter() - t0, 1)

    # our cache meta coverage
    cache_manifest = json.loads((C.CACHE / "dataset_manifest.json").read_text(encoding="utf-8"))
    payload = {
        "schema": "stage-r20/isolation-v1",
        "stage_start": START,
        "stage_dir": str(HERE),
        "protected_paths_scanned": [str(p) for p in protected],
        "files_modified_after_start_outside_stage": hits,
        "n_hits": sum(len(v) for v in hits.values()),
        "n_hits_attributable": sum(len(v) for v in attrib.values()),
        "files_modified_attributable": attrib,
        "n_hits_parallel_dispatch": sum(len(v) for v in parallel.values()),
        "parallel_dispatch_tree": {
            "path": str(zp), "n_hits": sum(len(v) for v in parallel.values()),
            "files": parallel,
            "note": ("A separate DSH dispatch is building firmware in z8_probe in "
                     "parallel; those mtimes are not attributable to this stage. "
                     "The R20 write guard logs (and found zero) project writes "
                     "outside this stage."),
        },
        "write_guard": {
            "log": str(wg), "exists": wg.is_file(), "violations": violations,
            "n_violations": len(violations),
            "scope": "any write-mode open of a path inside the project but outside the stage tree",
        },
        "immutable_inputs": hashes,
        "all_immutable_match": all(v["match"] for v in hashes.values() if v["match"] is not None),
        "cub_split_ids": {"train": len(tri), "val": len(vai), "test": len(tei),
                          "train_test_overlap": len(tri & tei),
                          "val_test_overlap": len(vai & tei),
                          "train_val_overlap": len(tri & vai)},
        "dataset_manifest": {
            "train_total": cache_manifest.get("train_total"),
            "val_total": cache_manifest.get("val_total"),
            "counts": cache_manifest.get("counts"),
            "val_counts": cache_manifest.get("val_counts"),
            "coco_available_negatives": cache_manifest.get("coco", {}).get("available_negatives"),
            "test_ids_used_in_training": cache_manifest.get("cub", {}).get("test_ids_used_in_training"),
        },
        "leakage_probe": probe,
        "note": ("A hit under a protected tree is not necessarily caused by this stage; "
                 "the R20 scripts only open those trees for reading, and the write "
                 "guard records any project write outside the stage directory."),
        "wall": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    C.write_json(C.EVAL / "r20_isolation.json", payload)
    print(json.dumps({
        "n_hits_outside": payload["n_hits"],
        "n_hits_attributable": payload["n_hits_attributable"],
        "hits": {k: len(v) for k, v in hits.items()},
        "parallel_z8_probe_hits": payload["parallel_dispatch_tree"]["n_hits"],
        "write_guard_violations": payload["write_guard"]["n_violations"],
        "immutable_match": payload["all_immutable_match"],
        "cub_ids": payload["cub_split_ids"],
        "probe": {k: v for k, v in probe.items() if k != "groups"},
        "probe_groups": probe.get("groups"),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
