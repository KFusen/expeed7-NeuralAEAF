#!/usr/bin/env python3
"""Parallel extraction of the aligned CelebA identity parquet shards.

The Stage-2 loader only needs the aligned identity images for FACE_VIP_DUAL
Re-ID training.  Valid/test aligned shards are intentionally skipped; LFW is
the face-verification test set and the 5-point landmark pipeline uses the
original CelebA images.

Run from the repository root::

    python selftrain/tools/extract_celeba_parallel.py --workers 4
"""

from __future__ import annotations

import argparse
import json
import pathlib
import time
from multiprocessing import Pool

ROOT = pathlib.Path(__file__).resolve().parents[2]
DATASETS = ROOT / "selftrain" / "datasets"
RAW = DATASETS / "raw"
ALIGNED = DATASETS / "celeba" / "aligned"
META = DATASETS / "celeba" / "identity_metadata.jsonl"


def _extract_one(path_str: str) -> dict:
    import pyarrow.parquet as pq

    path = pathlib.Path(path_str)
    meta_path = path.with_suffix(".meta.jsonl")
    total = 0
    written = 0
    with meta_path.open("w", encoding="utf-8", newline="\n") as meta:
        parquet = pq.ParquetFile(path)
        for batch in parquet.iter_batches(batch_size=256, columns=["image", "celeb_id"]):
            for row in batch.to_pylist():
                image = row["image"]
                name = str(image["path"])
                target = ALIGNED / name[:3] / name
                if not target.exists():
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(image["bytes"])
                    written += 1
                rel = target.resolve().relative_to(DATASETS.resolve()).as_posix()
                meta.write(
                    json.dumps(
                        {
                            "image": rel,
                            "name": name,
                            "identity": int(row["celeb_id"]),
                            "split": "train",
                            "shard": path.name,
                        },
                        sort_keys=True,
                    )
                    + "\n"
                )
                total += 1
    return {"shard": path.name, "rows": total, "written": written, "meta": str(meta_path)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    shards = sorted(RAW.glob("celeba_train_*.parquet"))
    if not shards:
        raise FileNotFoundError("no CelebA train parquet shards found")
    ALIGNED.mkdir(parents=True, exist_ok=True)
    start = time.time()
    with Pool(processes=max(1, args.workers)) as pool:
        results = pool.map(_extract_one, [str(path) for path in shards])
    merged = 0
    with META.open("w", encoding="utf-8", newline="\n") as out:
        for result in results:
            meta_path = pathlib.Path(result["meta"])
            if meta_path.exists():
                with meta_path.open("r", encoding="utf-8") as handle:
                    for line in handle:
                        out.write(line)
                        merged += 1
                meta_path.unlink()
    print(
        f"[celeba] {len(shards)} train shards, {merged} metadata rows, "
        f"{sum(item['written'] for item in results)} newly written, "
        f"{time.time() - start:.1f}s"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
