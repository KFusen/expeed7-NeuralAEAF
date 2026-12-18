#!/usr/bin/env python3
"""Fetch real research-grade upside-down / hanging / climbing / acrobatic bird
photos from iNaturalist Open Data onto datasets/acrobatic_birds.

Pure CPU + network (zero GPU usage). Polite rate limiting and resumable manifest.
"""
from __future__ import annotations

import json
import sys
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
import os
from pathlib import Path
from PIL import Image

OUT_DIR = Path(os.environ.get("Z8_TRAIN_ROOT", ".")) / "datasets" / "acrobatic_birds"
IMG_DIR = OUT_DIR / "images"
META_PATH = OUT_DIR / "raw_meta.json"

# Taxa famed for upside-down hanging, head-down climbing, inverted flower-feeding,
# vertical clinging, and steep diving/banking postures.
GROUPS = [
    ("white_eye_zosterops", "Zosterops", 75),        # 绣眼 (exact match to user torture shots!)
    ("nuthatch_sitta",      "Sitta", 70),            # 䴓 (head-down vertical tree climbing)
    ("tit_cyanistes",       "Cyanistes", 60),        # 青山雀 (upside-down twig hanging)
    ("long_tailed_tit",     "Aegithalos", 60),       # 长尾山雀 (acrobatic upside-down hanging)
    ("chickadee_poecile",   "Poecile", 55),          # 山雀 (inverted feeding)
    ("sunbird_cinnyris",    "Cinnyris", 65),         # 太阳鸟 (upside-down flower nectar feeding)
    ("hanging_parrot",      "Loriculus", 45),        # 短尾鹦鹉 (true upside-down roosting/hanging)
    ("creeper_certhia",     "Certhia", 45),          # 旋木雀 (vertical bark clinging)
    ("hummingbird",         "Archilochus", 45),      # 蜂鸟 (steep angle flower feeding)
    ("swallow_hirundo",     "Hirundo", 45),          # 燕子 (banking/diving flight)
    ("kingfisher_alcedo",   "Alcedo", 45),           # 翠鸟 (steep plunge/perch angles)
]

UA = "Z8BirdSkeletonTrainer/1.0 (research dataset builder)"


def fetch_group_urls(tag: str, taxon: str, target_n: int) -> list[dict]:
    items: list[dict] = []
    seen_ids: set[int] = set()
    page = 1
    while len(items) < target_n and page <= 4:
        qs = urllib.parse.urlencode({
            "taxon_name": taxon,
            "quality_grade": "research",
            "photos": "true",
            "per_page": min(100, target_n * 2),
            "page": page,
            "order_by": "votes",
        })
        url = f"https://api.inaturalist.org/v1/observations?{qs}"
        req = urllib.request.Request(url, headers={"User-Agent": UA})
        try:
            with urllib.request.urlopen(req, timeout=15) as r:
                data = json.loads(r.read().decode("utf-8"))
        except Exception as e:
            print(f"  [warn] {tag} page {page}: {e}", flush=True)
            break
        results = data.get("results") or []
        if not results:
            break
        for obs in results:
            oid = obs.get("id")
            if oid in seen_ids:
                continue
            photos = obs.get("photos") or []
            if not photos:
                continue
            p0 = photos[0]
            sq_url = p0.get("url") or ""
            if not sq_url:
                continue
            med_url = sq_url.replace("/square.", "/medium.")
            seen_ids.add(oid)
            items.append({
                "id": oid,
                "group": tag,
                "taxon": taxon,
                "url": med_url,
                "license": p0.get("license_code") or "",
            })
            if len(items) >= target_n:
                break
        page += 1
        time.sleep(0.5)
    print(f"[api] {tag:22s} ({taxon:12s}): {len(items)} candidates", flush=True)
    return items


def download_one(rec: dict) -> dict | None:
    fn = f"{rec['group']}_{rec['id']}.jpg"
    dst = IMG_DIR / fn
    if dst.is_file() and dst.stat().st_size > 4096:
        try:
            with Image.open(dst) as im:
                w, h = im.size
            if w >= 240 and h >= 180:
                rec = dict(rec)
                rec["image"] = f"images/{fn}"
                rec["width"], rec["height"] = w, h
                return rec
        except Exception:
            dst.unlink(missing_ok=True)
    req = urllib.request.Request(rec["url"], headers={"User-Agent": UA})
    for attempt in range(2):
        try:
            with urllib.request.urlopen(req, timeout=15) as r:
                raw = r.read()
            if len(raw) < 4096:
                return None
            dst.write_bytes(raw)
            with Image.open(dst) as im:
                im.verify()
            with Image.open(dst) as im:
                w, h = im.size
            if w < 240 or h < 180:
                dst.unlink(missing_ok=True)
                return None
            rec = dict(rec)
            rec["image"] = f"images/{fn}"
            rec["width"], rec["height"] = w, h
            return rec
        except Exception:
            dst.unlink(missing_ok=True)
            time.sleep(0.3)
    return None


def main() -> int:
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    all_cands: list[dict] = []
    for tag, taxon, n in GROUPS:
        all_cands.extend(fetch_group_urls(tag, taxon, n))
    print(f"[fetch] total candidates={len(all_cands)}, downloading to {IMG_DIR} ...", flush=True)

    saved: list[dict] = []
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(download_one, rec) for rec in all_cands]
        for idx, f in enumerate(as_completed(futs), 1):
            res = f.result()
            if res is not None:
                saved.append(res)
            if idx % 100 == 0 or idx == len(futs):
                print(f"  [dl] {idx}/{len(futs)} processed, {len(saved)} valid", flush=True)

    saved.sort(key=lambda r: (r["group"], r["id"]))
    META_PATH.write_text(json.dumps({"count": len(saved), "items": saved}, indent=2), encoding="utf-8")
    print(f"[done] saved {len(saved)} acrobatic/inverted bird photos -> {META_PATH}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
