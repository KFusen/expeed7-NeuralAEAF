#!/usr/bin/env python3
"""Append specialty birds (Cranes, Flamingos, Owls, Eagles/Raptors — including
head-tucked sleeping/preening, 180-deg head-turn, and diving postures) into
datasets/acrobatic_birds\\raw_meta.json.
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fetch_acrobatic_birds as F

EXTRA_GROUPS = [
    ("crane_grus",         "Grus",          55),  # 丹顶鹤/灰鹤/白枕鹤 (含单腿扭头埋羽休眠与飞舞)
    ("crane_antigone",     "Antigone",      35),  # 沙丘鹤/赤颈鹤
    ("flamingo_tuck",      "Phoenicopterus",40),  # 火烈鸟 (极高频扭头埋翅膀休眠/理羽)
    ("owl_bubo_strix",     "Strix",         35),  # 林鸮 (暗光/树洞/180度扭头)
    ("owl_asio_tyto",      "Asio",          30),  # 长耳鸮/短耳鸮
    ("eagle_aquila",       "Aquila",        40),  # 金雕/白肩雕等大型雕
    ("eagle_haliaeetus",   "Haliaeetus",    40),  # 白尾海雕/白头海雕 (俯冲抓鱼/展翅)
]


def main() -> int:
    F.IMG_DIR.mkdir(parents=True, exist_ok=True)
    existing = json.loads(F.META_PATH.read_text(encoding="utf-8")) if F.META_PATH.is_file() else {"items": []}
    by_key = {(r["group"], r["id"]): r for r in existing["items"]}

    cands = []
    for tag, taxon, n in EXTRA_GROUPS:
        for rec in F.fetch_group_urls(tag, taxon, n):
            if (rec["group"], rec["id"]) not in by_key:
                cands.append(rec)

    print(f"[extra] downloading {len(cands)} specialty crane/flamingo/owl/eagle photos...", flush=True)
    added = 0
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(F.download_one, r) for r in cands]
        for fut in as_completed(futs):
            res = fut.result()
            if res is not None:
                by_key[(res["group"], res["id"])] = res
                added += 1

    items = sorted(by_key.values(), key=lambda r: (r["group"], r["id"]))
    F.META_PATH.write_text(json.dumps({"count": len(items), "items": items}, indent=2), encoding="utf-8")
    print(f"[done] added={added}, total acrobatic+specialty dataset={len(items)} -> {F.META_PATH}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
