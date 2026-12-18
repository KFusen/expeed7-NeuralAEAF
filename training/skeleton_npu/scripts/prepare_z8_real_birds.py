#!/usr/bin/env python3
"""
prepare_z8_real_birds.py -- real Z8 bird photos -> 768x512 JPEGs + teacher-labelled manifest.

Smoke:  python prepare_z8_real_birds.py --smoke --limit 24
Full:   python prepare_z8_real_birds.py

Labels are teacher pseudo-labels (flip TTA + head-consistency filter), not human
annotations.  Smoke output goes to datasets\\z8_real_birds_smoke so it never
overwrites the full manifest.
"""

from __future__ import annotations

import os
import sys

os.environ.setdefault("TORCH_HOME", os.path.join(os.environ.get("Z8_TRAIN_ROOT", "."), "cache", "torch"))
os.environ.setdefault("CUDA_CACHE_PATH", os.path.join(os.environ.get("Z8_TRAIN_ROOT", "."), "cache", "cuda"))
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"          # inherited by loader workers
sys.dont_write_bytecode = True

import argparse                                                  # noqa: E402
import io                                                        # noqa: E402
import json                                                      # noqa: E402
import math                                                      # noqa: E402
import re                                                        # noqa: E402
import struct                                                    # noqa: E402
from collections import defaultdict                              # noqa: E402
from pathlib import Path                                         # noqa: E402
from typing import Any, Dict, List, Optional, Tuple              # noqa: E402

import numpy as np                                               # noqa: E402
from PIL import Image, ImageOps                                  # noqa: E402

SOURCE_DIR = Path(os.environ.get("Z8_RAW_BIRDS_DIR", "datasets/raw_birds"))
WORKSPACE = Path(os.environ.get("Z8_TRAIN_ROOT", "."))
DATA_DIR = WORKSPACE / "datasets" / "z8_real_birds"
SMOKE_DATA_DIR = WORKSPACE / "datasets" / "z8_real_birds_smoke"
TEACHER_CKPT = WORKSPACE / "runs" / "bird_v2_teacher_best.pt"
OUT_W, OUT_H = 768, 512
EVAL_TARGET = 240
DIAG_SHOTS: Tuple[Tuple[str, str], ...] = (
    ("白鹇", "20260610_0182"), ("白喉红臀鹎", "20260703_0030"), ("斑头鸺鹠", "20260620_0010"),
    ("东方白鹳", "20260610_0199"), ("原鸽", "20260610_0172"), ("红头长尾山雀", "20260920_0074"),
    ("画眉", "20260610_0178"), ("鸿雁", "20260615_0023"), ("西伯利亚银鸥", "20260712_0236"),
    ("白额雁", "20260610_0181"), ("非洲鸵鸟", "20260610_0191"), ("翘鼻麻鸭", "20260610_0187"),
)
Key = Tuple[str, str]                                    # (species, lowercase stem)


# --------------------------------------------------------------------------
# manifest access (shared with the trainer and the evaluator)
# --------------------------------------------------------------------------
def load_manifest(path: Path) -> List[Dict[str, Any]]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    root = Path(path).parent
    for r in data["items"]:
        r["path"] = root / r["image"]
    return data["items"]


def record_arrays(r: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(kps (M,7,2), vis (M,7), boxes (M,4) xywh)`` in 768x512 pixels."""
    return (np.asarray(r["kps"], np.float64).reshape(-1, 7, 2),
            np.asarray(r["vis"], np.float64).reshape(-1, 7),
            np.asarray(r["boxes"], np.float64).reshape(-1, 4))


# --------------------------------------------------------------------------
# scanning and decoding
# --------------------------------------------------------------------------
def scan(root: Path) -> Dict[Key, Path]:
    """One file per (species, stem); JPEG preferred over NEF."""
    rank = {".jpg": 0, ".jpeg": 0, ".nef": 1}
    best: Dict[Key, Path] = {}
    for sp in sorted(p for p in root.iterdir() if p.is_dir()):
        for f in sorted(sp.rglob("*")):
            ext = f.suffix.lower()
            if ext not in rank or not f.is_file() or f.name.startswith("._"):
                continue
            key = (sp.name, f.stem.lower())
            if key not in best or rank[ext] < rank[best[key].suffix.lower()]:
                best[key] = f
    return best


def _jpeg_size(raw: bytes, start: int) -> Optional[Tuple[int, int]]:
    """``(w, h)`` of a baseline/progressive JPEG header at ``start`` (no full decode)."""
    i, n = start + 2, len(raw)
    while i + 9 < n and raw[i] == 0xFF:
        marker = raw[i + 1]
        if marker == 0xFF:
            i += 1
            continue
        if marker in (0xC0, 0xC1, 0xC2):
            h, w = struct.unpack_from(">HH", raw, i + 5)
            return w, h
        if marker in (0xC3, 0xD9, 0xDA):                 # lossless raw strip / end / scan
            return None
        length = struct.unpack_from(">H", raw, i + 2)[0]
        if length < 2:
            return None
        i += 2 + length
    return None


def _tiff_orientation(raw: bytes) -> int:
    """Orientation tag of IFD0 (NEF is TIFF); 1 if absent."""
    try:
        e = {b"II": "<", b"MM": ">"}[raw[:2]]
        off = struct.unpack_from(e + "I", raw, 4)[0]
        for k in range(struct.unpack_from(e + "H", raw, off)[0]):
            entry = off + 2 + 12 * k
            if struct.unpack_from(e + "H", raw, entry)[0] == 274:
                return struct.unpack_from(e + "H", raw, entry + 8)[0]
    except (KeyError, struct.error):
        pass
    return 1


def open_shot(path: Path) -> Image.Image:
    """Upright RGB image from a JPEG file or the best preview embedded in a NEF."""
    if path.suffix.lower() != ".nef":
        with Image.open(path) as im:
            im.draft("RGB", (OUT_W, OUT_H))
            return ImageOps.exif_transpose(im).convert("RGB")
    raw = path.read_bytes()
    found = []
    for m in re.finditer(rb"\xff\xd8\xff", raw):
        size = _jpeg_size(raw, m.start())
        if size and size[0] >= 640:
            found.append((size == (1620, 1080), size[0] * size[1], m.start()))
    for _, _, start in sorted(found, reverse=True):
        try:
            with Image.open(io.BytesIO(raw[start:])) as im:
                im.draft("RGB", (OUT_W, OUT_H))
                im.load()
                if im.getexif().get(274, 1) != 1:
                    return ImageOps.exif_transpose(im).convert("RGB")
                op = {3: Image.ROTATE_180, 6: Image.ROTATE_270,
                      8: Image.ROTATE_90}.get(_tiff_orientation(raw))
                out = im.convert("RGB")
                return out.transpose(op) if op is not None else out
        except OSError:
            continue
    raise OSError(f"no usable embedded JPEG in {path}")


def fit_canvas(im: Image.Image) -> Image.Image:
    """768x512 with aspect preserved (3:2 fills exactly; portrait is pillarboxed)."""
    s = min(OUT_W / im.width, OUT_H / im.height)
    w, h = max(1, round(im.width * s)), max(1, round(im.height * s))
    canvas = Image.new("RGB", (OUT_W, OUT_H), (114, 114, 114))
    canvas.paste(im.resize((w, h), Image.BILINEAR), ((OUT_W - w) // 2, (OUT_H - h) // 2))
    return canvas


# --------------------------------------------------------------------------
# split
# --------------------------------------------------------------------------
def split_keys(keys: List[Key], target: int = EVAL_TARGET) -> set:
    """Diagnostic shots + 1..3 evenly spaced shots per multi-shot species."""
    by_sp: Dict[str, List[str]] = defaultdict(list)
    for sp, stem in sorted(keys):
        by_sp[sp].append(stem)
    forced = {(sp, st.lower()) for sp, st in DIAG_SHOTS} & set(keys)
    have = {sp: sum(1 for k in forced if k[0] == sp) for sp in by_sp}
    quota = dict(have)
    # round 1 covers every species; rounds 2-3 go to the largest species first
    order = sorted(by_sp, key=lambda s: (-len(by_sp[s]), s))
    total = len(forced)
    for level in (1, 2, 3):
        for sp in order:
            cap = max(min(3, len(by_sp[sp]) - 1), have[sp])
            if quota[sp] >= level or quota[sp] >= cap:
                continue
            if level > 1 and total >= target:
                break
            quota[sp] += 1
            total += 1
    chosen = set(forced)
    for sp, stems in by_sp.items():
        rest = [s for s in stems if (sp, s) not in forced]
        k = min(quota[sp] - have[sp], len(rest))
        chosen.update((sp, rest[int((i + 0.5) * len(rest) / k)]) for i in range(k))
    return chosen


# --------------------------------------------------------------------------
# teacher labelling
# --------------------------------------------------------------------------
def tta_detect(teacher, images: List[np.ndarray], device) -> List[Dict[int, list]]:
    """Flip-TTA detections per image, ``{cls: [(score, cx, cy, w, h)]}`` in 384x256."""
    import torch
    import _common as C
    from train_people_skeleton_v2 import _fast_to_np2k_input
    spec = C.p2q.VARIANTS["bird_0x20"]
    views = []
    for a in images:
        views += [_fast_to_np2k_input(a), _fast_to_np2k_input(a[:, ::-1].copy())]
    with torch.no_grad():
        out = teacher(torch.from_numpy(np.stack(views)).to(device))
    h1 = out["head1"].float().cpu().numpy()
    h2 = out["head2"].float().cpu().numpy()
    swap = {0: 1, 1: 0, 4: 5, 5: 4}
    results = []
    for i in range(len(images)):
        a = C.decode_skeleton_boxes(h1[2 * i], h2[2 * i], spec, conf_thr=0.15, max_per_cls=16)
        raw_b = C.decode_skeleton_boxes(h1[2 * i + 1], h2[2 * i + 1], spec,
                                        conf_thr=0.15, max_per_cls=16)
        b = {swap.get(c, c): [(s, 384.0 - x, y, w, h) for s, x, y, w, h in v]
             for c, v in raw_b.items()}
        fused: Dict[int, list] = {}
        for c in range(8):
            free = list(b.get(c, []))
            merged = []
            for d in a.get(c, []):
                near = [e for e in free if math.hypot(d[1] - e[1], d[2] - e[2]) <= 14.0]
                if near:
                    e = min(near, key=lambda e: math.hypot(d[1] - e[1], d[2] - e[2]))
                    free.remove(e)
                    wsum = d[0] + e[0]
                    pos = [(d[0] * d[k] + e[0] * e[k]) / wsum for k in (1, 2, 3, 4)]
                    merged.append((0.5 * wsum, *pos))
                else:
                    merged.append((0.85 * d[0], *d[1:]))
            merged += [(0.85 * e[0], *e[1:]) for e in free]
            fused[c] = sorted(merged, reverse=True)
        results.append(fused)
    return results


def _inside(x: float, y: float, box, expand: float = 1.15) -> bool:
    _, cx, cy, w, h = box
    return abs(x - cx) <= 0.5 * expand * w and abs(y - cy) <= 0.5 * expand * h


def assemble(dets: Dict[int, list]) -> Dict[str, Any]:
    """Head-consistency filter and instance assembly; output in 768x512 pixels."""
    bodies = [d for d in dets[7] if d[0] >= 0.35]
    head = [d for c, t in ((2, 0.25), (3, 0.25)) for d in dets[c] if d[0] >= t]
    accepted: List[Tuple[int, tuple]] = []
    for c in range(7):
        for d in dets[c]:
            s, x, y = d[0], d[1], d[2]
            in_body = any(_inside(x, y, b) for b in bodies)
            if c < 2:
                ok = (s >= 0.36 and (in_body or not bodies)
                      and any(math.hypot(x - h[1], y - h[2]) <= 36.0 for h in head))
            else:
                thr = 0.30 if c < 4 else 0.28
                ok = (s >= thr and in_body) if bodies else s >= 0.45
            if ok:
                accepted.append((c, d))
    n = len(bodies) or (1 if accepted else 0)
    kps = np.zeros((n, 7, 2))
    vis = np.zeros((n, 7))
    boxes = np.zeros((n, 4))
    scores = np.zeros((n, 7))
    for i, (_, cx, cy, w, h) in enumerate(bodies):
        x1, y1 = max(0.0, cx - w / 2), max(0.0, cy - h / 2)
        x2, y2 = min(384.0, cx + w / 2), min(256.0, cy + h / 2)
        boxes[i] = (2 * x1, 2 * y1, 2 * (x2 - x1), 2 * (y2 - y1))
    for c, d in sorted(accepted, key=lambda t: -t[1][0]):
        s, x, y = d[0], d[1], d[2]
        owners = [i for i, b in enumerate(bodies) if _inside(x, y, b)] if bodies else [0]
        for i in sorted(owners, key=lambda i: bodies[i][3] * bodies[i][4] if bodies else 0):
            if vis[i, c] == 0:
                kps[i, c] = (min(max(2 * x, 0.0), 767.0), min(max(2 * y, 0.0), 511.0))
                vis[i, c], scores[i, c] = 1.0, s
                break
    # Possible heads the filter did not accept are "unknown", not background.
    ignore: List[List[float]] = []
    eyeless = [i for i in range(n) if not vis[i, :2].any()]
    if eyeless or not vis[:, :2].any():
        for c in (0, 1):
            for d in dets[c]:
                if d[0] >= 0.25 and (not vis[:, :2].any()
                                     or any(_inside(d[1], d[2], bodies[i]) for i in eyeless
                                            if bodies)):
                    ignore.append([2 * d[1], 2 * d[2]])
        ignore += [kps[i, j].tolist() for i in eyeless for j in (2, 3) if vis[i, j]]
    return {"kps": kps.tolist(), "vis": vis.tolist(), "boxes": boxes.tolist(),
            "scores": scores.round(4).tolist(), "ignore_eye_points": ignore,
            "labelled": bool(n)}


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------
def _sequence(stem: str) -> Optional[Tuple[str, int]]:
    m = re.search(r"^(.*?)(\d+)$", stem)
    return (m.group(1), int(m.group(2))) if m else None


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default=str(SOURCE_DIR))
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="0 = all (smoke defaults to 24)")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--burst-gap", type=int, default=0,
                    help="if > 0, drop train shots within this frame-number distance of an "
                         "eval shot of the same species")
    args = ap.parse_args(argv)

    out_dir = SMOKE_DATA_DIR if args.smoke else DATA_DIR
    img_dir = out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    shots = scan(Path(args.source))
    keys = sorted(shots)
    n_nef = sum(shots[k].suffix.lower() == ".nef" for k in keys)
    print(f"[scan] species={len({k[0] for k in keys})} unique={len(keys)} "
          f"jpg={len(keys) - n_nef} nef_only={n_nef}", flush=True)
    diag = {(sp, st.lower()) for sp, st in DIAG_SHOTS}
    missing = sorted(diag - set(keys))
    if missing:
        print(f"[warn] diagnostic shots not found: {missing}", flush=True)
        if not args.smoke and not args.limit:
            raise SystemExit("all 12 diagnostic shots are required")
    eval_keys = split_keys(keys)
    index = {k: i for i, k in enumerate(keys)}            # stable ids over the full set
    limit = args.limit or (24 if args.smoke else 0)
    if limit:
        keys = sorted(diag & set(keys)) + [k for k in keys if k not in diag]
        keys = keys[:limit]

    records: List[Dict[str, Any]] = []
    for n, key in enumerate(keys):
        safe = re.sub(r"[^0-9A-Za-z_\-]+", "_", key[1])
        dst = img_dir / f"{index[key]:04d}_{safe}.jpg"
        if args.overwrite or not dst.exists():
            try:
                canvas = fit_canvas(open_shot(shots[key]))
            except (OSError, ValueError) as exc:
                print(f"[skip] {shots[key]}: {exc}", flush=True)
                continue
            tmp = dst.with_suffix(".tmp")
            canvas.save(tmp, "JPEG", quality=92)
            os.replace(tmp, dst)
        records.append({"species": key[0], "stem": key[1], "source": str(shots[key]),
                        "image": f"images/{dst.name}", "diag": key in diag,
                        "split": "eval" if key in eval_keys else "train"})
        if n % 200 == 0:
            print(f"[images] {n + 1}/{len(keys)}", flush=True)

    if args.burst_gap > 0:
        ev = [(r["species"], _sequence(r["stem"])) for r in records if r["split"] == "eval"]
        for r in records:
            s = _sequence(r["stem"])
            if r["split"] == "train" and s and any(
                    sp == r["species"] and e and e[0] == s[0] and abs(e[1] - s[1]) <= args.burst_gap
                    for sp, e in ev):
                r["split"] = "excluded"

    import torch
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import repvgg_kd as R
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    teacher = R.FPNTeacherNet("bird_0x20", pretrained=False)
    R.load_model_ckpt(teacher, TEACHER_CKPT)
    teacher.to(device).eval()
    for i in range(0, len(records), args.batch_size):
        chunk = records[i:i + args.batch_size]
        images = []
        for r in chunk:
            with Image.open(out_dir / r["image"]) as im:
                images.append(np.asarray(im.convert("RGB").resize((384, 256), Image.BILINEAR),
                                         dtype=np.uint8))
        for r, dets in zip(chunk, tta_detect(teacher, images, device)):
            r.update(assemble(dets))

    train = {r["source"] for r in records if r["split"] == "train"}
    ev_set = {r["source"] for r in records if r["split"] == "eval"}
    assert not (train & ev_set), "train/eval path leakage"
    for name in ("train", "eval", "excluded"):
        rs = [r for r in records if r["split"] == name]
        eyes = sum(any(v[0] or v[1] for v in r["vis"]) for r in rs)
        print(f"[split] {name}: {len(rs)} labelled={sum(r['labelled'] for r in rs)} "
              f"with_eye={eyes}", flush=True)
    path = out_dir / "manifest.json"
    path.write_text(json.dumps({"version": 1, "image_size": [OUT_W, OUT_H],
                                "label_source": str(TEACHER_CKPT), "items": records},
                               ensure_ascii=False), encoding="utf-8")
    print(f"[done] {len(records)} records -> {path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
