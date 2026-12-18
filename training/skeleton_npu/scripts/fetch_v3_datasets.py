#!/usr/bin/env python3
"""Download & extract WiderFace, CrowdHuman, NABirds, YOLO11x-Pose, and ConvNeXt-Small to E:."""
import os
import sys
import tarfile
import time
import urllib.request
import zipfile
from pathlib import Path

os.environ.setdefault("TORCH_HOME", os.path.join(os.environ.get("Z8_TRAIN_ROOT", "."), "cache", "torch"))

ROOT = Path(os.environ.get("Z8_TRAIN_ROOT", "."))
DS = ROOT / "datasets"
CACHE_YOLO = ROOT / "cache" / "yolo"


def download(url: str, dst: Path) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    part = dst.with_suffix(dst.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=30) as r:
        total = int(r.headers.get("Content-Length") or 0)
    if dst.exists() and (total == 0 or dst.stat().st_size == total):
        print(f"[skip] {dst.name} ({dst.stat().st_size:,} B)", flush=True)
        return dst
    existing = part.stat().st_size if part.exists() else 0
    if total and existing > total:
        existing = 0
        part.unlink(missing_ok=True)
    headers = {"User-Agent": "Mozilla/5.0"}
    if existing > 0:
        headers["Range"] = f"bytes={existing}-"
    req = urllib.request.Request(url, headers=headers)
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=60) as r:
        mode = "ab" if (existing > 0 and r.status == 206) else "wb"
        got = existing if mode == "ab" else 0
        last_print = t0
        with open(part, mode) as f:
            while True:
                buf = r.read(1024 * 1024)
                if not buf:
                    break
                f.write(buf)
                got += len(buf)
                now = time.time()
                if now - last_print >= 5.0:
                    dt = max(now - t0, 1e-3)
                    spd = (got - (existing if mode == "ab" else 0)) / dt / 1e6
                    pct = (100.0 * got / total) if total else 0.0
                    print(f"  [{dst.name}] {got/1e6:.1f}/{total/1e6:.1f} MB ({pct:.1f}%) {spd:.1f} MB/s", flush=True)
                    last_print = now
    part.replace(dst)
    print(f"[ok] {dst.name} ({dst.stat().st_size/1e6:.1f} MB in {time.time()-t0:.1f}s)", flush=True)
    return dst


def extract_zip(zpath: Path, out_dir: Path, marker: Path, delete_after: bool = True) -> None:
    if marker.exists():
        print(f"[skip-extract] {marker}", flush=True)
        return
    print(f"[extract] {zpath.name} -> {out_dir}", flush=True)
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zpath, "r") as zf:
        zf.extractall(out_dir)
    marker.write_text("ok\n", encoding="utf-8")
    if delete_after and zpath.exists():
        zpath.unlink()
    print(f"[extracted] {zpath.name} in {time.time()-t0:.1f}s", flush=True)


def extract_tar(tpath: Path, out_dir: Path, marker: Path, delete_after: bool = True) -> None:
    if marker.exists():
        print(f"[skip-extract] {marker}", flush=True)
        return
    print(f"[extract] {tpath.name} -> {out_dir}", flush=True)
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tpath, "r:gz") as tf:
        tf.extractall(out_dir)
    marker.write_text("ok\n", encoding="utf-8")
    if delete_after and tpath.exists():
        tpath.unlink()
    print(f"[extracted] {tpath.name} in {time.time()-t0:.1f}s", flush=True)


def main() -> int:
    # 1. Pretrained giant teachers: YOLO11x-Pose + ConvNeXt-Small
    download(
        "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11x-pose.pt",
        CACHE_YOLO / "yolo11x-pose.pt",
    )
    import torchvision.models as tvm
    print("[torchvision] loading ConvNeXt-Small pretrained weights to E:...", flush=True)
    _ = tvm.convnext_small(weights=tvm.ConvNeXt_Small_Weights.DEFAULT)
    print("[ok] ConvNeXt-Small cached on E:", flush=True)

    # 2. WiderFace train + split annotations (~1.47 GB)
    wf = DS / "wider_face"
    wf_m1 = wf / ".split_done"
    if not wf_m1.exists():
        zp = download(
            "https://huggingface.co/datasets/CUHK-CSE/wider_face/resolve/main/data/wider_face_split.zip",
            wf / "wider_face_split.zip",
        )
        extract_zip(zp, wf, wf_m1, delete_after=True)
    wf_m2 = wf / ".train_done"
    if not wf_m2.exists():
        zp = download(
            "https://huggingface.co/datasets/CUHK-CSE/wider_face/resolve/main/data/WIDER_train.zip",
            wf / "WIDER_train.zip",
        )
        extract_zip(zp, wf, wf_m2, delete_after=True)

    # 3. CrowdHuman train01..03 + annotation_train.odgt (~8.5 GB)
    ch = DS / "crowdhuman"
    download(
        "https://huggingface.co/datasets/sshao0516/CrowdHuman/resolve/main/annotation_train.odgt",
        ch / "annotation_train.odgt",
    )
    download(
        "https://huggingface.co/datasets/sshao0516/CrowdHuman/resolve/main/annotation_val.odgt",
        ch / "annotation_val.odgt",
    )
    for part in ("01", "02", "03"):
        mk = ch / f".train{part}_done"
        if not mk.exists():
            zp = download(
                f"https://huggingface.co/datasets/sshao0516/CrowdHuman/resolve/main/CrowdHuman_train{part}.zip",
                ch / f"CrowdHuman_train{part}.zip",
            )
            extract_zip(zp, ch, mk, delete_after=True)

    # 4. NABirds (~9.88 GB tar.gz, 48,562 annotated wild birds)
    nb = DS / "nabirds"
    nb_m = nb / ".extract_done"
    if not nb_m.exists():
        tp = download(
            "https://huggingface.co/datasets/XiN0919/FGVC/resolve/main/nabirds.tar.gz",
            nb / "nabirds.tar.gz",
        )
        extract_tar(tp, nb, nb_m, delete_after=True)

    print("ALL_FETCH_DONE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
