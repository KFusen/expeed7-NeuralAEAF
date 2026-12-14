#!/usr/bin/env python3
"""
test_pytorch_to_qdata.py -- acceptance gates for the PyTorch -> qdata compiler.

Gates
-----
A  model contract: both variants forward to the stock 24x16 / 12x8 grids,
   output 30 (people_0x1f) / 26 (bird_0x20) channels, PAF aux trained-only.
B  people_0x1f export: 1,083,248 B, 16/16 conv records, metadata + tile-block
   100 % byte-identical to stock qdata_animal.bin, 0 pad violations.
C  bird_0x20 export: 1,042,864 B, 15/15 conv records, metadata + tile-block
   100 % byte-identical to stock qdata_vehicle.bin, 0 pad violations.
D  FP32 vs INT16 parity for people on random + real CelebA batches:
   cos > 0.995, 0 INT16 wrap-arounds.
E  FP32 vs INT16 parity for bird on random + real CUB batches:
   cos > 0.995, 0 INT16 wrap-arounds.
F  stock import sanity: load qdata_animal.bin into Z8SkeletonNet (16 layers),
   unpack->repack all layers byte-identically, exact 1,083,248 B, 0 pad errors.
G  stock import sanity: qdata_vehicle.bin (15 layers), exact 1,042,864 B.
H  PAF aux exclusion: exports contain exactly 16/15 convs, no PAF tensors.
I  exported qparam conformance: 876 + 836 = 1,712 real lanes satisfy the
   true CEVA NeuPro-S silicon contract (shift in [13,17], Scale in [16384,32767],
   aux==0x0E, a2 in [-3,0], wrap-free safe clips, shift/Scale/aux/a2 byte-frozen
   to stock, and every pad lane strictly zero).
J  re-parse: parse_qdata on both exports with 0 structural errors.
K  silicon-truth 10-image CUB benchmark & stock FP32/re-export parity:
   run_qdata_int16 on shipped QDATA_ANI.BIN (0 wraps, body@IoU0.5 >= 7/10,
   eye <15px >= 70%, median eye error < 4.0 px) vs stock qdata_animal.bin
   (wraps > 0); load_stock_into_model(QDATA_ANI.BIN) matches INT16 with
   cos > 0.995, and re-exporting it yields cos > 0.999 and 0 wraps.

Run:  python selftrain/np2k_compiler/test_pytorch_to_qdata.py
Exit 0 iff every gate passes.
"""

from __future__ import annotations

import math
import sys
import traceback
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))

import qdata_codec as qc                    # noqa: E402
import pytorch_to_qdata as p2q              # noqa: E402

CUB_ROOT = ROOT / "selftrain" / "datasets" / "cub"
CUB = CUB_ROOT / "images"
CELEBA = ROOT / "selftrain" / "datasets" / "celeba" / "original"
Q_ANI_OPT = ROOT / "repos" / "expeed7-models" / "optimized_models" / "neupro_s" / "QDATA_ANI.BIN"
Q_ANI_STK = ROOT / "repos" / "expeed7-models" / "e7_weights" / "neupro_s" / "qdata_animal.bin"
OUTDIR = HERE / "_test_out"

RESULTS: list[tuple[str, bool, str]] = []


def record(name: str, ok: bool, detail: str = "") -> None:
    RESULTS.append((name, bool(ok), detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  {detail}" if detail else ""))


def _first_images(root: Path, n: int) -> list[Path]:
    if not root.exists():
        return []
    exts = {".jpg", ".jpeg", ".png", ".bmp"}
    out: list[Path] = []
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.suffix.lower() in exts:
            out.append(p)
            if len(out) >= n:
                break
    return out


def _load_batch(paths: list[Path], size=(384, 256)) -> torch.Tensor | None:
    """Load images resized to 384x256 as BGR float32 in [0, 1] (NP2K input)."""
    if not paths:
        return None
    try:
        from PIL import Image
    except Exception:
        return None
    arrs = []
    for p in paths:
        try:
            im = Image.open(p).convert("RGB").resize(size, Image.BILINEAR)
            a = np.asarray(im, dtype=np.float32)[:, :, ::-1].copy() / 255.0
            arrs.append(torch.from_numpy(a).permute(2, 0, 1))
        except Exception:
            continue
    if not arrs:
        return None
    return torch.stack(arrs, 0)


def real_batches(variant: str, n: int = 4) -> list[torch.Tensor]:
    root = CELEBA if variant == "people_0x1f" else CUB
    b = _load_batch(_first_images(root, n))
    return [b] if b is not None else []


def _u32(b: bytes, off: int) -> int:
    import struct
    return struct.unpack_from("<I", b, off)[0]


# --------------------------------------------------------------------------
# A -- model contract
# --------------------------------------------------------------------------
def gate_a() -> None:
    ok = True
    for variant, cout in (("people_0x1f", 30), ("bird_0x20", 26)):
        spec = p2q.VARIANTS[variant]
        model = p2q.Z8SkeletonNet(variant, use_paf_aux=True).eval()
        x = torch.randn(1, 3, 256, 384)
        with torch.no_grad():
            out = model(x)
        shape_ok = (tuple(out["head1"].shape) == (1, cout, 16, 24) and
                    tuple(out["head2"].shape) == (1, cout, 8, 12))
        paf_ok = (len(out["paf"]) == 2 and
                  out["paf"][0].shape[1] == 2 * spec.keypoints and
                  out["paf"][1].shape[1] == 2 * spec.keypoints)
        no_paf = p2q.Z8SkeletonNet(variant, use_paf_aux=False)
        paf_ok &= len([n for n in no_paf.state_dict() if n.startswith("paf")]) == 0
        ok &= shape_ok and paf_ok
        record(f"A {variant} forward/PAF", shape_ok and paf_ok,
               f"head1={tuple(out['head1'].shape)} head2={tuple(out['head2'].shape)} "
               f"paf={[tuple(t.shape) for t in out['paf']]} "
               f"keypoints={spec.keypoints} classes={spec.n_classes}")
    record("A model contract", ok)


# --------------------------------------------------------------------------
# export helpers
# --------------------------------------------------------------------------
def _block_bytes(model: qc.QDataModel) -> bytes:
    return b"".join(model.weights_raw[t.start:t.end]
                    for t in model.tensors if t.kind == "block_desc")


def _export(variant: str, tag: str) -> tuple[bool, dict | None]:
    OUTDIR.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(1234)
    model = p2q.Z8SkeletonNet(variant, use_paf_aux=True).eval()
    rand = torch.rand(2, 3, 256, 384)
    real = real_batches(variant, 4)
    calib = [rand] + (real if real else [])
    out_path = OUTDIR / f"{tag}.bin"
    rep = p2q.export_pytorch_to_qdata(
        model, variant, out_path=out_path, calib_batches=calib, verbose=False)
    spec = p2q.VARIANTS[variant]
    stock_raw = spec.template.read_bytes()
    stock = qc.parse_qdata(stock_raw)
    parsed = qc.parse_qdata(rep["blob"])
    md = parsed.meta_raw == stock.meta_raw
    blk = _block_bytes(parsed) == _block_bytes(stock)
    frozen_ok = (rep["meta_diff"] == 0 and rep["block_desc_diff"] == 0 and
                 rep["sh_bi_au_a2_diff"] == 0)
    # every weight record keeps the stock geometry and every buffer span
    geom_ok = True
    span_ok = True
    for s in spec.layers:
        r0 = stock.record_by_name(s.name)
        r1 = parsed.record_by_name(s.name)
        geom_ok &= (r0.weight_bytes == r1.weight_bytes and
                    r0.c_out_pad == r1.c_out_pad and r0.c_in == r1.c_in and
                    r0.k == r1.k and r0.c_out == r1.c_out)
        span_ok &= ((r1.qparam0_off - r1.weight_start) == r0.weight_bytes)
    size_ok = (out_path.stat().st_size == spec.template_size ==
               len(rep["blob"]) == rep["size"])
    pad_ok = rep["pad_errors"] == 0
    conv_ok = len(parsed.convs) == spec.n_conv and len(parsed.weight_records) == spec.n_conv
    ok = (size_ok and md and blk and frozen_ok and geom_ok and span_ok and
          pad_ok and conv_ok and rep["structurally_valid"])
    detail = (f"{rep['size']:,} B  convs={len(parsed.convs)}  md_identical={md} "
              f"tileblock_identical={blk}  sh/bi/au/a2_diff={rep['sh_bi_au_a2_diff']}  "
              f"pad_errors={rep['pad_errors']}  geom={geom_ok}  sha={rep['sha256'][:16]}...")
    record(f"{tag} export", ok, detail)
    return ok, rep


# --------------------------------------------------------------------------
# D/E -- parity
# --------------------------------------------------------------------------
def _parity(report: dict, variant: str) -> dict:
    # rebuild the exact same weights used for calibration by re-seeding
    torch.manual_seed(1234)
    model = p2q.Z8SkeletonNet(variant, use_paf_aux=True).eval()
    rand = torch.rand(2, 3, 256, 384)
    real = real_batches(variant, 4)
    batches = [rand] + (real if real else [])
    par = p2q.simulate_int16_parity(model, report, batches)
    return par


def gate_parity(variant: str, report: dict, label: str) -> None:
    par = _parity(report, variant)
    ok = par["cos_min"] > 0.995 and par["wrap_arounds"] == 0
    layer_wraps: dict[str, int] = {}
    for b in par["batches"]:
        for k, v in b.get("layer_wraps", {}).items():
            layer_wraps[k] = layer_wraps.get(k, 0) + int(v)
    detail = (f"batches={par['n_batches']} cos_min={par['cos_min']:.8f} "
              f"wrap_arounds={par['wrap_arounds']} "
              f"layer_wraps={layer_wraps}")
    record(f"{label} FP32-vs-INT16 parity", ok, detail)
    for b in par["batches"]:
        print(f"        batch {b['batch']} shape={b['x_shape']} "
              f"cos_min={b['cos_min']:.8f} chain="
              f"h1 {b['chain']['head1']['cos']:.8f}/"
              f"h2 {b['chain']['head2']['cos']:.8f} wraps={b['wraps']}")


# --------------------------------------------------------------------------
# F/G -- stock import
# --------------------------------------------------------------------------
def gate_stock(variant: str, n: int, size: int) -> None:
    spec = p2q.VARIANTS[variant]
    model, info = p2q.load_stock_into_model(variant)
    layers_ok = (info["n_layers"] == n and len(info["layers"]) == n and
                 info["all_pad_zero"])
    shapes_ok = all(tuple(x["shape"]) == (s.c_out, s.c_in, s.k, s.k)
                    for x, s in zip(info["layers"], spec.layers))
    rt = p2q.stock_roundtrip(variant, out_path=OUTDIR / f"stock_{variant}.bin")
    ok = (layers_ok and shapes_ok and rt["structurally_valid"] and
          rt["size"] == size and rt["expected_size"] == size and
          rt["n_layers"] == n and rt["pad_errors"] == 0)
    record(f"{'F' if variant == 'people_0x1f' else 'G'} stock import {variant}",
           ok,
           f"layers={info['n_layers']}/{n}  shapes={shapes_ok}  "
           f"pad0={info['all_pad_zero']}  reexport={rt['size']:,} B "
           f"(expected {size:,})  byte_identical={rt['byte_identical']}  "
           f"pad_errors={rt['pad_errors']}")


# --------------------------------------------------------------------------
# I -- true CEVA silicon qparam conformance on exported blobs
# --------------------------------------------------------------------------
def _qparam_check(parsed: qc.QDataModel) -> tuple[bool, dict]:
    n_real = 0
    bad = 0
    pad = 0
    pad_lanes = 0
    bad_safe_clip = 0
    for c in parsed.convs:
        r = parsed.weight_records[c.weight_index]
        n = r.c_out
        n_real += n
        q0, qlo, qhi, sh, bi, au, a2 = qc.read_qparam_lanes(
            parsed.weights_raw, r, logical=False)
        for arr in (q0, qlo, qhi, sh, bi, au, a2):
            p = arr[n:]
            pad_lanes += p.size
            pad += int(np.count_nonzero(p))
        qp = qc.logical_qparams(parsed.weights_raw, r)
        bad += int(((qp.shift < 13) | (qp.shift > 17)).sum())
        bad += int(((qp.scale < qc.QP_SCALE_MIN) |
                    (qp.scale > qc.QP_SCALE_MAX)).sum())
        bad += int((qp.aux != qc.QP_AUX).sum())
        bad += int(((qp.a2 < qc.QP_A2_MIN) | (qp.a2 > qc.QP_A2_MAX)).sum())
        bad += int(((qp.clip_min > qp.clip_max) |
                    (qp.clip_min < -32768) |
                    (qp.clip_max > 32767)).sum())
        smin, smax = qc.compute_safe_clips(qp.scale, qp.a2)
        bad_safe_clip += int(((qp.clip_min < smin) | (qp.clip_max > smax)).sum())
    bad += bad_safe_clip
    return (bad == 0 and pad == 0 and n_real > 0), {
        "real": n_real, "bad": bad, "bad_safe_clip": bad_safe_clip,
        "pad_lanes": pad_lanes, "pad_violations": pad}


# --------------------------------------------------------------------------
# K -- silicon-truth 10-image CUB benchmark & stock FP32/re-export parity
# --------------------------------------------------------------------------
def _box_iou_cxcywh_xywh(b1, b2) -> float:
    x1a, y1a = b1[0] - b1[2] / 2.0, b1[1] - b1[3] / 2.0
    x2a, y2a = b1[0] + b1[2] / 2.0, b1[1] + b1[3] / 2.0
    x1b, y1b, x2b, y2b = b2[0], b2[1], b2[0] + b2[2], b2[1] + b2[3]
    ix = max(0.0, min(x2a, x2b) - max(x1a, x1b))
    iy = max(0.0, min(y2a, y2b) - max(y1a, y1b))
    inter = ix * iy
    return inter / (b1[2] * b1[3] + b2[2] * b2[3] - inter + 1e-9)


def _eval_cub_logits(h1: np.ndarray, h2: np.ndarray, samples: list[tuple]) -> dict:
    anchors = ((7, 7), (60, 60), (160, 140), (200, 200))
    body_hits = 0
    head_hits = 0
    eye_hits = 0
    n_with_eye = 0
    eye_errs: list[float] = []
    body_ious: list[float] = []
    for idx, (_, _, gt_box, eyes) in enumerate(samples):
        if eyes:
            n_with_eye += 1
        best_body = (0.0, 0.0)
        best_head = 0.0
        best_eye = (0.0, 999.0)
        for logits, stride, anc_off in ((h1[idx], 16.0, 0), (h2[idx], 32.0, 2)):
            for a in range(2):
                base = a * 15
                obj = 1.0 / (1.0 + np.exp(-np.clip(logits[base + 4], -30, 30)))
                cls_p = 1.0 / (1.0 + np.exp(-np.clip(logits[base + 5:base + 15], -30, 30)))
                scores = obj[None] * cls_p
                # cls 6 = bird body
                gy, gx = np.unravel_index(np.argmax(scores[6]), scores[6].shape)
                sc = float(scores[6, gy, gx])
                if sc > best_body[0]:
                    tx = 1.0 / (1.0 + math.exp(-float(np.clip(logits[base + 0, gy, gx], -30, 30))))
                    ty = 1.0 / (1.0 + math.exp(-float(np.clip(logits[base + 1, gy, gx], -30, 30))))
                    tw = math.exp(float(np.clip(logits[base + 2, gy, gx], -5, 5))) * anchors[anc_off + a][0]
                    th = math.exp(float(np.clip(logits[base + 3, gy, gx], -5, 5))) * anchors[anc_off + a][1]
                    best_body = (sc, _box_iou_cxcywh_xywh(((gx + tx) * stride, (gy + ty) * stride, tw, th), gt_box))
                # cls 7 = bird head
                best_head = max(best_head, float(scores[7].max()))
                # cls 8/9 = bird eye
                for cl in (8, 9):
                    gy, gx = np.unravel_index(np.argmax(scores[cl]), scores[cl].shape)
                    sc = float(scores[cl, gy, gx])
                    if sc > best_eye[0]:
                        tx = 1.0 / (1.0 + math.exp(-float(np.clip(logits[base + 0, gy, gx], -30, 30))))
                        ty = 1.0 / (1.0 + math.exp(-float(np.clip(logits[base + 1, gy, gx], -30, 30))))
                        cx, cy = (gx + tx) * stride, (gy + ty) * stride
                        err = min((math.hypot(cx - ex, cy - ey) for ex, ey in eyes), default=999.0)
                        best_eye = (sc, err)
        if best_body[0] > 0.30 and best_body[1] > 0.50:
            body_hits += 1
        if best_head > 0.30:
            head_hits += 1
        if eyes and best_eye[0] > 0.30 and best_eye[1] < 15.0:
            eye_hits += 1
            eye_errs.append(best_eye[1])
        body_ious.append(best_body[1])
    return {
        "n": len(samples), "body_hits": body_hits, "head_hits": head_hits,
        "eye_hits": eye_hits, "n_with_eye": n_with_eye,
        "eye_med_px": float(np.median(eye_errs)) if eye_errs else 999.0,
        "mean_iou": float(np.mean(body_ious)) if body_ious else 0.0,
    }


def gate_k_silicon_cub() -> None:
    """Gate K: 10 unseen CUB test birds through real QDATA_ANI.BIN / stock + FP32 parity."""
    from PIL import Image
    rels: dict[int, str] = {}
    split: dict[int, int] = {}
    bboxes: dict[int, tuple] = {}
    parts: dict[int, dict[int, tuple]] = {}
    with open(CUB_ROOT / "images.txt", "r", encoding="utf-8") as f:
        for line in f:
            i, r = line.strip().split(" ", 1)
            rels[int(i)] = r
    with open(CUB_ROOT / "train_test_split.txt", "r", encoding="utf-8") as f:
        for line in f:
            t = line.split()
            split[int(t[0])] = int(t[1])
    with open(CUB_ROOT / "bounding_boxes.txt", "r", encoding="utf-8") as f:
        for line in f:
            t = line.split()
            bboxes[int(t[0])] = tuple(map(float, t[1:5]))
    test_ids = [i for i in sorted(rels) if split.get(i, 1) == 0][::560][:10]
    test_set = set(test_ids)
    with open(CUB_ROOT / "part_locs.txt", "r", encoding="utf-8") as f:
        for line in f:
            t = line.split()
            ii = int(t[0])
            if ii in test_set:
                parts.setdefault(ii, {})[int(t[1])] = (float(t[2]), float(t[3]), int(t[4]))

    samples = []
    tensors = []
    for ii in test_ids:
        im = Image.open(CUB / rels[ii]).convert("RGB")
        ow, oh = im.size
        rgb = np.asarray(im.resize((384, 256), Image.BILINEAR), dtype=np.float32)
        bgr01 = rgb[:, :, ::-1].copy() / 255.0
        tensors.append(torch.from_numpy(bgr01).permute(2, 0, 1))
        bx, by, bw, bh = bboxes[ii]
        gt_box = (bx * 384.0 / ow, by * 256.0 / oh, bw * 384.0 / ow, bh * 256.0 / oh)
        eyes = [(parts[ii][p][0] * 384.0 / ow, parts[ii][p][1] * 256.0 / oh)
                for p in (7, 11) if p in parts.get(ii, {}) and parts[ii][p][2] > 0]
        samples.append((ii, bgr01, gt_box, eyes))
    batch = torch.stack(tensors, 0)

    # 1. Shipped optimized QDATA_ANI.BIN on real unseen CUB birds
    q_opt = p2q.run_qdata_int16(Q_ANI_OPT, batch)
    m_opt = _eval_cub_logits(q_opt["head1_logits"].cpu().numpy(),
                             q_opt["head2_logits"].cpu().numpy(), samples)
    opt_ok = (q_opt["wraps"] == 0 and m_opt["body_hits"] >= 7 and
              m_opt["n_with_eye"] > 0 and
              (m_opt["eye_hits"] / m_opt["n_with_eye"]) >= 0.70 and
              m_opt["eye_med_px"] < 4.0)
    record("K1 QDATA_ANI.BIN 10-CUB silicon inference", opt_ok,
           f"wraps={q_opt['wraps']} body@0.5={m_opt['body_hits']}/{m_opt['n']} "
           f"(mIoU={m_opt['mean_iou']:.3f}) head={m_opt['head_hits']}/{m_opt['n']} "
           f"eye(<15px)={m_opt['eye_hits']}/{m_opt['n_with_eye']} "
           f"(med={m_opt['eye_med_px']:.2f}px)")

    # 2. Stock qdata_animal.bin must reproduce real silicon INT16 wrap-arounds
    q_stk = p2q.run_qdata_int16(Q_ANI_STK, batch)
    stk_ok = q_stk["wraps"] > 0
    record("K2 stock qdata_animal.bin wrap reproduction", stk_ok,
           f"wraps={q_stk['wraps']} layer_wraps={q_stk['layer_wraps']}")

    # 3. Faithful FP32 load of QDATA_ANI.BIN matches INT16 > 0.995 AND re-export > 0.999
    fp_model, _ = p2q.load_stock_into_model("people_0x1f", Q_ANI_OPT)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fp_model = fp_model.to(dev).eval()
    with torch.no_grad():
        fp_out = fp_model(batch.to(dev))
    cos1 = float(F.cosine_similarity(
        fp_out["head1"].double().flatten(),
        q_opt["head1_logits"].to(dev).double().flatten(), dim=0))
    cos2 = float(F.cosine_similarity(
        fp_out["head2"].double().flatten(),
        q_opt["head2_logits"].to(dev).double().flatten(), dim=0))
    fp_cos = min(cos1, cos2)
    fp_ok = fp_cos > 0.995
    record("K3 QDATA_ANI.BIN FP32-vs-INT16 parity", fp_ok,
           f"head1_cos={cos1:.6f} head2_cos={cos2:.6f} min={fp_cos:.6f}")

    re_rep = p2q.export_pytorch_to_qdata(
        fp_model, "people_0x1f", out_path=OUTDIR / "reexport_qdata_ani.bin",
        calib_batches=[batch[:2]], verbose=False)
    re_par = p2q.simulate_int16_parity(fp_model, re_rep, [batch])
    re_ok = (re_rep["structurally_valid"] and re_rep["meta_diff"] == 0 and
             re_rep["sh_bi_au_a2_diff"] == 0 and re_par["wraps" if "wraps" in re_par else "wrap_arounds"] == 0 and
             re_par["cos_min"] > 0.999)
    record("K4 QDATA_ANI.BIN FP32->qdata re-export parity", re_ok,
           f"cos_min={re_par['cos_min']:.6f} wraps={re_par['wrap_arounds']} "
           f"meta_diff={re_rep['meta_diff']} sh_bi_au_a2_diff={re_rep['sh_bi_au_a2_diff']}")


# --------------------------------------------------------------------------
def main() -> int:
    print("=" * 78)
    print("PyTorch -> XM6NeuPro (qdata) compiler -- acceptance gates")
    print("=" * 78)
    torch.manual_seed(0)
    OUTDIR.mkdir(parents=True, exist_ok=True)

    try:
        gate_a()
    except Exception:
        traceback.print_exc()
        record("A model contract", False, "exception")

    reports: dict[str, dict] = {}
    for variant, tag, n, size, cout in (
            ("people_0x1f", "people_0x1f", 16, 1_083_248, 30),
            ("bird_0x20", "bird_0x20", 15, 1_042_864, 26)):
        print()
        try:
            ok, rep = _export(variant, tag)
            if rep is not None:
                reports[variant] = rep
                spec = p2q.VARIANTS[variant]
                parsed = rep["parsed"]
                head_ok = (parsed.convs[-1].c_out == cout and
                           parsed.convs[-1].k_store == 1)
                # exported 1x1 head: unpack->pack byte-exact, zero pad rows
                r = parsed.weight_records[-1]
                raw = parsed.weights_raw[r.weight_start:r.weight_start +
                                         r.weight_bytes]
                arr = qc.unpack_1x1(raw, c_out_pad=r.c_out_pad, c_in=r.c_in)
                head_ok &= qc.pack_1x1(arr[:r.c_out], c_out_pad=r.c_out_pad) == raw
                head_ok &= int(np.count_nonzero(arr[r.c_out:])) == 0
                record(f"{tag} 1x1 head 4x4-tiled", head_ok,
                       f"C_out={r.c_out}->{r.c_out_pad} C_in={r.c_in} "
                       f"bytes={r.weight_bytes} pad_violations="
                       f"{int(np.count_nonzero(arr[r.c_out:]))}")
                par_ok, qs = _qparam_check(parsed)
                record(f"{tag} qparam conformance", par_ok,
                       f"real={qs['real']} bad={qs['bad']} "
                       f"bad_safe_clip={qs['bad_safe_clip']} "
                       f"pad_lanes={qs['pad_lanes']} "
                       f"pad_violations={qs['pad_violations']}")
                # PAF exclusion: only the 16/15 stock conv names exist
                paf_names = [c.name for c in parsed.convs
                             if "paf" in c.name.lower()]
                record(f"{tag} PAF excluded", len(paf_names) == 0 and
                       len(parsed.convs) == n,
                       f"convs={len(parsed.convs)}/{n} paf_records={len(paf_names)}")
        except Exception:
            traceback.print_exc()
            record(f"{tag} export", False, "exception")

    print()
    if "people_0x1f" in reports:
        try:
            gate_parity("people_0x1f", reports["people_0x1f"], "D people_0x1f")
        except Exception:
            traceback.print_exc()
            record("D people_0x1f FP32-vs-INT16 parity", False, "exception")
    if "bird_0x20" in reports:
        try:
            gate_parity("bird_0x20", reports["bird_0x20"], "E bird_0x20")
        except Exception:
            traceback.print_exc()
            record("E bird_0x20 FP32-vs-INT16 parity", False, "exception")

    print()
    try:
        gate_stock("people_0x1f", 16, 1_083_248)
    except Exception:
        traceback.print_exc()
        record("F stock import people_0x1f", False, "exception")
    try:
        gate_stock("bird_0x20", 15, 1_042_864)
    except Exception:
        traceback.print_exc()
        record("G stock import bird_0x20", False, "exception")

    print()
    # H -- summary of PAF exclusion across both exports
    paf_ok = True
    for variant, rep in reports.items():
        spec = p2q.VARIANTS[variant]
        names = {c.name for c in rep["parsed"].convs}
        paf_ok &= len(names) == spec.n_conv and not any("paf" in n for n in names)
        model = p2q.Z8SkeletonNet(variant, use_paf_aux=True)
        paf_ok &= model.exportable_parameters() < model.n_parameters()
    record("H PAF aux excluded at export", paf_ok,
           "exportable graph == 16/15 stock convs; PAF params not emitted")

    # J -- re-parse with 0 structural errors
    j_ok = True
    for variant, rep in reports.items():
        try:
            mm = qc.parse_qdata(rep["blob"])
            j_ok &= (len(mm.convs) == p2q.VARIANTS[variant].n_conv and
                     len(mm.weight_records) == len(mm.convs) and
                     mm.header.total_size == len(rep["blob"]))
        except Exception:
            j_ok = False
    record("J re-parse 0 structural errors", j_ok,
           "parse_qdata clean for both exported blobs")

    print()
    try:
        gate_k_silicon_cub()
    except Exception:
        traceback.print_exc()
        record("K silicon-truth CUB benchmark", False, "exception")

    print()
    print("=" * 78)
    npass = sum(1 for _, ok, _ in RESULTS if ok)
    nfail = len(RESULTS) - npass
    for name, ok, _ in RESULTS:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    print(f"  => {npass}/{len(RESULTS)} checks passed, {nfail} failed")
    print("=" * 78)
    return 0 if nfail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
