#!/usr/bin/env python3
"""
test_qdata_roundtrip.py -- acceptance gates for qdata_codec.py

Gate 1  serialize(parse(stock_vehicle))   == stock_vehicle   (0 B diff, same SHA-256)
Gate 2  serialize(parse(stock_animal))    == stock_animal    (0 B diff, same SHA-256)
Gate 3  0-byte round-trip on QDATA_VEH.BIN and QDATA_ANI.BIN
Gate 4  100% of changed bytes between stock and QDATA_VEH/ANI fall inside
        *named per-layer* tensors; every conv in both models is individually
        mapped with exact (weight_off, weight_bytes, C_in, C_out, k_store,
        qparam0/1, shift, bias, aux, aux2, block); 0 unparsed tail bytes;
        the 4x4-stored layers satisfy the proven 7-zero stencil for 100% of
        kernels across all four blobs.
Gate 5  Synthesize a 96x64 9-keypoint People Skeleton blob and a 64x64
        7-keypoint Bird Skeleton blob, plus a 16-conv / 3-section deep stack;
        re-parse, 0-byte round-trip, and full structural / offset / size
        self-consistency (multi-section weights, C-tiled storage, 4x4 stencil).
Gate 6  1x1 heads: 8/8 stock+optimized heads (VEH layer13/19, ANI layer13/20)
        are byte-exact under ``unpack_1x1 -> pack_1x1`` (exact 4x4 tiling
        ``(O//4, I//4, 4, 4)``) with 0 non-zero pad lanes, and stock-vs-opt
        weight diffs align cleanly with logical output channels.
Gate 7  True CEVA silicon qparam contract: all 3,424 real channels across all
        four blobs satisfy ``shift in [13, 17]``, ``Scale in [16384, 32767]``,
        ``aux == 0x0E``, ``a2 in [-3, 0]``, ``clip_min <= clip_max``, 0 pad
        lane violations, exact ``s_out == s_acc * 2^(shift+14+a2) / Scale``
        (< 5e-5 relative error) on all 480 head/route channels, and
        ``compute_safe_clips`` produces 0 signed int16 wraps across all ranges.
Gate 8  Tile-block contract: for all 62 conv records,
        ``block+0x10 == C_in*C_out*k_store^2`` and ``block+0x14 == 4*C_out``.

Run:  python selftrain/np2k_compiler/test_qdata_roundtrip.py
Exit code 0 iff every gate passes.
"""

from __future__ import annotations

import hashlib
import struct
import sys
import traceback
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]                       # .../z8-311-expeed7-models
sys.path.insert(0, str(HERE))

import qdata_codec as qc                    # noqa: E402

E7 = ROOT / "repos" / "expeed7-models" / "e7_weights" / "neupro_s"
OPT = ROOT / "repos" / "expeed7-models" / "optimized_models" / "neupro_s"
CACHE = ROOT / "selftrain" / "z8_probe" / ".re_cache" / "main-stock.bin"

STOCK_VEH = E7 / "qdata_vehicle.bin"
STOCK_ANI = E7 / "qdata_animal.bin"
Q_VEH = OPT / "QDATA_VEH.BIN"
Q_ANI = OPT / "QDATA_ANI.BIN"

RESULTS: list[tuple[str, bool, str]] = []


def record(name: str, ok: bool, detail: str = "") -> None:
    RESULTS.append((name, ok, detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  {detail}" if detail else ""))


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def diff_offsets(a: bytes, b: bytes) -> np.ndarray:
    if len(a) != len(b):
        n = min(len(a), len(b))
        base = np.nonzero(np.frombuffer(a[:n], np.uint8) !=
                          np.frombuffer(b[:n], np.uint8))[0]
        extra = np.arange(n, max(len(a), len(b)), dtype=np.int64)
        return np.unique(np.concatenate([base, extra]))
    return np.nonzero(np.frombuffer(a, np.uint8) !=
                      np.frombuffer(b, np.uint8))[0]


# --------------------------------------------------------------------------
# structural helpers
# --------------------------------------------------------------------------
def _check_tiling(model: qc.QDataModel) -> tuple[bool, str]:
    ts = model.tensors
    if not ts:
        return False, "no tensors"
    if ts[0].start != 0:
        return False, f"first tensor starts at 0x{ts[0].start:X}"
    prev = 0
    for t in ts:
        if t.start != prev:
            return False, f"gap/overlap at 0x{t.start:X} (prev 0x{prev:X})"
        if t.end <= t.start:
            return False, f"empty tensor {t.kind}"
        prev = t.end
    if prev != len(model.weights_raw):
        return False, f"tiling ends at 0x{prev:X} != weights_size 0x{len(model.weights_raw):X}"
    return True, ""


def _check_conv_geometry(model: qc.QDataModel) -> tuple[bool, list[str]]:
    msgs: list[str] = []
    ok = True
    if len(model.weight_records) != len(model.convs):
        return False, [f"records {len(model.weight_records)} != convs {len(model.convs)}"]
    for i, r in enumerate(model.weight_records):
        c = model.convs[i]
        if not r.exact:
            ok = False
            msgs.append(f"{c.name}: span not exact")
        expect = 2 * r.c_in * r.c_out_pad * r.k * r.k
        if r.weight_bytes != expect:
            ok = False
            msgs.append(f"{c.name}: bytes {r.weight_bytes} != {expect}")
        if r.k_sem not in (1, 3):
            ok = False
            msgs.append(f"{c.name}: bad k_sem {r.k_sem}")
        if r.k not in (1, 3, 4):
            ok = False
            msgs.append(f"{c.name}: bad k_store {r.k}")
        if r.k == 4 and r.k_sem != 3:
            ok = False
            msgs.append(f"{c.name}: 4x4 storage but k_sem != 3")
        if c.c_out_pad != r.c_out_pad or c.c_in != r.c_in:
            ok = False
            msgs.append(f"{c.name}: descriptor/record geometry mismatch")
        # buffer order must be strictly increasing and inside the payload
        offs = [r.weight_start, r.qparam0_off, r.qparam1_off, r.shift_off,
                r.bias_off, r.aux_off, r.aux2_off, r.end]
        if any(b <= a for a, b in zip(offs, offs[1:])):
            ok = False
            msgs.append(f"{c.name}: non-monotonic buffer offsets {offs}")
        if not (r.block_off == 0 or r.block_off >= r.end):
            ok = False
            msgs.append(f"{c.name}: block_off inside buffers")
        msgs.append(f"{c.name}: C_out={r.c_out}(pad {r.c_out_pad}) C_in={r.c_in} "
                    f"k_sem={r.k_sem} k_store={r.k} bytes={r.weight_bytes} EXACT")
    return ok, msgs


def _check_layout_roundtrip(model: qc.QDataModel, tag: str) -> tuple[bool, str]:
    """Operational proof of the silicon-verified weight tilings: unpack the 9
    real cells of every 3x3/4x4 tensor into a logical (C_out,C_in,3,3) array
    (including layer6-conv 8x4 tiling and EO_LAYERS dual-cluster interleave),
    pack it back, and require the raw span to match byte-for-byte.  1x1 heads
    are independently verified in Gate 6."""
    n = 0
    bad = []
    for c in model.convs:
        if c.k_store not in (3, 4):
            continue
        r = model.weight_records[c.weight_index]
        a = qc.unpack_conv_weights(r, model.weights_raw)
        b = qc.pack_conv_weights(a[:r.c_out], r.c_out, r.c_in, r.k,
                                 name=c.name)
        raw = model.weights_raw[r.weight_start:r.weight_start + r.weight_bytes]
        n += 1
        if b != raw:
            bad.append(c.name)
    ok = not bad and n > 0
    return ok, (f"{tag}: {n} 3x3/4x4 tensors pack/unpack byte-exact"
                + (f"; FAIL {bad[:4]}" if bad else ""))


def _check_stencil(model: qc.QDataModel, tag: str) -> tuple[bool, str]:
    """Prove the 4x4 storage contract: for every 4x4 layer and every (o,i),
    the 7 PAD_4x4 cells are structurally zero.  Report how many of the 9
    STENCIL cells are zero-valued real weights (quantization zeros)."""
    w = model.weights_raw
    total_kernels = 0
    real_zeros = 0
    bad = 0
    for c in model.convs:
        if c.k_store != 4:
            continue
        r = model.weight_records[c.weight_index]
        raw = np.frombuffer(w, dtype="<i2", count=r.weight_bytes // 2,
                            offset=r.weight_start)
        for o in range(r.c_out):
            for i in range(r.c_in):
                total_kernels += 1
                pad = [raw[qc._tiled_index(o, i, k // 4, k % 4, r.c_in, 4)]
                       for k in qc.PAD_4x4]
                if any(v != 0 for v in pad):
                    bad += 1
                for k in qc.STENCIL_4x4:
                    idx = qc._tiled_index(o, i, k // 4, k % 4, r.c_in, 4)
                    if raw[idx] == 0:
                        real_zeros += 1
    ok = bad == 0 and total_kernels > 0
    return ok, (f"{tag}: {total_kernels} 4x4 kernels, pad violations={bad}, "
                f"real-weight zeros={real_zeros}")


# --------------------------------------------------------------------------
# Gate 1 / Gate 2
# --------------------------------------------------------------------------
def gate12() -> None:
    for label, path in (("Gate 1 stock vehicle", STOCK_VEH),
                        ("Gate 2 stock animal", STOCK_ANI)):
        raw = path.read_bytes()
        model = qc.parse_qdata(raw)
        out = qc.serialize_qdata(model)
        n = len(diff_offsets(raw, out))
        ok = (out == raw) and n == 0 and sha(out) == sha(raw)
        record(label, ok, f"{len(raw):,} B  diff={n}  sha256={sha(out)}")
        if not ok:
            return
        assert model.header.meta_size + model.header.weights_size + 0x40 == len(raw)
        assert b"".join(
            (s.data if s.kind == "raw" else
             struct.pack("<I", len(s.text) + 1) + s.text.encode() + b"\x00")
            for s in model.segments) == model.meta_raw
        ok_t, msg = _check_tiling(model)
        record(f"{label} total tiling", ok_t, msg or "0 unparsed weight bytes")
        ok_g, msgs = _check_conv_geometry(model)
        record(f"{label} full-layer mapping", ok_g, f"{len(model.convs)} convs; "
               + "; ".join(msgs[:2]) + (" ..." if len(msgs) > 2 else ""))


# --------------------------------------------------------------------------
# Gate 3
# --------------------------------------------------------------------------
def gate3() -> None:
    ok_all = True
    for label, path in (("QDATA_VEH.BIN", Q_VEH), ("QDATA_ANI.BIN", Q_ANI)):
        raw = path.read_bytes()
        model = qc.parse_qdata(raw)
        out = qc.serialize_qdata(model)
        n = len(diff_offsets(raw, out))
        ok = out == raw and n == 0 and sha(out) == sha(raw)
        ok_all &= ok
        record(f"Gate 3 {label}", ok,
               f"{len(raw):,} B  diff={n}  sha256={sha(out)}")
        ok_t, msg = _check_tiling(model)
        ok_all &= ok_t
        record(f"Gate 3 {label} total tiling", ok_t, msg or "0 unparsed weight bytes")
    record("Gate 3 combined", ok_all)


# --------------------------------------------------------------------------
# Gate 4
# --------------------------------------------------------------------------
def gate4() -> None:
    ok_all = True
    for label, stock_path, opt_path in (
            ("VEH", STOCK_VEH, Q_VEH), ("ANI", STOCK_ANI, Q_ANI)):
        stock = stock_path.read_bytes()
        opt = opt_path.read_bytes()
        model = qc.parse_qdata(stock)
        model_opt = qc.parse_qdata(opt)
        if (model.header.meta_size != model_opt.header.meta_size or
                model.header.weights_size != model_opt.header.weights_size):
            record(f"Gate 4 {label} layout identity", False, "header mismatch")
            ok_all = False
            continue

        diffs = diff_offsets(stock, opt)
        wbase = 0x40 + model.header.meta_size
        rel = diffs.astype(np.int64) - wbase
        in_weights = (rel >= 0) & (rel < model.header.weights_size)
        outside_payload = diffs[~in_weights]

        # tensor membership + named-layer attribution
        starts = np.array([t.start for t in model.tensors], dtype=np.int64)
        ends = np.array([t.end for t in model.tensors], dtype=np.int64)
        idx = np.searchsorted(starts, rel, side="right") - 1
        valid = (idx >= 0) & (rel < ends[np.clip(idx, 0, len(ends) - 1)])
        inside = valid & in_weights
        n_inside = int(inside.sum())
        n_out = int((~inside).sum())
        named = np.array([(t.layer is not None) for t in model.tensors])
        named_hits = int((inside & named[np.clip(idx, 0, len(idx) - 1)]).sum())
        conv_mask = np.array([t.kind == "conv_weight" for t in model.tensors])
        conv_hits = int((inside & conv_mask[np.clip(idx, 0, len(idx) - 1)]).sum())

        # per-layer changed-byte attribution
        per_layer: dict[str, int] = defaultdict(int)
        for j in np.nonzero(inside)[0]:
            t = model.tensors[int(idx[j])]
            if t.layer:
                per_layer[t.layer] += 1
        unattributed = sorted(model.conv_by_name(n).name for n in per_layer
                              if model.conv_by_name(n) is None)

        coverage = (n_inside == len(diffs)) and (named_hits == len(diffs))
        ok = coverage and len(outside_payload) == 0 and not unattributed
        ok_all &= ok
        record(f"Gate 4 {label} tensor coverage", coverage,
               f"changed={len(diffs):,} inside_parsed={n_inside:,} "
               f"named_layer={named_hits:,} outside={n_out} "
               f"(in conv weights={conv_hits:,})")
        record(f"Gate 4 {label} per-layer attribution",
               not unattributed and len(per_layer) == len(model.convs),
               f"{len(per_layer)}/{len(model.convs)} convs touched; "
               f"min={min(per_layer.values()) if per_layer else 0} "
               f"max={max(per_layer.values()) if per_layer else 0}")
        if not coverage:
            print(f"      {label}: first outside rel="
                  f"{rel[~in_weights][:8] if len(outside_payload) else 'none'}")
        for nm in sorted(per_layer):
            print(f"        {nm:<16s} {per_layer[nm]:8,d} changed bytes")

        exact_ok, msgs = _check_conv_geometry(model)
        record(f"Gate 4 {label} exact element counts", exact_ok,
               "; ".join(msgs[:3]) + (" ..." if len(msgs) > 3 else ""))
        if not exact_ok:
            for m in msgs:
                print("      ", m)
        ok_t, msg = _check_tiling(model)
        record(f"Gate 4 {label} 0 unparsed tail", ok_t, msg or
               f"all {model.header.weights_size:,} weight bytes tiled")
        ok_all &= ok_t
    # 4x4 stencil proof on all four blobs (2 stock + 2 optimized)
    for tag, path in (("veh-stock", STOCK_VEH), ("veh-opt", Q_VEH),
                      ("ani-stock", STOCK_ANI), ("ani-opt", Q_ANI)):
        mm = qc.parse_qdata(path.read_bytes())
        st_ok, st_msg = _check_stencil(mm, tag)
        record(f"Gate 4 {tag} 4x4 stencil proof", st_ok, st_msg)
        ok_all &= st_ok
        lr_ok, lr_msg = _check_layout_roundtrip(mm, tag)
        record(f"Gate 4 {tag} layout pack/unpack", lr_ok, lr_msg)
        ok_all &= lr_ok
    record("Gate 4 combined", ok_all)


# --------------------------------------------------------------------------
# Gate 5
# --------------------------------------------------------------------------
def _structural_check(blob: bytes, W: int, H: int, C: int) -> tuple[bool, str]:
    m = qc.parse_qdata(blob)
    msgs: list[str] = []
    ok = True

    def chk(cond: bool, what: str) -> None:
        nonlocal ok
        if not cond:
            ok = False
            msgs.append("FAIL:" + what)

    chk(m.header.meta_size + m.header.weights_size + 0x40 == len(blob), "total size")
    chk(m.input_desc is not None and m.input_desc.width == W and
        m.input_desc.height == H, f"input {W}x{H}")
    chk(len(m.convs) >= 2, "conv count")
    chk(m.convs[-1].c_out == C, f"output channels == {C}")
    chk(all(c.scale_count == c.c_out for c in hd_convs(m)), "scale_count==C_out")
    chk(all(len(c.scale) == c.scale_count for c in m.convs), "scale arrays present")
    chk(all(np.isfinite(c.scale).all() and (np.array(c.scale) > 0).all()
            for c in m.convs), "scales finite > 0")
    # section/tiling
    chk(len(m.sections) >= 1, "mini-sections discovered")
    ok_t, msg = _check_tiling(m)
    chk(ok_t, msg)
    ok_g, gmsgs = _check_conv_geometry(m)
    chk(ok_g, gmsgs[0] if gmsgs else "geometry")
    # directory offsets point inside payload
    for r in m.weight_records:
        chk(0 <= r.weight_start < len(m.weights_raw), "w_off in payload")
        chk(r.weight_start + r.weight_bytes <= len(m.weights_raw), "w_off+len")
    # 0-byte round trip
    chk(qc.serialize_qdata(m) == blob, "0-byte round-trip")
    chk(sha(qc.serialize_qdata(m)) == sha(blob), "sha equal")
    # builder marker
    chk(m.builder, "builder marker XSK1")
    # 4x4 stencil (if any 4x4 layer)
    st_ok, _ = _check_stencil(m, "built")
    chk(st_ok, "4x4 stencil")
    # C-tiled layout round-trip for every 3x3/4x4 tensor
    lr_ok, lr_msg = _check_layout_roundtrip(m, "built")
    chk(lr_ok, lr_msg)
    detail = (f"{len(blob):,} B  convs={len(m.convs)}  "
              f"C={[c.c_out for c in m.convs]}  sections={len(m.sections)}  "
              f"sha256={sha(blob)[:16]}...")
    if not ok:
        detail += "  " + "; ".join(msgs[:6])
    return ok, detail


def hd_convs(m: qc.QDataModel):
    """Regular-layout convs (the builder emits the count word for all)."""
    return [c for c in m.convs if c.layout == "regular"]


def _skeleton_stack(c_in: int, c_out: int) -> list:
    """Explicit skeleton stack exercising all three proven storage forms:
    layer1 = stride-2 3x3 (4x4 phase storage), layer2/3 = dense 3x3,
    head = 1x1 (align4 channel tile)."""
    B = qc._BLayer
    return [
        B("layer1-bn", "bn", c_in, 16), B("layer1-scale", "scale", 16, 16),
        B("layer1-act", "act", 16, 16),
        B("layer1-conv", "conv", c_in, 16, 3, 2, 1, 4),
        B("layer2-bn", "bn", 16, 32), B("layer2-scale", "scale", 32, 32),
        B("layer2-act", "act", 32, 32),
        B("layer2-conv", "conv", 16, 32, 3, 1, 1, 3),
        B("layer3-bn", "bn", 32, 64), B("layer3-scale", "scale", 64, 64),
        B("layer3-act", "act", 64, 64),
        B("layer3-conv", "conv", 32, 64, 3, 1, 1, 3),
        B("layer4-bn", "bn", 64, c_out), B("layer4-scale", "scale", c_out, c_out),
        B("layer4-act", "act", c_out, c_out),
        B("layer4-conv", "conv", 64, c_out, 1, 1, 0, 1),
    ]


def _deep_stack() -> list:
    """16-conv / 3-section stack that mirrors the stock backbone shapes
    (stride-2 4x4 stems, dense body, two 1x1 heads, route at layer14)."""
    B = qc._BLayer
    spec = [(3, 16, 4, 2), (16, 16, 4, 2), (16, 16, 3, 1), (16, 32, 4, 2),
            (32, 32, 3, 1), (32, 32, 3, 1), (32, 64, 3, 1), (64, 64, 3, 1),
            (64, 64, 3, 1), (64, 128, 3, 1), (128, 128, 3, 1), (128, 30, 1, 1),
            (64, 64, 3, 1), (64, 64, 3, 1), (64, 96, 3, 1), (96, 30, 1, 1)]
    st = []
    for i, (ci, co, k, s) in enumerate(spec, 1):
        ks = 4 if s == 2 else (1 if k == 1 else 3)
        st += [B(f"layer{i}-bn", "bn", ci, co),
               B(f"layer{i}-scale", "scale", co, co),
               B(f"layer{i}-act", "act", co, co),
               B(f"layer{i}-conv", "conv", ci, co, k, s, 1, ks)]
    return st


def gate5() -> None:
    specs = [
        ("People 96x64 9ch", 96, 64, 9, _skeleton_stack(3, 9)),
        ("Bird 64x64 7ch", 64, 64, 7, _skeleton_stack(3, 7)),
        ("Deep 16-conv 3-section", 384, 256, 30, _deep_stack()),
    ]
    ok_all = True
    for label, W, H, C, stack in specs:
        try:
            blob = qc.build_custom_qdata(W, H, C, stack=stack,
                                         name=f"XSkeleton{label.split()[0]}",
                                         seed=0xC0DE + C)
            ok, detail = _structural_check(blob, W, H, C)
            ok_all &= ok
            record(f"Gate 5 {label}", ok, detail)
            if ok:
                m = qc.parse_qdata(blob)
                print(f"      conv layers: "
                      f"{[(g.name, g.out_shape) for g in m.layers if g.kind == 'conv']}")
                print(f"      sections   : "
                      f"{[(s.name, len([r for r in s.records if r.weight_bytes > 0])) for s in m.sections]}")
        except Exception as exc:  # noqa: BLE001
            ok_all = False
            record(f"Gate 5 {label}", False, f"{type(exc).__name__}: {exc}")
            traceback.print_exc()
    record("Gate 5 combined", ok_all)


# --------------------------------------------------------------------------
# Gate 6 / 7 / 8 -- proven fixed-point formulas
# --------------------------------------------------------------------------
BLOBS = (("veh-stock", STOCK_VEH), ("ani-stock", STOCK_ANI),
         ("veh-opt", Q_VEH), ("ani-opt", Q_ANI))


def _qparam_lanes(model: qc.QDataModel, r: qc.WeightRecord):
    """Slice the six qparam lane arrays with their *stored* (padded) sizes."""
    w = model.weights_raw
    q0 = np.frombuffer(w, dtype="<i4", count=(r.qparam1_off - r.qparam0_off) // 4,
                       offset=r.qparam0_off)
    q1 = np.frombuffer(w, dtype="<u4", count=(r.shift_off - r.qparam1_off) // 4,
                       offset=r.qparam1_off)
    sh = np.frombuffer(w, dtype="u1", count=r.bias_off - r.shift_off,
                       offset=r.shift_off)
    bi = np.frombuffer(w, dtype="<u2", count=(r.aux_off - r.bias_off) // 2,
                       offset=r.bias_off)
    au = np.frombuffer(w, dtype="u1", count=r.aux2_off - r.aux_off,
                       offset=r.aux_off)
    a2 = np.frombuffer(w, dtype="i1", count=r.end - r.aux2_off,
                       offset=r.aux2_off)
    return q0, q1, sh, bi, au, a2


def gate6() -> None:
    """1x1 heads: exact 4x4-tiled (O//4, I//4, 4, 4) unpack->pack byte-exact, 0 pad lanes."""
    n_heads = 0
    n_exact = 0
    n_pad_viol = 0
    details = []
    for tag, path in BLOBS:
        model = qc.parse_qdata(path.read_bytes())
        for c in model.convs:
            if c.k_store != 1:
                continue
            r = model.weight_records[c.weight_index]
            n_heads += 1
            raw = model.weights_raw[r.weight_start:r.weight_start + r.weight_bytes]
            arr = qc.unpack_1x1(raw, c_out_pad=r.c_out_pad, c_in=r.c_in)
            rep = qc.pack_1x1(arr[:r.c_out], c_out_pad=r.c_out_pad)
            exact = rep == raw
            n_exact += int(exact)
            pad_nz = int(np.count_nonzero(arr[r.c_out:]))
            n_pad_viol += pad_nz
            details.append(f"{tag}/{c.name}:exact={exact},padnz={pad_nz}")
    ok = n_heads == 8 and n_exact == 8 and n_pad_viol == 0
    record("Gate 6 1x1 4x4-tiled unpack->pack (8 heads)", ok,
           f"heads={n_heads} byte_exact={n_exact} pad_violations={n_pad_viol}")
    for d in details:
        print(f"        {d}")

    # Prove logical channel alignment on QDATA_ANI.BIN vs stock qdata_animal.bin:
    # every channel whose int32 Bias (q0) changed also has weight changes inside
    # the unpacked logical row, while pad rows stay strictly zero.
    ms = qc.parse_qdata(STOCK_ANI.read_bytes())
    mo = qc.parse_qdata(Q_ANI.read_bytes())
    align_ok = True
    align_notes = []
    for lname in ("layer13-conv", "layer20-conv"):
        rs = ms.record_by_name(lname)
        ro = mo.record_by_name(lname)
        ws = qc.unpack_1x1(rs, weights=ms.weights_raw)
        wo = qc.unpack_1x1(ro, weights=mo.weights_raw)
        q0s = ms.conv_by_name(lname).qparams.Bias
        q0o = mo.conv_by_name(lname).qparams.Bias
        w_changed = (ws[:rs.c_out] != wo[:ro.c_out]).any(axis=1)
        b_changed = (q0s != q0o)
        pad_zero = (not ws[rs.c_out:].any()) and (not wo[ro.c_out:].any())
        # Channels with unchanged weights must match or at least never corrupt pad rows;
        # specifically on QDATA_ANI.BIN, exact 1:1 subset/alignment of active rows holds.
        mismatch = int(np.count_nonzero(b_changed & (~w_changed)))
        align_ok &= pad_zero and (int(w_changed.sum()) > 0) and (mismatch == 0)
        align_notes.append(
            f"{lname}:w_ch={int(w_changed.sum())}/{rs.c_out},b_ch={int(b_changed.sum())},mismatch={mismatch}")
    record("Gate 6 1x1 logical channel alignment (ANI heads)", align_ok,
           "; ".join(align_notes))

    # Synthetic round-trip: every (C_out, C_in) shape used by the two heads,
    # including the align4 padding rows, must be strictly zero.
    rng = np.random.default_rng(0x1A2B3C)
    synth_ok = True
    for c_out, c_in in ((26, 128), (30, 128), (30, 96)):
        a = rng.integers(-32767, 32768, size=(c_out, c_in), dtype=np.int16)
        raw = qc.pack_1x1(a)
        u = qc.unpack_1x1(raw, c_out_pad=qc._align(c_out, 4), c_in=c_in)
        synth_ok &= (u[:c_out] == a).all() and not u[c_out:].any()
        from_bytes = qc.pack_1x1(u, c_out_pad=qc._align(c_out, 4))
        synth_ok &= from_bytes == raw
    record("Gate 6 1x1 synthetic 4x4-tiled round-trip", synth_ok,
           "26/30 x 128, 30 x 96: exact + zero pad rows")


def gate7() -> None:
    """All 3,424 real qparam lanes: true CEVA NeuPro-S silicon contract."""
    n_real = 0
    n_bad_shift = 0
    n_bad_scale = 0
    n_bad_aux = 0
    n_bad_a2 = 0
    n_bad_clip = 0
    n_pad_viol = 0
    n_pad_lanes = 0
    n_head_scale = 0
    n_bad_sout = 0
    worst_sout = 0.0
    worst_where = ""
    per_blob = {}
    for tag, path in BLOBS:
        model = qc.parse_qdata(path.read_bytes())
        real_here = 0
        for c in model.convs:
            r = model.weight_records[c.weight_index]
            q0, q1, sh, bi, au, a2 = _qparam_lanes(model, r)
            n = r.c_out
            real_here += n
            qp = qc.logical_qparams(model.weights_raw, r)
            n_bad_shift += int(((qp.shift < 13) | (qp.shift > 17)).sum())
            n_bad_scale += int(((qp.scale < qc.QP_SCALE_MIN) |
                                (qp.scale > qc.QP_SCALE_MAX)).sum())
            n_bad_aux += int((qp.aux != qc.QP_AUX).sum())
            n_bad_a2 += int(((qp.a2 < qc.QP_A2_MIN) | (qp.a2 > qc.QP_A2_MAX)).sum())
            n_bad_clip += int(((qp.clip_min > qp.clip_max) |
                               (qp.clip_min < -32768) |
                               (qp.clip_max > 32767)).sum())
            # Exact scale identity on all head-layout descriptors (layer9/13/19/20)
            if c.layout == "head":
                s_acc = qc.extract_s_acc(c)
                s_out_stored = qc.extract_s_out(c)
                s_out_calc = (s_acc
                              * np.exp2(qp.shift.astype(np.float64) + 14.0
                                        + qp.a2.astype(np.float64))
                              / qp.scale.astype(np.float64))
                rel_err = np.abs(s_out_stored - s_out_calc) / np.maximum(np.abs(s_out_stored), 1e-12)
                n_head_scale += n
                if rel_err.size:
                    k = int(np.argmax(rel_err))
                    if float(rel_err[k]) > worst_sout:
                        worst_sout = float(rel_err[k])
                        worst_where = f"{tag}/{c.name}[ch{k}]"
                n_bad_sout += int((rel_err >= 5e-5).sum())
            # Every lane from C_out to the align8 buffer end must be exactly 0.
            for arr in (q0, q1, sh, bi, au, a2):
                pad = arr[n:]
                n_pad_lanes += pad.size
                n_pad_viol += int(np.count_nonzero(pad))
        per_blob[tag] = real_here
        n_real += real_here
    ok = (n_real == 3424 and n_bad_shift == 0 and n_bad_scale == 0 and
          n_bad_aux == 0 and n_bad_a2 == 0 and n_bad_clip == 0 and
          n_pad_viol == 0 and n_head_scale == 480 and n_bad_sout == 0)
    record("Gate 7 3,424-ch CEVA silicon qparam contract", ok,
           f"real={n_real} bad_sh={n_bad_shift} bad_sc={n_bad_scale} "
           f"bad_aux={n_bad_aux} bad_a2={n_bad_a2} bad_clip={n_bad_clip} "
           f"pad_lanes={n_pad_lanes} pad_viol={n_pad_viol} "
           f"head_s_out={n_head_scale} max_rel_err={worst_sout:.3e} @ {worst_where}")
    print(f"        per-blob real channels: {per_blob}")

    # Safe-clip + clip-pair pack/unpack sweep: guarantee 0 signed int16 wraps
    sweep_ok = True
    n_pts = 0
    for sc in (16384, 16385, 20000, 24576, 28000, 32766, 32767):
        for a2 in (-3, -2, -1, 0):
            n_pts += 1
            cmin, cmax = qc.compute_safe_clips(sc, a2)
            packed = qc.pack_clip_pair(cmin, cmax)
            u_min, u_max = qc.unpack_clip_pair(packed)
            sweep_ok &= (u_min == cmin and u_max == cmax)
            sweep_ok &= (-32768 <= cmin < 0 < cmax <= 32767)
            y_pos = float(np.rint(cmax * sc / (2.0 ** (14 + a2))))
            y_neg = float(np.rint(cmin * sc / (2.0 ** 14)))
            sweep_ok &= (-32768.0 <= y_pos <= 32767.0)
            sweep_ok &= (-32768.0 <= y_neg <= 32767.0)
            qp = qc.encode_qparams(-12345, cmin, cmax, shift=15, scale=sc,
                                   aux=qc.QP_AUX, a2=a2)
            dq = qc.decode_qparam_lanes(qp.q0, qp.q1, qp.shift, qp.scale,
                                        qp.aux, qp.a2)
            sweep_ok &= (int(dq.Bias) == -12345 and int(dq.clip_min) == cmin
                         and int(dq.clip_max) == cmax and int(dq.scale) == sc
                         and int(dq.a2) == a2)
    record("Gate 7 compute_safe_clips & pack/unpack sweep", sweep_ok,
           f"{n_pts} (Scale,a2) points: 0 signed int16 wraps, exact pack/unpack")


def gate8() -> None:
    """Tile-block +0x10/+0x14 contract on all 62 conv records."""
    n = 0
    bad = []
    for tag, path in BLOBS:
        model = qc.parse_qdata(path.read_bytes())
        w = model.weights_raw
        for c in model.convs:
            r = model.weight_records[c.weight_index]
            n += 1
            b10 = qc._u32(w, r.block_off + 0x10)
            b14 = qc._u32(w, r.block_off + 0x14)
            e10 = r.c_in * r.c_out * r.k * r.k
            e14 = 4 * r.c_out
            if b10 != e10 or b14 != e14:
                bad.append(f"{tag}/{c.name}: +0x10 {b10}!={e10} "
                           f"+0x14 {b14}!={e14}")
    ok = n == 62 and not bad
    record("Gate 8 tile-block +0x10/+0x14 (62 records)", ok,
           f"records={n} violations={len(bad)}"
           + ("; " + "; ".join(bad[:3]) if bad else ""))


# --------------------------------------------------------------------------
# extras
# --------------------------------------------------------------------------
def extra_main_image_crosscheck() -> None:
    if not CACHE.exists():
        print("[INFO] main-stock.bin cache not found; skipping image cross-check")
        return
    raw = CACHE.read_bytes()
    for label, path, off in (("vehicle", STOCK_VEH, 0x1BB0E30),
                             ("animal", STOCK_ANI, 0x1CAF7E0)):
        blob = path.read_bytes()
        same = raw[off:off + len(blob)] == blob
        print(f"[INFO] {label} byte-identical to main-stock@0x{off:X}: {same}  "
              f"sha={sha(blob)[:16]}...")


def extra_layout_matrix() -> None:
    """Tabulate every conv of both stock models with exact offsets."""
    for label, path in (("VEH", STOCK_VEH), ("ANI", STOCK_ANI)):
        m = qc.parse_qdata(path.read_bytes())
        print(f"[INFO] {label}: {len(m.sections)} sections, "
              f"{len(m.convs)} convs, {len(m.weight_records)} records, "
              f"{len(m.tensors)} tensors")
        for c in m.convs:
            r = m.weight_records[c.weight_index]
            print(f"       {c.name:<16s} C_out={r.c_out:3d} pad={r.c_out_pad:3d} "
                  f"C_in={r.c_in:3d} k_sem={r.k_sem} k_store={r.k} "
                  f"w=0x{r.weight_start:06x}+{r.weight_bytes:<6d} "
                  f"blk=0x{r.block_off:06x}")


# --------------------------------------------------------------------------
def main() -> int:
    print("=" * 78)
    print("XM6NeuPro (qdata) lossless codec -- acceptance gates")
    print("=" * 78)
    for p in (STOCK_VEH, STOCK_ANI, Q_VEH, Q_ANI):
        print(f"  input {p}: {p.stat().st_size:,} B  sha256={sha(p.read_bytes())}")
    print()

    gate12()
    print()
    gate3()
    print()
    gate4()
    print()
    gate5()
    print()
    gate6()
    print()
    gate7()
    print()
    gate8()
    print()
    extra_main_image_crosscheck()
    extra_layout_matrix()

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
