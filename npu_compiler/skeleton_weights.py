#!/usr/bin/env python3
"""Export & reassemble pure self-trained 0x1F People & 0x20 Bird NPU weights.

Legal & architectural design:
  - The exported `.npz` files contain ONLY our 100% self-trained per-layer
    INT8 convolution weights and quantization parameters (qparam0, qparam1,
    shift, bias, aux, aux2).  ZERO Nikon firmware headers, ZERO metadata,
    ZERO tile tables, and ZERO block_desc bytes are stored in this repository.
  - At build time, `assemble` reads the user's own legally obtained official
    Nikon `Z_8_0311.bin`, extracts the stock `qdata_animal.bin` (EG 0x1CAF7E0)
    and `qdata_vehicle.bin` (EG 0x1BB0E30) container templates, and injects our
    pure self-trained tensors via `qdata_codec.py` with byte-exact SHA-256
    verification.
"""
from __future__ import annotations

import argparse
import hashlib
import pathlib
import struct
import sys

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "firmware" / "scripts"))
import qdata_codec as qc  # noqa: E402

PEOPLE_EG_OFF = 0x1CAF7E0
PEOPLE_BYTES = 1_083_248
PEOPLE_EXPECTED_SHA = "7bbef8776c02d1a8b8c287b0991b7769134e08210fbd9a23ef36774be08ef1cb"

BIRD_EG_OFF = 0x1BB0E30
BIRD_BYTES = 1_042_864
BIRD_EXPECTED_SHA = "f3bcf0e6ca2003a7e3645a23443d6a15b1521d0dbe75e7510956e8aec5c6eaeb"


def sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def extract_eg_from_z8_0311(fw_path: pathlib.Path) -> bytes:
    """Extract the `eg2070_031100.bi` payload from official Nikon Z_8_0311.bin."""
    from z8prores.package import Package
    pkg = Package(fw_path.read_bytes())
    return bytes(pkg.eg)


def _section_qheader_spans(m) -> list[tuple[int, int]]:
    """Return 16-byte input-quant header spans immediately preceding each section's first conv."""
    spans: list[tuple[int, int]] = []
    seen_sec: set[int] = set()
    for rec in m.weight_records:
        if rec.section not in seen_sec:
            seen_sec.add(rec.section)
            spans.append((int(rec.start) - 16, int(rec.start)))
    return spans


def export_pure_npz(qdata_path: pathlib.Path, stock_path: pathlib.Path,
                    out_npz: pathlib.Path) -> None:
    trained = qdata_path.read_bytes()
    stock = stock_path.read_bytes()
    if len(trained) != len(stock):
        raise ValueError(f"size mismatch: {len(trained)} vs {len(stock)}")
    m = qc.parse_qdata(trained)
    wbase = 0x50 + len(m.meta_raw)
    if trained[:wbase] != stock[:wbase]:
        raise ValueError("header/metadata differs from stock template")

    # Verify that EVERY byte where trained != stock lies strictly inside
    # our self-trained conv weight/param spans (start..end) or the 16-byte
    # section input-quantization headers (ZERO Nikon metadata/header/block_desc).
    allowed = bytearray(len(trained))
    arrays: dict[str, np.ndarray] = {}
    for idx, rec in enumerate(m.weight_records):
        s_rel, e_rel = int(rec.start), int(rec.end)
        s_abs, e_abs = wbase + s_rel, wbase + e_rel
        allowed[s_abs:e_abs] = b"\x01" * (e_abs - s_abs)
        arrays[f"layer_{idx:02d}_span"] = np.array([s_rel, e_rel], dtype=np.int32)
        arrays[f"layer_{idx:02d}_bytes"] = np.frombuffer(
            trained[s_abs:e_abs], dtype=np.uint8
        ).copy()

    sec_spans = _section_qheader_spans(m)
    arrays["num_sec_qhdr"] = np.array([len(sec_spans)], dtype=np.int32)
    for si, (s_rel, e_rel) in enumerate(sec_spans):
        s_abs, e_abs = wbase + s_rel, wbase + e_rel
        allowed[s_abs:e_abs] = b"\x01" * (e_abs - s_abs)
        arrays[f"sec_{si:02d}_span"] = np.array([s_rel, e_rel], dtype=np.int32)
        arrays[f"sec_{si:02d}_bytes"] = np.frombuffer(
            trained[s_abs:e_abs], dtype=np.uint8
        ).copy()

    outside_diffs = [i for i in range(len(trained))
                     if trained[i] != stock[i] and not allowed[i]]
    if outside_diffs:
        raise ValueError(
            f"Found {len(outside_diffs)} diffs outside weight spans: "
            f"first={hex(outside_diffs[0])} last={hex(outside_diffs[-1])}"
        )

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_npz, **arrays)
    print(f"EXPORTED {out_npz} ({out_npz.stat().st_size:,} B, "
          f"{len(m.weight_records)} conv layers + {len(sec_spans)} sec qhdrs, "
          f"0 Nikon header/meta/block_desc bytes)")


def assemble_from_template(stock_qdata: bytes, npz_path: pathlib.Path) -> bytes:
    m = qc.parse_qdata(stock_qdata)
    wbase = 0x50 + len(m.meta_raw)
    buf = bytearray(stock_qdata)
    z = np.load(npz_path)
    for idx in range(len(m.weight_records)):
        s_rel, e_rel = [int(x) for x in z[f"layer_{idx:02d}_span"]]
        payload = z[f"layer_{idx:02d}_bytes"].tobytes()
        if len(payload) != (e_rel - s_rel):
            raise ValueError(f"layer {idx} payload length mismatch")
        buf[wbase + s_rel:wbase + e_rel] = payload
    n_sec = int(z["num_sec_qhdr"][0])
    for si in range(n_sec):
        s_rel, e_rel = [int(x) for x in z[f"sec_{si:02d}_span"]]
        payload = z[f"sec_{si:02d}_bytes"].tobytes()
        if len(payload) != (e_rel - s_rel):
            raise ValueError(f"sec {si} qhdr length mismatch")
        buf[wbase + s_rel:wbase + e_rel] = payload
    return bytes(buf)


def cmd_export(args: argparse.Namespace) -> None:
    export_pure_npz(pathlib.Path(args.people_qdata),
                    pathlib.Path(args.stock_animal),
                    pathlib.Path(args.out_dir) / "people_0x1f_weights.npz")
    export_pure_npz(pathlib.Path(args.bird_qdata),
                    pathlib.Path(args.stock_vehicle),
                    pathlib.Path(args.out_dir) / "bird_0x20_weights.npz")


def cmd_assemble(args: argparse.Namespace) -> None:
    eg = extract_eg_from_z8_0311(pathlib.Path(args.base_fw))
    stock_ani = eg[PEOPLE_EG_OFF:PEOPLE_EG_OFF + PEOPLE_BYTES]
    stock_veh = eg[BIRD_EG_OFF:BIRD_EG_OFF + BIRD_BYTES]
    wdir = pathlib.Path(args.weights_dir)
    out = pathlib.Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    ppl = assemble_from_template(stock_ani, wdir / "people_0x1f_weights.npz")
    brd = assemble_from_template(stock_veh, wdir / "bird_0x20_weights.npz")
    if sha256(ppl) != PEOPLE_EXPECTED_SHA:
        raise RuntimeError(f"people SHA mismatch: {sha256(ppl)} != {PEOPLE_EXPECTED_SHA}")
    if sha256(brd) != BIRD_EXPECTED_SHA:
        raise RuntimeError(f"bird SHA mismatch: {sha256(brd)} != {BIRD_EXPECTED_SHA}")

    (out / "people_skeleton_0x1f.bin").write_bytes(ppl)
    (out / "bird_skeleton_0x20.bin").write_bytes(brd)
    print(f"ASSEMBLED OK:")
    print(f"  people_skeleton_0x1f.bin  {len(ppl):,} B  sha256={sha256(ppl)}")
    print(f"  bird_skeleton_0x20.bin    {len(brd):,} B  sha256={sha256(brd)}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    pe = sub.add_parser("export")
    pe.add_argument("--people-qdata", required=True)
    pe.add_argument("--bird-qdata", required=True)
    pe.add_argument("--stock-animal", required=True)
    pe.add_argument("--stock-vehicle", required=True)
    pe.add_argument("--out-dir", required=True)

    pa = sub.add_parser("assemble")
    pa.add_argument("--base-fw", required=True, help="Official Nikon Z_8_0311.bin")
    pa.add_argument("--weights-dir",
                    default=str(REPO_ROOT / "training" / "skeleton_npu" / "weights"))
    pa.add_argument("--out-dir", required=True)

    args = ap.parse_args()
    if args.cmd == "export":
        cmd_export(args)
    else:
        cmd_assemble(args)


if __name__ == "__main__":
    main()
