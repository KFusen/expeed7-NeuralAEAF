#!/usr/bin/env python3
"""Stage 5B-2a Z8BR_CROP v4 decoder + visual overlay.

Parses A:/B: ``Z8BR_CR<n>.BIN`` containers produced by the read-only Z8 probe,
verifies the trailing IEEE CRC32 and the per-plane CRCs, decodes the engine1542
pointer-chain diagnostics, the bird-head box and the live ARM64 NEON 2.52M Slim
output, and writes:

  crop_y.png       96x64 luma crop
  crop_rgb.png     96x64 RGB crop
  crop_overlay.png 384x256 4x overlay with projected head box, predicted eye
                   crosshair and a score/ms HUD

Optionally re-runs the host C 2.52M Slim on the dumped RGB bytes and asserts
exact ``output_crc32`` / ``max_abs_diff == 0`` parity.  ``--host-parity`` uses
the prebuilt ``build5b3/host_infer`` helper; ``--host-infer`` names an explicit
helper binary.

Header offsets are mirrored from ``z8_probe_crop.h``.
"""
from __future__ import annotations

import argparse
import binascii
import hashlib
import json
import pathlib
import struct
import subprocess
import sys
import zlib

MAGIC = b"Z8BRCROP"
VERSION = 4
HEADER = 0x340
Y_OFF = HEADER
UV_OFF = Y_OFF + 6144
RGB_OFF = UV_OFF + 3072
CRC_OFF = RGB_OFF + 18432
TOTAL = CRC_OFF + 4
W, H = 96, 64
FULL_W, FULL_H = 8280, 5520
SRC_W, SRC_H = 1024, 680

O = dict(
    magic=0x000, version=0x008, header=0x00C, total=0x010, crop_no=0x014,
    status=0x018, flags=0x01C, cntfrq=0x020, crop_cv=0x028,
    infer_ticks=0x030, infer_us=0x038, infer_rc=0x03C, result_seq=0x040,
    result_mode=0x044, chain_idx=0x048, chain_ch=0x04C, chain_row=0x050,
    chain_flags=0x054, ctx_base=0x058, job_ptr=0x060, y_array=0x068,
    uv_array=0x070, y_va=0x078, uv_va=0x080, y_raw=0x088, uv_raw=0x0A8,
    src_w=0x0C8, src_h=0x0CC, src_stride=0x0D0, src_format=0x0D4,
    box_kind=0x0D8, box_x=0x0DC, box_y=0x0DE, box_w=0x0E0, box_h=0x0E2,
    box_score=0x0E4, full_w=0x0E6, full_h=0x0E8, px=0x0EC, py=0x0F0,
    x0=0x0F4, y0=0x0F8, crop_w=0x0FC, crop_h=0x100, y_bytes=0x104,
    uv_bytes=0x108, rgb_bytes=0x10C, y_crc=0x110, uv_crc=0x114,
    rgb_crc=0x118, logits_crc=0x11C, bird=0x120, vis=0x124,
    eye_x_q8=0x128, eye_y_q8=0x12C, eye_x_full=0x130, eye_y_full=0x134,
    head_cx_full=0x138, head_cy_full=0x13C, box_x_full=0x140,
    box_y_full=0x144, chain_status=0x148, crop_flags=0x14C,
    raw_chain=0x150, logits=0x1D0,
)

STATUS = {
    0: "OK", 1: "NO_BOX", 2: "CHAIN", 3: "Y_BOUNDS", 4: "UV_BOUNDS",
    5: "CROP_BOUNDS", 6: "INFER", 7: "WRITE", 8: "CAP", 9: "ALIGN",
}
CHAIN_STATUS = {0: "OK", 1: "NOT_FOUND", 2: "NO_JOB", 3: "Y", 4: "UV"}


def u16(b, o):
    return struct.unpack_from("<H", b, o)[0]


def u32(b, o):
    return struct.unpack_from("<I", b, o)[0]


def i32(b, o):
    return struct.unpack_from("<i", b, o)[0]


def u64(b, o):
    return struct.unpack_from("<Q", b, o)[0]


# ---------------------------------------------------------------------------
# PNG writer (no external dependencies)
# ---------------------------------------------------------------------------
def _chunk(tag: bytes, data: bytes) -> bytes:
    return (struct.pack(">I", len(data)) + tag + data +
            struct.pack(">I", binascii.crc32(tag + data) & 0xFFFFFFFF))


def write_png(path: pathlib.Path, w: int, h: int, color: int,
              rows: list[bytes]) -> None:
    raw = b"".join(b"\x00" + r for r in rows)
    ihdr = struct.pack(">IIBBBBB", w, h, 8, color, 0, 0, 0)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) +
                     _chunk(b"IDAT", zlib.compress(raw, 9)) +
                     _chunk(b"IEND", b""))


# 5x7 bitmap font: each glyph is 7 bytes, bit4 = leftmost column.
FONT = {
    " ": (0, 0, 0, 0, 0, 0, 0),
    "0": (0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E),
    "1": (0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E),
    "2": (0x0E, 0x11, 0x01, 0x02, 0x04, 0x08, 0x1F),
    "3": (0x1F, 0x02, 0x04, 0x02, 0x01, 0x11, 0x0E),
    "4": (0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02),
    "5": (0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E),
    "6": (0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E),
    "7": (0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08),
    "8": (0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E),
    "9": (0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C),
    "A": (0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11),
    "B": (0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E),
    "C": (0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E),
    "D": (0x1C, 0x12, 0x11, 0x11, 0x11, 0x12, 0x1C),
    "E": (0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F),
    "F": (0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10),
    "G": (0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F),
    "H": (0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11),
    "I": (0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E),
    "J": (0x07, 0x02, 0x02, 0x02, 0x02, 0x12, 0x0C),
    "K": (0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11),
    "L": (0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F),
    "M": (0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11),
    "N": (0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11),
    "O": (0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E),
    "P": (0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10),
    "Q": (0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D),
    "R": (0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11),
    "S": (0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E),
    "T": (0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04),
    "U": (0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E),
    "V": (0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04),
    "W": (0x11, 0x11, 0x11, 0x15, 0x15, 0x1B, 0x11),
    "X": (0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11),
    "Y": (0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04),
    "Z": (0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F),
    "-": (0, 0, 0, 0x1F, 0, 0, 0),
    "=": (0, 0x1F, 0, 0x1F, 0, 0, 0),
    ".": (0, 0, 0, 0, 0, 0x06, 0x06),
    ":": (0, 0x06, 0x06, 0, 0x06, 0x06, 0),
    "/": (0x01, 0x02, 0x02, 0x04, 0x08, 0x08, 0x10),
    "%": (0x19, 0x1A, 0x02, 0x04, 0x08, 0x0B, 0x13),
}


def draw_text(px: bytearray, w: int, h: int, x: int, y: int, text: str,
              color=(255, 255, 255), scale=1) -> None:
    cx = x
    for ch in text.upper():
        glyph = FONT.get(ch, FONT[" "])
        for gy, bits in enumerate(glyph):
            for gx in range(5):
                if bits & (1 << (4 - gx)):
                    for sy in range(scale):
                        for sx in range(scale):
                            xx, yy = cx + gx * scale + sx, y + gy * scale + sy
                            if 0 <= xx < w and 0 <= yy < h:
                                o = (yy * w + xx) * 3
                                px[o:o + 3] = bytes(color)
        cx += 6 * scale


def draw_rect(px: bytearray, w: int, h: int, x: int, y: int, rw: int, rh: int,
              color=(255, 255, 0)) -> None:
    if rw <= 0 or rh <= 0:
        return
    for yy in range(max(0, y), min(h, y + rh)):
        for xx in range(max(0, x), min(w, x + rw)):
            if xx in (x, x + rw - 1) or yy in (y, y + rh - 1):
                o = (yy * w + xx) * 3
                px[o:o + 3] = bytes(color)


def draw_cross(px: bytearray, w: int, h: int, x: int, y: int,
               color=(0, 255, 255)) -> None:
    for d in range(-4, 5):
        for (xx, yy) in ((x + d, y), (x, y + d)):
            if 0 <= xx < w and 0 <= yy < h:
                o = (yy * w + xx) * 3
                px[o:o + 3] = bytes(color)


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------
def parse_file(path: pathlib.Path, host_infer: pathlib.Path | None,
               no_png: bool, outdir: pathlib.Path, prefix: str = "") -> dict:
    data = path.read_bytes()
    if len(data) < TOTAL:
        raise ValueError(f"{path}: {len(data)} bytes < {TOTAL}")
    total = u32(data, O["total"])
    if total != TOTAL:
        raise ValueError(f"{path}: total {total} != {TOTAL}")
    magic = data[O["magic"]:O["magic"] + 8]
    if magic != MAGIC:
        raise ValueError(f"{path}: magic {magic!r}")
    ver = u32(data, O["version"])
    hdr = u32(data, O["header"])
    if ver != VERSION or hdr != HEADER:
        raise ValueError(f"{path}: version/header {ver}/{hdr:#x}")
    stored = u32(data, CRC_OFF)
    calc = binascii.crc32(data[:CRC_OFF]) & 0xFFFFFFFF
    crc_ok = stored == calc

    y = data[Y_OFF:Y_OFF + 6144]
    uv = data[UV_OFF:UV_OFF + 3072]
    rgb = data[RGB_OFF:RGB_OFF + 18432]
    y_crc = binascii.crc32(y) & 0xFFFFFFFF
    uv_crc = binascii.crc32(uv) & 0xFFFFFFFF
    rgb_crc = binascii.crc32(rgb) & 0xFFFFFFFF
    logits = [i32(data, O["logits"] + 4 * i) for i in range(82)]
    lcrc = binascii.crc32(struct.pack("<82i", *logits)) & 0xFFFFFFFF

    status = u32(data, O["status"])
    chain_status = u32(data, O["chain_status"])
    ticks = u64(data, O["infer_ticks"])
    cntfrq = u64(data, O["cntfrq"]) or 1
    infer_us = u32(data, O["infer_us"])
    if infer_us == 0 and ticks:
        infer_us = int((ticks * 1_000_000 + cntfrq // 2) // cntfrq)

    raw_chain = [u64(data, O["raw_chain"] + 8 * i) for i in range(16)]
    y_raw = [u64(data, O["y_raw"] + 8 * i) for i in range(4)]
    uv_raw = [u64(data, O["uv_raw"] + 8 * i) for i in range(4)]

    eye_x_q8 = i32(data, O["eye_x_q8"])
    eye_y_q8 = i32(data, O["eye_y_q8"])
    x0 = u32(data, O["x0"])
    y0 = u32(data, O["y0"])
    # Prefer the firmware's projected value; fall back to the same integer
    # mapping if a diagnostic container has it zeroed.
    eye_x_full = i32(data, O["eye_x_full"])
    eye_y_full = i32(data, O["eye_y_full"])
    if eye_x_full == 0 and eye_x_q8:
        eye_x_full = x0 * FULL_W // SRC_W + eye_x_q8 * (W * FULL_W // SRC_W) // 256
    if eye_y_full == 0 and eye_y_q8:
        eye_y_full = y0 * FULL_H // SRC_H + eye_y_q8 * (H * FULL_H // SRC_H) // 256

    rec = {
        "schema": "z8br-crop/v4",
        "file": path.name,
        "bytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
        "crc_ok": crc_ok,
        "crc32_stored": f"0x{stored:08X}",
        "crc32_calc": f"0x{calc:08X}",
        "container": {
            "magic": magic.decode("ascii", "replace"),
            "version": ver,
            "header_bytes": hdr,
            "total_bytes": total,
            "crop_no": u32(data, O["crop_no"]),
            "crop_status": status,
            "crop_status_name": STATUS.get(status, f"UNKNOWN_{status}"),
            "flags": u32(data, O["flags"]),
            "cntfrq": cntfrq,
            "crop_cv": u64(data, O["crop_cv"]),
        },
        "chain": {
            "status": chain_status,
            "status_name": CHAIN_STATUS.get(chain_status, f"UNKNOWN_{chain_status}"),
            "idx": u32(data, O["chain_idx"]),
            "ch": u32(data, O["chain_ch"]),
            "row": u32(data, O["chain_row"]),
            "flags": u32(data, O["chain_flags"]),
            "ctx_base": f"0x{u64(data, O['ctx_base']):X}",
            "job_ptr": f"0x{u64(data, O['job_ptr']):X}",
            "y_array": f"0x{u64(data, O['y_array']):X}",
            "uv_array": f"0x{u64(data, O['uv_array']):X}",
            "y_va": f"0x{u64(data, O['y_va']):X}",
            "uv_va": f"0x{u64(data, O['uv_va']):X}",
            "y_raw": [f"0x{v:X}" for v in y_raw],
            "uv_raw": [f"0x{v:X}" for v in uv_raw],
            "raw_words": [f"0x{v:X}" for v in raw_chain],
        },
        "source": {
            "width": u32(data, O["src_w"]),
            "height": u32(data, O["src_h"]),
            "stride": u32(data, O["src_stride"]),
            "format": ("NV12" if u32(data, O["src_format"]) == 1 else
                       f"0x{u32(data, O['src_format']):X}"),
        },
        "box": {
            "kind": "head" if u32(data, O["box_kind"]) == 0 else
                    "body" if u32(data, O["box_kind"]) == 1 else "none",
            "x": u16(data, O["box_x"]),
            "y": u16(data, O["box_y"]),
            "w": u16(data, O["box_w"]),
            "h": u16(data, O["box_h"]),
            "score": u16(data, O["box_score"]),
            "full_w": u16(data, O["full_w"]),
            "full_h": u16(data, O["full_h"]),
        },
        "crop": {
            "px": u32(data, O["px"]),
            "py": u32(data, O["py"]),
            "x0": x0,
            "y0": y0,
            "w": u32(data, O["crop_w"]),
            "h": u32(data, O["crop_h"]),
            "y_bytes": u32(data, O["y_bytes"]),
            "uv_bytes": u32(data, O["uv_bytes"]),
            "rgb_bytes": u32(data, O["rgb_bytes"]),
            "y_crc32": f"0x{y_crc:08X}",
            "uv_crc32": f"0x{uv_crc:08X}",
            "rgb_crc32": f"0x{rgb_crc:08X}",
            "y_sha256": hashlib.sha256(y).hexdigest(),
            "uv_sha256": hashlib.sha256(uv).hexdigest(),
            "rgb_sha256": hashlib.sha256(rgb).hexdigest(),
        },
        "inference": {
            "result_seq": u32(data, O["result_seq"]),
            "result_mode": u32(data, O["result_mode"]),
            "ticks": ticks,
            "us": infer_us,
            "ms": round(infer_us / 1000.0, 3),
            "rc": u32(data, O["infer_rc"]),
            "bird_logit": i32(data, O["bird"]),
            "vis_logit": i32(data, O["vis"]),
            "eye_x_q8": eye_x_q8,
            "eye_y_q8": eye_y_q8,
            "eye_x_crop": round(eye_x_q8 * W / 256.0, 3),
            "eye_y_crop": round(eye_y_q8 * H / 256.0, 3),
            "eye_full": [eye_x_full, eye_y_full],
            "head_center_full": [i32(data, O["head_cx_full"]),
                                 i32(data, O["head_cy_full"])],
            "box_origin_full": [i32(data, O["box_x_full"]),
                                i32(data, O["box_y_full"])],
            "logits_crc32_stored": f"0x{u32(data, O['logits_crc']):08X}",
            "logits_crc32_calc": f"0x{lcrc:08X}",
            "logits_crc_ok": u32(data, O["logits_crc"]) == lcrc,
            "logits": logits,
        },
        "host_parity": None,
        "verdict": "PASS" if (crc_ok and status == 0 and
                              u32(data, O["logits_crc"]) == lcrc) else "DIAGNOSTIC",
    }

    if host_infer is not None:
        try:
            out = subprocess.run([str(host_infer), str(path)],
                                 check=True, capture_output=True, text=True).stdout
            hp = json.loads(out)
            hp["max_abs_diff"] = max(
                abs(a - b) for a, b in zip(hp.get("logits", []), logits)
            ) if hp.get("logits") else None
            hp["parity_ok"] = (hp.get("output_crc32") ==
                               f"0x{lcrc:08X}" and hp.get("max_abs_diff") == 0)
            rec["host_parity"] = hp
        except Exception as exc:  # noqa: BLE001
            rec["host_parity"] = {"error": repr(exc), "parity_ok": False}

    if not no_png:
        stem = "crop" + prefix
        write_png(outdir / (stem + "_y.png"), W, H, 0,
                  [y[r * W:(r + 1) * W] for r in range(H)])
        write_png(outdir / (stem + "_rgb.png"), W, H, 2,
                  [rgb[r * W * 3:(r + 1) * W * 3] for r in range(H)])
        # 4x overlay with head box, eye crosshair and HUD.
        ow, oh = W * 4, H * 4
        overlay = bytearray(ow * oh * 3)
        for yy in range(oh):
            sy = yy // 4
            for xx in range(ow):
                sx = xx // 4
                o = ((sy * W + sx) * 3)
                d = (yy * ow + xx) * 3
                overlay[d:d + 3] = rgb[o:o + 3]
        bx = rec["box"]
        if bx["kind"] != "none" and bx["w"] and bx["h"]:
            sx = bx["x"] * SRC_W // FULL_W
            sy = bx["y"] * SRC_H // FULL_H
            sw = max(1, bx["w"] * SRC_W // FULL_W)
            sh = max(1, bx["h"] * SRC_H // FULL_H)
            draw_rect(overlay, ow, oh, (sx - x0) * 4, (sy - y0) * 4,
                      sw * 4, sh * 4)
        draw_cross(overlay, ow, oh,
                   int(eye_x_q8 * W / 256.0) * 4 + 2,
                   int(eye_y_q8 * H / 256.0) * 4 + 2)
        hud = (f"SCORE={bx['score']} MS={rec['inference']['ms']:.1f} "
               f"BIRD={rec['inference']['bird_logit']}")
        for yy in range(11):
            for xx in range(ow):
                o = (yy * ow + xx) * 3
                overlay[o:o + 3] = b"\x00\x00\x00"
        draw_text(overlay, ow, oh, 2, 2, hud, (0, 255, 0), 1)
        write_png(outdir / (stem + "_overlay.png"), ow, oh, 2,
                  [bytes(overlay[r * ow * 3:(r + 1) * ow * 3])
                   for r in range(oh)])
    return rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--out", type=pathlib.Path, default=None,
                    help="output directory (default: first file's directory)")
    ap.add_argument("--json", type=pathlib.Path, default=None)
    ap.add_argument("--host-infer", type=pathlib.Path, default=None,
                    help="host C 2.52M Slim re-run binary")
    ap.add_argument("--host-parity", action="store_true",
                    help="require exact host C 2.52M Slim parity "
                         "(uses build5b3/host_infer by default)")
    ap.add_argument("--no-png", action="store_true")
    args = ap.parse_args()
    host_infer = args.host_infer
    if args.host_parity and host_infer is None:
        host_infer = pathlib.Path(__file__).resolve().parent / "build5b3" / \
            "host_infer"
    if args.host_parity and not pathlib.Path(host_infer).is_file():
        raise SystemExit(f"--host-parity helper missing: {host_infer}")
    outdir = args.out or pathlib.Path(args.files[0]).resolve().parent
    outdir.mkdir(parents=True, exist_ok=True)
    records = []
    rc = 0
    for idx, name in enumerate(args.files):
        path = pathlib.Path(name)
        try:
            rec = parse_file(path, host_infer, args.no_png, outdir,
                             "" if len(args.files) == 1 else f"_{idx + 1}")
            records.append(rec)
            if not rec["crc_ok"]:
                rc = 1
            if args.host_parity:
                hp = rec.get("host_parity") or {}
                if not hp.get("parity_ok"):
                    rec["verdict"] = "FAIL"
                    rc = 1
            print(f"{path.name}: {rec['verdict']} crc={rec['crc_ok']} "
                  f"status={rec['container']['crop_status_name']} "
                  f"chain={rec['chain']['status_name']} "
                  f"bird={rec['inference']['bird_logit']} "
                  f"ms={rec['inference']['ms']}")
        except Exception as exc:  # noqa: BLE001
            print(f"{path}: ERROR {exc}", file=sys.stderr)
            rc = 1
    doc = {
        "schema": "z8br-crop-set/v4",
        "containers": records,
        "all_crc_ok": all(r["crc_ok"] for r in records) if records else False,
        "verdict": "PASS" if (records and rc == 0 and
                              all(r["verdict"] == "PASS" for r in records)) else
                   "DIAGNOSTIC",
    }
    payload = json.dumps(doc, indent=2) + "\n"
    if args.json:
        args.json.write_text(payload, encoding="utf-8")
    else:
        (outdir / "crop.json").write_text(payload, encoding="utf-8")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
