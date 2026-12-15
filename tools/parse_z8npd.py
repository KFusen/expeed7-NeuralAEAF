#!/usr/bin/env python3
"""Decode Nikon Z8 `Z8NPDxx.BIN` (NPD1 v1 / v2) 4x4 16-window 2x65 recorder files.

  NPD1 v1 (C 4.84): up to 24 files (Z8NPD00..23), header bytes 56..63 zero.
  NPD1 v2 (C 5.22 / 5.24): up to 96 files (Z8NPD00..95); header bytes 56..59 =
    f_num_q8 (low16) | cap_flags (high16), bytes 60..63 = mount_prop
    (mount2c | prop44 << 16); frame-header lens_pos / lens_tgt (offsets 48/52)
    are the live lens encoder (0xA037D1F20) and live servo target (0xA037DB944).
  The 74,824 B file/frame/window geometry is identical for both versions.

File layout (little endian, 74,824 bytes):
  64 B file header
  8 x 9,344 B frames (64 B frame header + 16 x 580 B windows)
  8 B footer ("END4", CRC32 over bytes [0:74820])

Per window 580 B: 60 B metadata + L[65] s32 + R[65] s32.

The decoder verifies every structural invariant plus the byte-verified Nikon
C 3.11 integer defocus formulas:
  * raw_defocus_c0 = f(mode, disparity_q8, offset_10, K_ch, K_lens,
                        scale_0c, mode6_shift)          (modes 2/4/6)
  * final_A = lin_defocus_14 + field_curv_4c + g_off70 (or 0x7fffffff)
and prints CRC32 / cross-check status.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import struct
import sys
import zlib

FILE_BYTES = 74824
HEADER_BYTES = 64
FRAMES = 8
FRAME_BYTES = 9344
FRAME_HEADER = 64
WINDOWS = 16
WIN_BYTES = 580
WIN_META_BYTES = 60
FOOTER_OFF = 74816
CRC_OFF = 74820
CRC_LEN = 74820
MAX_FILES_V1 = 24   # NPD1 v1 (C 4.84): Z8NPD00..23.BIN
MAX_FILES_V2 = 96   # NPD1 v2 (C 5.22 / 5.24): Z8NPD00..95.BIN
MAX_FILES = MAX_FILES_V1  # legacy alias
VALID_VERSIONS = (1, 2)
# v2 header bytes 56..59: low16 = f_num_q8, high16 = cap_flags
CAP_FLAG_NAMES = (
    (0x0001, "LIVE_POS"),   # frame lens_pos = live encoder 0xA037D1F20
    (0x0002, "LIVE_TGT"),   # frame lens_tgt = live servo target 0xA037DB944
    (0x0004, "FNUM"),       # f_num_q8 valid
    (0x0008, "MOUNT"),      # mount_prop valid
)
INT32_MAX = 0x7FFFFFFF
INVALID_DISPARITY = 0x3E700

HDR_FMT = "<4s7IQQ4I"
# magic, version, file_idx, n_frames, frame_bytes, win_bytes, cntfrq,
# total_h14_hits, first_ts, last_ts, total_captured, dropped_busy,
# reserved[2]
FH_FMT = "<4sIQHHhhhhIIIHHHBBiiHHI"
# magic, seq, ts, count, row_off, roi_c0..c1, roi_flag, K_lens, g_off70,
# scale_0c, mode6_shift, w2_4e, n_win, n_valid_win, lens_pos, lens_tgt,
# shoot_mode, af_subject_mode, h14_frame_id, (no pad)
WIN_META_FMT = "<HHHHBBBBHH11i"
# k, grid_idx, col, row, mode, match_type, state_D, pad0, E_flags,
# shift_gain_54, K_LR, K_L, K_R, K_ch, disparity_q8, offset_10,
# raw_defocus_c0, lin_defocus_14, field_curv_4c, final_A, B_340

assert struct.calcsize(HDR_FMT) == 64
assert struct.calcsize(FH_FMT) == 64
assert struct.calcsize(WIN_META_FMT) == 60


def s32(v: int) -> int:
    v &= 0xFFFFFFFF
    return v - 0x100000000 if (v & 0x80000000) else v


def crc32_ieee(data: bytes) -> int:
    return zlib.crc32(data) & 0xFFFFFFFF


def compute_raw_defocus(mode: int, disparity_q8: int, offset_10: int,
                        K_ch: int, K_lens: int, scale_0c: int,
                        mode6_shift: int):
    """Nikon 0x40DF9538 integer conversion (mode 2/4/6), or None."""
    if mode not in (2, 4, 6):
        return None
    K_eff = ((int(K_lens) * int(K_ch & 0xFFFFFFFF)) >> 8) & 0xFFFFFFFF
    if mode in (2, 4):
        x12 = int(disparity_q8) * int(scale_0c) + int(offset_10)
    else:
        x12 = (int(disparity_q8) * int(scale_0c) *
               (4 * int(mode6_shift) + 4) + int(offset_10))
    num = -(x12 * int(K_eff))
    w24 = (num + 255 if num < 0 else num) >> 8
    return s32(w24)


def decode_file(data: bytes) -> dict:
    errors: list[str] = []
    if len(data) != FILE_BYTES:
        errors.append(f"size {len(data)} != {FILE_BYTES}")

    (magic, version, file_idx, n_frames, frame_bytes, win_bytes,
     cntfrq, total_h14_hits, first_ts, last_ts, total_captured,
     dropped_busy, r0, r1) = struct.unpack_from(HDR_FMT, data, 0)
    header = {
        "magic": magic.decode("latin1"),
        "version": version,
        "file_idx": file_idx,
        "n_frames": n_frames,
        "frame_bytes": frame_bytes,
        "win_bytes": win_bytes,
        "cntfrq": cntfrq,
        "total_h14_hits": total_h14_hits,
        "first_ts": first_ts,
        "last_ts": last_ts,
        "total_captured": total_captured,
        "dropped_busy": dropped_busy,
        "reserved": [r0, r1],
    }
    if magic != b"NPD1":
        errors.append(f"file magic {magic!r} != b'NPD1'")
    if version not in VALID_VERSIONS:
        errors.append(f"version {version} not in {VALID_VERSIONS}")
    max_files = MAX_FILES_V2 if version >= 2 else MAX_FILES_V1
    header["max_files"] = max_files
    if frame_bytes != FRAME_BYTES or win_bytes != WIN_BYTES:
        errors.append(f"frame/win bytes {frame_bytes}/{win_bytes}")
    if not (1 <= n_frames <= FRAMES):
        errors.append(f"n_frames {n_frames} not in 1..{FRAMES}")
    if file_idx >= max_files:
        errors.append(f"file_idx {file_idx} >= {max_files}")
    if version >= 2:
        # v2: header bytes 56..63 carry lens identity instead of reserved zeros.
        f_num_q8 = r0 & 0xFFFF
        cap_flags = (r0 >> 16) & 0xFFFF
        header["f_num_q8"] = f_num_q8
        header["f_num"] = f_num_q8 / 256.0
        header["cap_flags"] = cap_flags
        header["cap_flag_names"] = [
            name for bit, name in CAP_FLAG_NAMES if cap_flags & bit]
        header["mount_prop"] = r1
        header["mount2c"] = r1 & 0xFFFF
        header["prop44"] = (r1 >> 16) & 0xFFFF
        header["reserved"] = []
        if cap_flags & ~0x000F:
            errors.append(f"unknown cap_flags 0x{cap_flags:04x}")
    elif r0 != 0 or r1 != 0:
        errors.append(f"reserved nonzero {r0}/{r1}")

    # Footer + CRC32 over [0:74044] (includes "END4" magic).
    footer_magic = data[FOOTER_OFF:FOOTER_OFF + 4]
    footer_crc = struct.unpack_from("<I", data, CRC_OFF)[0]
    calc_crc = crc32_ieee(data[:CRC_LEN])
    crc_ok = (footer_magic == b"END4") and (footer_crc == calc_crc)
    if footer_magic != b"END4":
        errors.append(f"footer magic {footer_magic!r} != b'END4'")
    if footer_crc != calc_crc:
        errors.append(f"CRC32 0x{footer_crc:08x} != 0x{calc_crc:08x}")

    frames = []
    formula = {
        "raw_checked": 0,
        "raw_ok": 0,
        "raw_bad": 0,
        "raw_skipped": 0,
        "final_checked": 0,
        "final_ok": 0,
        "final_bad": 0,
        "mismatches": [],
    }
    for fi in range(n_frames):
        fo = HEADER_BYTES + fi * FRAME_BYTES
        (fm, seq, ts, count, row_off, roi_c0, roi_r0, roi_c1, roi_r1,
         roi_flag, K_lens, g_off70, scale_0c, mode6_shift, w2_4e,
         n_win, n_valid_win, lens_pos, lens_tgt, shoot_mode,
         af_subject_mode, h14_frame_id) = struct.unpack_from(FH_FMT, data, fo)
        fh = {
            "magic": fm.decode("latin1"),
            "seq": seq,
            "ts_24mhz": ts,
            "count": count,
            "row_off": row_off,
            "roi_c0": roi_c0,
            "roi_r0": roi_r0,
            "roi_c1": roi_c1,
            "roi_r1": roi_r1,
            "roi_flag": roi_flag,
            "K_lens": K_lens,
            "g_off70": g_off70,
            "scale_0c": scale_0c,
            "mode6_shift": mode6_shift,
            "w2_4e": w2_4e,
            "n_win": n_win,
            "n_valid_win": n_valid_win,
            "lens_pos": lens_pos,
            "lens_tgt": lens_tgt,
            "shoot_mode": shoot_mode,
            "af_subject_mode": af_subject_mode,
            "h14_frame_id": h14_frame_id,
        }
        if fm != b"FR84":
            errors.append(f"frame {fi} magic {fm!r}")
        if seq != fi:
            errors.append(f"frame {fi} seq {seq}")
        if n_win > WINDOWS:
            errors.append(f"frame {fi} n_win {n_win} > {WINDOWS}")
        if n_valid_win > n_win:
            errors.append(f"frame {fi} n_valid_win {n_valid_win} > n_win")
        if not (1 <= count <= 493):
            errors.append(f"frame {fi} count {count}")

        windows = []
        valid_seen = 0
        for wi in range(WINDOWS):
            wo = fo + FRAME_HEADER + wi * WIN_BYTES
            if wi >= n_win:
                raw_win = data[wo:wo + WIN_BYTES]
                if any(raw_win):
                    errors.append(f"frame {fi} unused window {wi} not zero")
                windows.append(None)
                continue
            vals = struct.unpack_from(WIN_META_FMT, data, wo)
            (k, grid_idx, col, row, mode, match_type, state_d, pad0,
             e_flags, shift_gain_54, K_LR, K_L, K_R, K_ch, disparity_q8,
             offset_10, raw_defocus_c0, lin_defocus_14, field_curv_4c,
             final_A, B_340) = vals
            L = list(struct.unpack_from("<65i", data, wo + 60))
            R = list(struct.unpack_from("<65i", data, wo + 320))
            if pad0 != 0:
                errors.append(f"frame {fi} win {wi} pad0 {pad0}")
            if state_d < 3:
                valid_seen += 1
            wd = {
                "k": k,
                "grid_idx": grid_idx,
                "col": col,
                "row": row,
                "mode": mode,
                "match_type": match_type,
                "state_D": state_d,
                "pad0": pad0,
                "E_flags": e_flags,
                "shift_gain_54": shift_gain_54,
                "K_LR": K_LR,
                "K_L": K_L,
                "K_R": K_R,
                "K_ch": K_ch,
                "disparity_q8": disparity_q8,
                "offset_10": offset_10,
                "raw_defocus_c0": raw_defocus_c0,
                "lin_defocus_14": lin_defocus_14,
                "field_curv_4c": field_curv_4c,
                "final_A": final_A,
                "B_340": B_340,
                "L": L,
                "R": R,
            }
            windows.append(wd)

            # Nikon final_A cross-check (0x40DF33F8..0x40DF3414).
            formula["final_checked"] += 1
            if lin_defocus_14 == INT32_MAX:
                exp_final = INT32_MAX
            else:
                exp_final = s32(lin_defocus_14 + field_curv_4c + g_off70)
            if exp_final == final_A:
                formula["final_ok"] += 1
            else:
                formula["final_bad"] += 1
                formula["mismatches"].append({
                    "frame": fi, "window": wi, "kind": "final_A",
                    "k": k, "got": final_A, "expected": exp_final,
                })

            # Nikon raw defocus cross-check (0x40DF9538, modes 2/4/6).
            if (disparity_q8 == INVALID_DISPARITY or
                    mode not in (2, 4, 6)):
                formula["raw_skipped"] += 1
            else:
                exp_raw = compute_raw_defocus(
                    mode, disparity_q8, offset_10, K_ch, K_lens,
                    scale_0c, mode6_shift)
                formula["raw_checked"] += 1
                if exp_raw == raw_defocus_c0:
                    formula["raw_ok"] += 1
                else:
                    formula["raw_bad"] += 1
                    formula["mismatches"].append({
                        "frame": fi, "window": wi, "kind": "raw_defocus",
                        "k": k, "mode": mode,
                        "got": raw_defocus_c0, "expected": exp_raw,
                    })

        if valid_seen != n_valid_win:
            errors.append(
                f"frame {fi} n_valid_win {n_valid_win} != counted {valid_seen}")
        frames.append({"header": fh, "windows": windows})

    if frames:
        if first_ts != frames[0]["header"]["ts_24mhz"]:
            errors.append("file first_ts != frame 0 ts")
        if last_ts != frames[-1]["header"]["ts_24mhz"]:
            errors.append("file last_ts != last frame ts")

    if formula["raw_bad"] or formula["final_bad"]:
        errors.append(
            f"Nikon formula cross-check mismatches: raw_bad={formula['raw_bad']} "
            f"final_bad={formula['final_bad']}")

    return {
        "header": header,
        "crc32": {
            "footer_magic": footer_magic.decode("latin1"),
            "footer_crc": footer_crc,
            "calc_crc": calc_crc,
            "ok": crc_ok,
        },
        "frames": frames,
        "formula_crosscheck": formula,
        "errors": errors,
        "ok": not errors,
    }


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("file", type=pathlib.Path)
    ap.add_argument("--json", type=pathlib.Path, default=None)
    ns = ap.parse_args(argv[1:])

    raw = ns.file.read_bytes()
    rep = decode_file(raw)
    hdr = rep["header"]
    fc = rep["formula_crosscheck"]
    print(f"NPD1 file={ns.file} bytes={len(raw)} idx={hdr['file_idx']} "
          f"frames={hdr['n_frames']} cntfrq={hdr['cntfrq']} "
          f"h14_hits={hdr['total_h14_hits']} "
          f"captured={hdr['total_captured']} busy={hdr['dropped_busy']}")
    if hdr["version"] >= 2:
        print(f"NPD1 v2 lens: f_num_q8={hdr['f_num_q8']} "
              f"(f/{hdr['f_num']:.2f}) mount_prop=0x{hdr['mount_prop']:08x} "
              f"(mount2c=0x{hdr['mount2c']:04x} prop44=0x{hdr['prop44']:04x}) "
              f"cap_flags=0x{hdr['cap_flags']:04x} "
              f"[{','.join(hdr['cap_flag_names'])}]")
        f0 = rep["frames"][0]["header"] if rep["frames"] else None
        if f0:
            print(f"  frame0 live_encoder={f0['lens_pos']} "
                  f"live_target={f0['lens_tgt']}")
    print(f"CRC32 {'OK' if rep['crc32']['ok'] else 'FAIL'} "
          f"stored=0x{rep['crc32']['footer_crc']:08x} "
          f"calc=0x{rep['crc32']['calc_crc']:08x}")
    print(f"Nikon formula cross-check "
          f"{'PASS' if not (fc['raw_bad'] or fc['final_bad']) else 'FAIL'} "
          f"raw={fc['raw_ok']}/{fc['raw_checked']} (skipped "
          f"{fc['raw_skipped']}) final={fc['final_ok']}/{fc['final_checked']}")
    if rep["errors"]:
        for e in rep["errors"][:20]:
            print(f"ERROR: {e}")
    if ns.json is not None:
        ns.json.parent.mkdir(parents=True, exist_ok=True)
        ns.json.write_text(json.dumps(rep, indent=2) + "\n",
                           encoding="utf-8")
    ok = rep["ok"]
    print(f"Z8NPD {ns.file.name} {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
