"""p2_tables.py - dump raw bytes of every cAnimal/cVehicleDetectionPostprocess_* table
and decode them under int16/uint16/int32/float32 hypotheses.

Appends section B.. to tables_dump.txt. All reads via p2_elf.va2off (read-only input).
"""
import json
import os
import struct

import numpy as np

import p2_elf

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "tables_dump.txt")
SYMS = os.path.join(HERE, "syms.json")

TABLES = [
    ("animal", "_ZZL47CAnimalDetectionPostProcess_DetectBoundingBoxesP36tagAnimalDetectionPostprocess_BufferE43cAnimalDetectionPostprocess_OutmapSet_Table", 0x421F1788, 0x0C),
    ("animal", "cAnimalDetectionPostprocess_AnchorBox_Table", 0x421F1794, 0x10),
    ("animal", "cAnimalDetectionPostprocess_AnchorNo_Table", 0x421F17A4, 0x04),
    ("animal", "cAnimalDetectionPostprocess_ClassEffectiveTh_Table", 0x421F17A8, 0x14),
    ("animal", "cAnimalDetectionPostprocess_ClassReferenceTh_Table", 0x421F17BC, 0x14),
    ("animal", "cAnimalDetectionPostprocess_Threshold_Table", 0x421F17D0, 0x0C),
    ("animal", "cAnimalDetectionPostprocess_Cv_Table", 0x421F17DC, 0xBB80),
    ("animal", "cAnimalDetectionPostprocess_CvIndex_Table", 0x421FD35C, 0x18),
    ("vehicle", "cVehicleDetectionPostprocess_AnchorBox_Table", 0x421FD374, 0x10),
    ("vehicle", "cVehicleDetectionPostprocess_AnchorNo_Table", 0x421FD384, 0x04),
    ("vehicle", "cVehicleDetectionPostprocess_ClassEffectiveTh_Table", 0x421FD388, 0x10),
    ("vehicle", "cVehicleDetectionPostprocess_ClassReferenceTh_Table", 0x421FD398, 0x10),
    ("vehicle", "cVehicleDetectionPostprocess_Threshold_Table", 0x421FD3A8, 0x0C),
    ("vehicle", "cVehicleDetectionPostprocess_Cv_Table", 0x421FD3B4, 0x1F400),
    ("vehicle", "cVehicleDetectionPostprocess_CvIndex_Table", 0x4221C7B4, 0x40),
    ("vehicle", "_ZZL48CVehicleDetectionPostProcess_DetectBoundingBoxesP37tagVehicleDetectionPostprocess_BufferE44cVehicleDetectionPostprocess_OutmapSet_Table", 0x4221C7FC, 0x0C),
]


def hexdump(b, base_va, width=16):
    out = []
    for i in range(0, len(b), width):
        chunk = b[i:i + width]
        hx = " ".join("%02X" % c for c in chunk)
        asc = "".join(chr(c) if 32 <= c < 127 else "." for c in chunk)
        out.append("  VA 0x%08X  %-*s  |%s|" % (base_va + i, width * 3 - 1, hx, asc))
    return out


def decode_all(b, va):
    """Return list of (label, per-element list) for common dtypes."""
    res = []
    for tag, dt, esz in (("int16", "<i2", 2), ("uint16", "<u2", 2),
                         ("int32", "<i4", 4), ("float32", "<f4", 4),
                         ("uint8", "u1", 1)):
        if len(b) % esz:
            continue
        a = np.frombuffer(b, dtype=dt)
        res.append((tag, a))
    return res


def find_period(a):
    """Smallest p such that a[i] == a[i+p] for all i (as far as possible)."""
    n = len(a)
    best = None
    for p in range(1, min(n, 4096)):
        if n <= p:
            break
        if n - p < 4:
            break
        if np.array_equal(a[:-p], a[p:]):
            best = p
            break
    return best


def describe(a):
    if a.dtype.kind == "f":
        finite = a[np.isfinite(a)]
        if finite.size == 0:
            return "all non-finite"
        return "min=%.9g max=%.9g mean=%.9g nuniq=%d" % (
            finite.min(), finite.max(), finite.mean(), len(np.unique(finite)))
    return "min=%d max=%d nuniq=%d sum=%d" % (
        int(a.min()), int(a.max()), len(np.unique(a)), int(a.sum()))


def main():
    d = p2_elf.data()
    secs = p2_elf.parse()["secs"]
    L = []
    L.append("")
    L.append("=" * 100)
    L.append("PART 2 TABLE DUMPS - exact raw bytes + decoder hypotheses")
    L.append("VA->file: file = 0x%X + sh_offset + (VA - sh_addr); .data.external sh_addr=0x%X sh_offset=0x%X"
             % (p2_elf.ELF_BASE,
                p2_elf.sec_by_name(".data.external", secs)["addr"],
                p2_elf.sec_by_name(".data.external", secs)["off"]))
    L.append("=" * 100)
    for fam, nm, va, sz in TABLES:
        b = d[p2_elf.va2off(va, secs)[0]:p2_elf.va2off(va, secs)[0] + sz]
        off, s = p2_elf.va2off(va, secs)
        L.append("")
        L.append("#" * 100)
        L.append("# %s  %s" % (fam.upper(), nm))
        L.append("# VA=0x%08X size=%d (0x%X) section=%s file_off=0x%X..0x%X"
                 % (va, sz, sz, s["nm"], off, off + sz))
        L.append("#" * 100)
        # hexdump capped for huge tables
        if sz <= 256:
            L += hexdump(b, va, 16)
        else:
            L += hexdump(b[:128], va, 16)
            L.append("  ... [%d bytes omitted] ..." % (sz - 256))
            L += hexdump(b[-128:], va + sz - 128, 16)
        L.append("")
        L.append("  --- decoders ---")
        for tag, a in decode_all(b, va):
            L.append("  %-8s n=%-7d %s" % (tag, len(a), describe(a)))
            # period for integer/small tables only (cheap)
            if len(a) <= 30000:
                p = find_period(a)
                L.append("           period=%s" % p)
        L.append("  --- first/last 64 values for each dtype ---")
        for tag, a in decode_all(b, va):
            L.append("  %s first64: %s" % (tag, list(map(lambda x: float(x) if a.dtype.kind == 'f' else int(x), a[:64]))))
            L.append("  %s last64 : %s" % (tag, list(map(lambda x: float(x) if a.dtype.kind == 'f' else int(x), a[-64:]))))
    with open(OUT, "a", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("appended", len(L), "lines to", OUT)


if __name__ == "__main__":
    main()
