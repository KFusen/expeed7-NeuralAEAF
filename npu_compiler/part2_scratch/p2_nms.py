"""p2_nms.py - evidence gathering for the NMS question.

- byte-level similarity between nmsVecC / MathXM6DetectionOutputNmsVec / nmsIs
- the two per-network comparators
- the exact bytes + context of the two CompareTmpBoxProbScore functions
- census of *DetectionApi / *Postprocess_Main / *Api symbols (third-path check)
"""
import os
import struct

import p2_elf

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "tables_dump.txt")
L = []


def P(s=""):
    L.append(s)


def bytes_at(va, n):
    off, _ = p2_elf.va2off(va)
    return p2_elf.data()[off:off + n]


def similarity(a, b):
    n = min(len(a), len(b))
    same = sum(1 for i in range(n) if a[i] == b[i])
    # 4-byte word equality is more meaningful for VLIW code
    wa = struct.unpack_from("<%dI" % (n // 4), a, 0)
    wb = struct.unpack_from("<%dI" % (n // 4), b, 0)
    ws = sum(1 for x, y in zip(wa, wb) if x == y)
    return same, n, ws, len(wa)


def main():
    d = p2_elf.data()
    e = p2_elf.parse()
    syms = e["syms"]
    P("")
    P("#" * 100)
    P("# SECTION I - NMS evidence")
    P("#" * 100)

    funcs = [("nmsVecC", 0x41FB49E0, 0x95E),
             ("MathXM6DetectionOutputNmsVec", 0x41FB3FE0, 0x9E8),
             ("nmsIs<short>", 0x41EA09E0, 0x3A2),
             ("nmsIs<short>_mdcsk", 0x41E70380, 0x2DE),
             ("nmsReorder", 0x41EA0DA0, 0x1FA),
             ("PCNmsReorder", 0x41EA0FA0, 0x8),
             ("AnimalCmp", 0x41D15980, 0x1A),
             ("VehicleCmp", 0x41D19020, 0x1A)]
    P("")
    P("-- function sizes (from .symtab) --")
    for nm, va, sz in funcs:
        P("  0x%08X 0x%06X %s" % (va, sz, nm))
    P("")
    P("-- pairwise byte similarity (identical bytes / min length ; identical u32 words) --")
    blobs = [(nm, bytes_at(va, sz)) for nm, va, sz in funcs]
    for i in range(len(blobs)):
        for j in range(i + 1, len(blobs)):
            s, n, ws, wn = similarity(blobs[i][1], blobs[j][1])
            if s > 0:
                P("  %-30s vs %-30s  bytes %5d/%5d (%.1f%%)  words %4d/%4d (%.1f%%)"
                  % (blobs[i][0], blobs[j][0], s, n, 100.0 * s / n, ws, wn,
                     100.0 * ws / wn))
    P("")
    P("-- exact bytes: animal comparator 0x41D15980 (0x1A B) --")
    b = bytes_at(0x41D15980, 0x1A)
    P("   " + " ".join("%02X" % c for c in b))
    P("-- exact bytes: vehicle comparator 0x41D19020 (0x1A B) --")
    b2 = bytes_at(0x41D19020, 0x1A)
    P("   " + " ".join("%02X" % c for c in b2))
    P("   identical: %s" % (b == b2))
    P("")
    P("-- first 96 bytes of nmsVecC --")
    b = bytes_at(0x41FB49E0, 96)
    for i in range(0, len(b), 16):
        P("   0x%08X  %s" % (0x41FB49E0 + i, " ".join("%02X" % c for c in b[i:i + 16])))
    P("-- first 96 bytes of MathXM6DetectionOutputNmsVec --")
    b = bytes_at(0x41FB3FE0, 96)
    for i in range(0, len(b), 16):
        P("   0x%08X  %s" % (0x41FB3FE0 + i, " ".join("%02X" % c for c in b[i:i + 16])))

    P("")
    P("-- third-path census: every *Api / *_Main / *Postprocess / MdcskNp symbol --")
    for s in sorted(syms, key=lambda s: s["val"]):
        nm = s["nm"]
        if not nm or s["shndx"] == 0:
            continue
        if ("Api" in nm and s["typ"] == 2) or nm.endswith("_Main") or \
           "Postprocess" in nm or "MdcskNp" in nm or "PostProcess" in nm:
            P("   0x%08X 0x%06X typ=%d %s" % (s["val"], s["size"], s["typ"], nm))

    P("")
    P("-- NP2K / inference-ish symbols in ELF3 (candidate third network) --")
    for pat in ("Inference", "NP2K", "CdnnNetwork_", "Cnn", "CNN"):
        got = [s for s in syms if s["nm"] and pat in s["nm"] and s["typ"] == 2]
        P("   %-14s %d : %s" % (pat, len(got), ", ".join(s["nm"] for s in got[:8])))

    with open(OUT, "a", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
