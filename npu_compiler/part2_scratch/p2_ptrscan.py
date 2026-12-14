"""p2_ptrscan.py - find pointer tables / split immediates referencing .data.external
tables from CEVA code and internal data.

1) scan every PROGBITS byte for u32 values in [0x421F0000, 0x4223F9C0) (the
   .data.external VA window) and report file offset + owning symbol.
2) scan .text for adjacent 16-bit halves (hi,lo) / (lo,hi) of each table VA that
   would indicate a 2-instruction immediate build (CEVA movi/movh style).
"""
import os
import struct
from collections import defaultdict

import p2_elf

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "tables_dump.txt")
L = []


def P(s=""):
    L.append(s)


def main():
    d = p2_elf.data()
    e = p2_elf.parse()
    secs = e["secs"]
    syms = e["syms"]
    syms_va = sorted([s for s in syms if s["typ"] == 2 and s["size"]],
                     key=lambda s: s["val"])
    data = [s for s in secs if s["nm"] == ".data.external"][0]
    dlo, dhi = data["addr"], data["addr"] + data["size"]

    P("")
    P("#" * 100)
    P("# SECTION E - pointer scan for .data.external table references")
    P("# .data.external VA window = [0x%08X, 0x%08X)" % (dlo, dhi))
    P("#" * 100)

    for sec in secs:
        if sec["typ"] != 1 or sec["size"] < 8 or sec["nm"].startswith(".strtab"):
            continue
        base = p2_elf.ELF_BASE + sec["off"]
        blob = d[base:base + sec["size"]]
        hits = []
        for i in range(0, len(blob) - 3, 4):  # 4-aligned only
            v = struct.unpack_from("<I", blob, i)[0]
            if dlo <= v < dhi:
                hits.append((i, v))
        if not hits:
            continue
        P("")
        P("-- section %s (VA 0x%08X..0x%08X) : %d aligned u32 pointers into .data.external"
          % (sec["nm"], sec["addr"], sec["addr"] + sec["size"], len(hits)))
        for off, v in hits[:200]:
            rva = sec["addr"] + off
            tgt = [t for t in syms if t["val"] == v and t["shndx"] == 11]
            P("   VA 0x%08X (file 0x%X) -> 0x%08X  %s"
              % (rva, base + off, v,
                 ("=" + tgt[0]["nm"]) if tgt else "(mid-symbol)"))
        if len(hits) > 200:
            P("   ... %d more" % (len(hits) - 200))

    # split immediates in .text
    P("")
    P("-- adjacent 16-bit halves of table VAs inside .text (2-word immediate build) --")
    txt = [s for s in secs if s["nm"] == ".text"][0]
    base = p2_elf.ELF_BASE + txt["off"]
    blob = d[base:base + txt["size"]]
    words = struct.unpack_from("<%dH" % (len(blob) // 2), blob, 0)
    for name, va in [("animal.AnchorBox", 0x421F1794),
                     ("animal.ClassEffectiveTh", 0x421F17A8),
                     ("animal.Cv", 0x421F17DC),
                     ("animal.CvIndex", 0x421FD35C),
                     ("vehicle.AnchorBox", 0x421FD374),
                     ("vehicle.Cv", 0x421FD3B4),
                     ("vehicle.CvIndex", 0x4221C7B4)]:
        hi, lo = va >> 16, va & 0xFFFF
        pats = [(hi, lo), (lo, hi)]
        found = []
        for i in range(len(words) - 1):
            if (words[i], words[i + 1]) in pats:
                found.append(txt["addr"] + i * 2)
        P("  %-24s 0x%08X  adjacent-half hits: %d %s"
          % (name, va, len(found), ["0x%X" % f for f in found[:8]]))

    with open(OUT, "a", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
