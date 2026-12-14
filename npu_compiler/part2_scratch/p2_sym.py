"""p2_sym.py - enumerate ELF3 symbols matching the Part-2 keyword set.

Emits tables_dump.txt section A (symbol census) and a machine-readable
syms.json for the table decoder.
"""
import json
import os
import re
import sys

import p2_elf

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "tables_dump.txt")
JSON = os.path.join(HERE, "syms.json")

KW = ["AnimalDetection", "VehicleDetection", "Cv_", "Anchor", "Class", "Grid",
      "Scale", "Outmap", "Threshold", "Nms", "Box", "MdcskNp", "Detection"]


def secname(s, secs):
    if s["shndx"] == 0:
        return "UNDEF"
    if s["shndx"] == 0xFFF1:
        return "ABS"
    if s["shndx"] < len(secs):
        return secs[s["shndx"]]["nm"]
    return "SHN%d" % s["shndx"]


def main():
    e = p2_elf.parse()
    secs = e["secs"]
    syms = e["syms"]
    lines = []

    def P(s=""):
        lines.append(s)

    P("=" * 100)
    P("PART 2 - ELF3 symbol census (source: main-stock.bin, ELF3 base 0x%X)" % p2_elf.ELF_BASE)
    P("SHA-256 of input asserted by caller: 2b43a31c9de838f84b12416de4348a7004e65be07f853ec56ec2b10f3a8e3853")
    P("ELF32 e_machine=0xF5  e_shoff=0x%X e_shnum=%d e_shstrndx=%d"
      % (e["ehdr"]["e_shoff"], e["ehdr"]["e_shnum"], e["ehdr"]["e_shstrndx"]))
    P("nsyms=%d" % len(syms))
    P("=" * 100)
    P()
    P("--- sections ---")
    for s in secs:
        P("[%2d] %-28s type=%2d addr=0x%08X off=0x%08X size=0x%08X link=%d entsize=%d"
          % (s["i"], s["nm"], s["typ"], s["addr"], s["off"], s["size"],
             s["link"], s["entsize"]))
    P()

    rx = re.compile("|".join(re.escape(k) for k in KW), re.I)
    hits = [s for s in syms if s["nm"] and rx.search(s["nm"])]
    hits.sort(key=lambda s: (s["val"], s["nm"]))
    P("--- keyword hits (%d) ---" % len(hits))
    P("%-6s %-4s %-10s %-10s %-9s %-22s %s"
      % ("#", "typ", "VA", "size", "shndx", "section", "name"))
    for s in hits:
        P("%-6d %-4d 0x%08X 0x%08X %-9d %-22s %s"
          % (s["i"], s["typ"], s["val"], s["size"], s["shndx"],
             secname(s, secs), s["nm"]))
    P()

    # Full grouping of Animal/Vehicle Postprocess symbols regardless of keywords.
    for pref in ("cAnimalDetectionPostprocess", "cVehicleDetectionPostprocess",
                 "CAnimalDetectionPostprocess", "CVehicleDetectionPostprocess",
                 "CAnimalDetection", "CVehicleDetection", "CMdcskNp"):
        g = [s for s in syms if s["nm"].startswith(pref)]
        g.sort(key=lambda s: (s["val"], s["nm"]))
        P("--- prefix %s (%d) ---" % (pref, len(g)))
        for s in g:
            P("0x%08X 0x%08X shndx=%-3d %-24s %s"
              % (s["val"], s["size"], s["shndx"], secname(s, secs), s["nm"]))
        P()

    # strtab census of the table-ish names
    for pat in ("Cv_Table", "CvIndex_Table", "OutmapSet", "AnchorNo", "Grid",
                "Scale", "ClassNum", "ClassEffectiveTh", "ClassRef",
                "AnchorBox", "nmsVecC", "Nms", "Threshold"):
        g = [s for s in syms if pat.lower() in s["nm"].lower()]
        if g:
            P("--- substring %-18s (%d) ---" % (pat, len(g)))
            for s in sorted(g, key=lambda s: s["val"]):
                P("0x%08X 0x%08X shndx=%-3d %-24s %s"
                  % (s["val"], s["size"], s["shndx"], secname(s, secs), s["nm"]))
            P()

    with open(OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    json.dump([{k: s[k] for k in ("i", "nm", "val", "size", "shndx", "typ", "bind")}
               for s in syms], open(JSON, "w"), indent=0)
    print("wrote", OUT, len(lines), "lines;", len(hits), "keyword hits")
    print("wrote", JSON)


if __name__ == "__main__":
    main()
