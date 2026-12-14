"""p2_xref.py - find code/data references to the postprocess table VAs inside ELF3.

CEVA is VLIW; we do NOT decode mnemonics. We only look for the raw VA appearing as
a 32-bit little-endian literal (literal-pool load) or as 16-bit halves (movi/ori
immediate pairs) anywhere in ELF3 .text / .data.internal, and print the containing
symbol + byte context.
"""
import os
import struct

import p2_elf

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "tables_dump.txt")

VAS = [
    ("animal.OutmapSet", 0x421F1788),
    ("animal.AnchorBox", 0x421F1794),
    ("animal.AnchorNo", 0x421F17A4),
    ("animal.ClassEffectiveTh", 0x421F17A8),
    ("animal.ClassReferenceTh", 0x421F17BC),
    ("animal.Threshold", 0x421F17D0),
    ("animal.Cv", 0x421F17DC),
    ("animal.CvIndex", 0x421FD35C),
    ("vehicle.AnchorBox", 0x421FD374),
    ("vehicle.AnchorNo", 0x421FD384),
    ("vehicle.ClassEffectiveTh", 0x421FD388),
    ("vehicle.ClassReferenceTh", 0x421FD398),
    ("vehicle.Threshold", 0x421FD3A8),
    ("vehicle.Cv", 0x421FD3B4),
    ("vehicle.CvIndex", 0x4221C7B4),
    ("vehicle.OutmapSet", 0x4221C7FC),
    ("MathXM6DecodeBoundingBoxes<true>", 0x41FB3320),
    ("MathXM6DecodeBoundingBoxes<false>", 0x41FB3840),
    ("nmsVecC", 0x41FB49E0),
    ("MathXM6DetectionOutputNmsVec", 0x41FB3FE0),
    ("AnimalMain", 0x41D147A0),
    ("VehicleMain", 0x41D17B40),
    ("CMdcskNp_Initialize", 0x41D15F20),
    ("CMdcskNp_SetOutputDataBuffer", 0x41D163C0),
    ("CMdcskNp_Release", 0x41D161E0),
]


def main():
    d = p2_elf.data()
    secs = p2_elf.parse()["secs"]
    syms = p2_elf.parse()["syms"]
    textlo = min(s["addr"] for s in secs if s["typ"] == 1 and s["addr"] and s["nm"].startswith(".text"))
    texthi = max(s["addr"] + s["size"] for s in secs if s["typ"] == 1 and s["addr"] and s["nm"].startswith(".text"))
    syms_va = sorted([s for s in syms if s["typ"] == 2 and s["size"]], key=lambda s: s["val"])

    def owner(va):
        lo, hi = 0, len(syms_va) - 1
        best = None
        for s in syms_va:
            if s["val"] <= va < s["val"] + s["size"]:
                best = s
        return best

    L = []
    L.append("")
    L.append("#" * 100)
    L.append("# SECTION D - raw VA references inside ELF3 (literal / immediate scan)")
    L.append("# .text range 0x%X..0x%X" % (textlo, texthi))
    L.append("#" * 100)
    for name, va in VAS:
        L.append("")
        L.append("### %s  VA=0x%08X" % (name, va))
        for pat, tag in ((struct.pack("<I", va), "u32le"),):
            i = 0
            hits = []
            while True:
                i = d.find(pat, i)
                if i < 0:
                    break
                hits.append(i)
                i += 1
            L.append("  literal %s occurrences (whole file): %d" % (tag, len(hits)))
            for h in hits[:12]:
                vb = p2_elf.ELF_BASE
                # what ELF3 VA is this?
                f = None
                for s in secs:
                    if s["typ"] in (1, 2, 3, 8) and s["size"] and s["off"] and s["addr"] is not None:
                        pass
                # invert: find section whose file range contains h
                sec = None
                for s in secs:
                    if s["size"] and s["typ"] != 2 and s["typ"] != 3:
                        lo = p2_elf.ELF_BASE + s["off"]
                        hi = lo + s["size"]
                        if lo <= h < hi:
                            sec = s
                            break
                if sec:
                    rva = sec["addr"] + (h - (p2_elf.ELF_BASE + sec["off"]))
                    ow = owner(rva)
                    L.append("    file 0x%X  %s VA 0x%08X  owner=%s+0x%X"
                             % (h, sec["nm"], rva,
                                ow["nm"] if ow else "?", rva - ow["val"] if ow else 0))
                else:
                    L.append("    file 0x%X  (outside mapped sections)" % h)
        # 16-bit halves
        lo16 = va & 0xFFFF
        hi16 = (va >> 16) & 0xFFFF
        for val, tag in ((lo16, "lo16=0x%04X" % lo16), (hi16, "hi16=0x%04X" % hi16)):
            pat = struct.pack("<H", val)
            cnt = d.count(pat)
            L.append("  %s occurrences: %d (not conclusive alone)" % (tag, cnt))
    with open(OUT, "a", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
