"""p2_funcimm.py - look for table-address immediates inside the postprocess functions.

Two addressing hypotheses are tested for CEVA code:
  H1  32-bit absolute: the u32 VA appears literally in .text (already refuted by p2_ptrscan)
  H2  base+16-bit offset: a 16-bit word equal to (VA & 0xFFFF) appears inside the
      function, with the high half (0x421F / 0x4221) loaded once via movih.
This script counts 16-bit word matches inside each function and prints their
instruction offsets + surrounding 8 words, so the pattern can be judged from bytes.
"""
import os
import struct
from collections import Counter

import p2_elf

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "tables_dump.txt")
L = []


def P(s=""):
    L.append(s)


FUNCS = [
    ("CAnimalDetectionPostprocess_Main", 0x41D147A0, 0x11DA),
    ("CVehicleDetectionPostprocess_Main", 0x41D17B40, 0x14DE),
    ("CAnimalDetection_Initialize", 0x41D13660, 0x1BC),
    ("CAnimalDetection_SetOutputDataBuffer", 0x41D139E0, 0x4AA),
    ("CVehicleDetection_Initialize", 0x41D16AA0, 0x1B8),
    ("CVehicleDetection_SetOutputDataBuffer", 0x41D16DE0, 0x484),
    ("CMdcskNp_Initialize", 0x41D15F20, 0x2A8),
    ("CMdcskNp_SetOutputDataBuffer", 0x41D163C0, 0x2FA),
    ("CMdcskNp_Release", 0x41D161E0, 0x1C2),
    ("MathXM6DecodeBoundingBoxes<true>", 0x41FB3320, 0x504),
    ("MathXM6DecodeBoundingBoxes<false>", 0x41FB3840, 0x78C),
    ("decodeBoundingBoxes", 0x41E6ED00, 0x3EC),
    ("nmsVecC", 0x41FB49E0, 0x95E),
    ("MathXM6DetectionOutputNmsVec", 0x41FB3FE0, 0x9E8),
    ("DetectionOutputLayer::forward", 0x41DE29E0, 0x4C04),
]

IMMS = {
    0x1788: "animal.OutmapSet", 0x1794: "animal.AnchorBox", 0x17A4: "animal.AnchorNo",
    0x17A8: "animal.ClassEffectiveTh", 0x17BC: "animal.ClassReferenceTh",
    0x17D0: "animal.Threshold", 0x17DC: "animal.Cv", 0xD35C: "animal.CvIndex",
    0xD374: "vehicle.AnchorBox", 0xD384: "vehicle.AnchorNo", 0xD388: "vehicle.ClassEffectiveTh",
    0xD398: "vehicle.ClassReferenceTh", 0xD3A8: "vehicle.Threshold", 0xD3B4: "vehicle.Cv",
    0xC7B4: "vehicle.CvIndex", 0xC7FC: "vehicle.OutmapSet",
    0x421F: "HI animal window", 0x4221: "HI vehicle-CvIndex window", 0x4222: "HI",
}


def main():
    d = p2_elf.data()
    P("")
    P("#" * 100)
    P("# SECTION F - 16-bit immediate scan inside postprocess functions (base+offset hypothesis)")
    P("#" * 100)
    for name, va, sz in FUNCS:
        off, sec = p2_elf.va2off(va)
        blob = d[off:off + sz]
        words = struct.unpack_from("<%dH" % (len(blob) // 2), blob, 0)
        cnt = Counter(w for w in words if w in IMMS)
        P("")
        P("-- %s  VA=0x%08X..0x%08X size=%d words=%d" % (name, va, va + sz, sz, len(words)))
        if not cnt:
            P("   (none of the table 16-bit halves occur)")
            continue
        for w, c in sorted(cnt.items(), key=lambda kv: -kv[1]):
            P("   imm 0x%04X (%s) x%d at word-offsets %s"
              % (w, IMMS[w], c, [hex(i) for i in [j for j, x in enumerate(words) if x == w][:10]]))
        # context for the most interesting (postprocess table lows)
        for w in IMMS:
            if w in cnt and 0x1700 <= w <= 0x17FF or w in (0xD35C, 0xD374, 0xD3B4, 0xC7B4):
                idxs = [j for j, x in enumerate(words) if x == w]
                for j in idxs[:4]:
                    a = max(0, j - 6)
                    b = min(len(words), j + 7)
                    P("   ctx for 0x%04X at word %d (VA 0x%X): %s"
                      % (w, j, va + j * 2, " ".join("%04X" % x for x in words[a:b])))
    with open(OUT, "a", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
