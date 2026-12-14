"""p2_registry.py - dump the ARM-side 9-entry model-ID registry (outside ELF3) and
the ELF3 framework dispatch table reference, for the "third network path" question.

Registry: VA 0xA02813330 = file 0x4B1E330 (DATA_VA 0xA02808000 / DATA_OFF 0x4B13000).
Records: 20 B = {u32 model_id, u32 mode, u32 3, u32 index, u32 0}.
"""
import os
import struct

import p2_elf

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "tables_dump.txt")
REG = 0x4B1E330
L = []


def main():
    d = p2_elf.data()
    L.append("")
    L.append("#" * 100)
    L.append("# SECTION J - ARM-side model registry @ file 0x%X (VA 0xA02813330)" % REG)
    L.append("#" * 100)
    for i in range(12):
        r = struct.unpack_from("<5I", d, REG + i * 20)
        L.append("  [%d] model_id=%-4d mode=%-2d const3=%-2d index=%-4d zero=%-2d  %s"
                 % (i, r[0], r[1], r[2], r[3], r[4],
                    " ".join("%02X" % c for c in d[REG + i * 20:REG + i * 20 + 20])))
    with open(OUT, "a", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
