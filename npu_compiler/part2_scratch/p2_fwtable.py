"""p2_fwtable.py - decode g_NikonDspFrameworkFunctionTable and other ELF3 pointer arrays.

VA 0x4221C808 size 0x100 (64 u32). Each entry is resolved to the nearest symbol.
Also dumps the .data.external bytes immediately around the table cluster at
0x421F1780..0x421F17E0 and 0x4221C7B0..0x4221C810 so the layout is byte-exact.
"""
import os
import struct

import p2_elf

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "tables_dump.txt")
L = []


def P(s=""):
    L.append(s)


def main():
    d = p2_elf.data()
    e = p2_elf.parse()
    syms = e["syms"]
    byname = {}
    for s in syms:
        if s["nm"] and s["val"]:
            byname.setdefault(s["val"], s["nm"])
    funcs = sorted([s for s in syms if s["typ"] == 2 and s["size"]],
                   key=lambda s: s["val"])

    def resolve(v):
        if v in byname:
            return byname[v]
        for s in funcs:
            if s["val"] < v < s["val"] + s["size"]:
                return "%s+0x%X" % (s["nm"], v - s["val"])
        return "?"

    va, sz = 0x4221C808, 0x100
    off, sec = p2_elf.va2off(va)
    blob = d[off:off + sz]
    P("")
    P("#" * 100)
    P("# SECTION H - g_NikonDspFrameworkFunctionTable @ 0x%08X (%d bytes, %d u32)"
      % (va, sz, sz // 4))
    P("#" * 100)
    for i in range(0, sz, 4):
        v = struct.unpack_from("<I", blob, i)[0]
        P("  [0x%02X] VA 0x%08X = 0x%08X  %s" % (i, va + i, v, resolve(v)))
    P("")
    P("-- raw hex --")
    for i in range(0, sz, 16):
        P("  VA 0x%08X  %s" % (va + i, " ".join("%02X" % c for c in blob[i:i + 16])))

    # surrounding layout
    for lo, hi, tag in ((0x421F1780, 0x421F17E4, "animal table cluster"),
                        (0x4221C7A0, 0x4221C820, "vehicle table cluster")):
        off, sec = p2_elf.va2off(lo)
        b = d[off:off + (hi - lo)]
        P("")
        P("-- %s 0x%08X..0x%08X --" % (tag, lo, hi))
        for i in range(0, len(b), 16):
            P("  VA 0x%08X  %s  |%s|"
              % (lo + i, " ".join("%02X" % c for c in b[i:i + 16]),
                 "".join(chr(c) if 32 <= c < 127 else "." for c in b[i:i + 16])))

    # any other named pointer arrays in .data.external: resolve u32 windows
    P("")
    P("-- symbols whose name suggests a table/list and live in .data.external --")
    for s in sorted(syms, key=lambda s: s["val"]):
        if s["shndx"] == 11 and s["typ"] == 1 and any(
                k in s["nm"].lower() for k in ("table", "function", "tab", "_list")):
            P("  0x%08X 0x%06X %s" % (s["val"], s["size"], s["nm"]))
    with open(OUT, "a", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
