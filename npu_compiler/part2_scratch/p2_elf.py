"""Part 2 ELF3 helper: parse embedded CEVA ELF3 (ELF32, e_machine=0xF5) from stock firmware.

ELF3 base file offset 0x1635120, ends 0x1BB0E28 (per task brief / partA findings).
VA -> file offset: file_off = ELF_BASE + sh_offset + (VA - sh_addr)

Read-only inputs; all outputs go under part2_scratch/.
"""
import os
import struct

HERE = os.path.dirname(os.path.abspath(__file__))
BIN = os.path.abspath(os.path.join(
    HERE, "..", "..", "z8_probe", ".re_cache", "main-stock.bin"))
ELF_BASE = 0x1635120
ELF_END = 0x1BB0E28

_DATA = None


def data():
    global _DATA
    if _DATA is None:
        with open(BIN, "rb") as f:
            _DATA = f.read()
    return _DATA


def parse():
    d = data()
    hdr = d[ELF_BASE:ELF_BASE + 52]
    (e_ident, e_type, e_machine, e_version, e_entry, e_phoff, e_shoff,
     e_flags, e_ehsize, e_phentsize, e_phnum, e_shentsize, e_shnum,
     e_shstrndx) = struct.unpack("<16sHHIIIIIHHHHHH", hdr)
    assert e_machine == 0xF5, hex(e_machine)
    secs = []
    for i in range(e_shnum):
        o = ELF_BASE + e_shoff + i * e_shentsize
        (name, typ, flags, addr, offset, size, link, info, align,
         entsize) = struct.unpack("<IIIIIIIIII", d[o:o + 40])
        secs.append(dict(i=i, nameoff=name, typ=typ, flags=flags, addr=addr,
                         off=offset, size=size, link=link, info=info,
                         align=align, entsize=entsize))
    shstr = secs[e_shstrndx]

    def cstr(absoff):
        e = d.index(b"\0", absoff)
        return d[absoff:e].decode("latin1")

    for s in secs:
        s["nm"] = cstr(ELF_BASE + shstr["off"] + s["nameoff"]) if s["nameoff"] else ""
    symtab = secs[17]
    strtab = secs[18]
    strbase = ELF_BASE + strtab["off"]
    strend = strbase + strtab["size"]

    def strz(off):
        p = strbase + off
        if p >= strend:
            return "<BAD:%x>" % off
        e = d.find(b"\0", p, strend)
        if e < 0:
            return "<NONUL:%x>" % off
        return d[p:e].decode("latin1", "replace")

    syms = []
    n = symtab["size"] // 16
    base = ELF_BASE + symtab["off"]
    for i in range(n):
        o = base + i * 16
        nm, val, sz, info, other, shndx = struct.unpack("<IIIBBH", d[o:o + 16])
        syms.append(dict(i=i, nm=strz(nm) if nm else "", nameoff=nm, val=val,
                         size=sz, info=info, bind=info >> 4, typ=info & 0xF,
                         other=other, shndx=shndx))
    return dict(secs=secs, syms=syms, ehdr=dict(e_shoff=e_shoff,
                                              e_shnum=e_shnum,
                                              e_shstrndx=e_shstrndx))


def va2off(va, secs=None):
    """Map an ELF3 link-time VA to an absolute file offset in main-stock.bin."""
    if secs is None:
        secs = parse()["secs"]
    for s in secs:
        if s["addr"] and s["addr"] <= va < s["addr"] + s["size"] and s["typ"] != 8:
            return ELF_BASE + s["off"] + (va - s["addr"]), s
    return None, None


def read_va(va, n, secs=None):
    off, s = va2off(va, secs)
    if off is None:
        raise ValueError("VA 0x%X not mapped" % va)
    if va + n > s["addr"] + s["size"]:
        raise ValueError("VA 0x%X + %d crosses section %s end" % (va, n, s["nm"]))
    return data()[off:off + n], off, s


def sec_by_name(name, secs=None):
    if secs is None:
        secs = parse()["secs"]
    for s in secs:
        if s["nm"] == name:
            return s
    return None
