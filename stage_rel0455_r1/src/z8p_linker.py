"""Checked AArch64 ELF linker for the Stage 4B probe.

This is a drop-in equivalent of ``repos/NikonFirmwarePatch/z8patch/linker.py``
with one deliberate extension: absolute (``SHN_ABS``) symbols are accepted and
resolved to their ``st_value``.  Stage 4B needs that for the three pinned stock
continuations (``fw_result_resume`` etc.), which are not inside the cave and
therefore cannot be ordinary sections.  The stock linker rejects those symbols
because their section index is not in the placed-section map.

Everything else follows the z8patch rules:

* input must be an AArch64 ET_REL object;
* only allocatable PROGBITS sections are placed; writable or NOBITS sections
  are rejected, so ``.data``/``.bss`` must be empty;
* sections are placed at ``cave`` in ``.text.entry``-first order; sections
  >= 1 KiB keep 16-byte alignment and smaller ones at least 4-byte;
* the entry symbol must resolve exactly to ``cave``;
* supported relocations are the same AArch64 set used by z8patch;
* every relocation must resolve to a placed section or an ABS symbol;
* the result must fit below ``limit``.
"""
import struct


class LinkError(Exception):
    pass


def require(condition, message):
    if not condition:
        raise LinkError(str(message))


SHT_SYMTAB = 2
SHT_RELA = 4
SHF_WRITE = 1
SHF_ALLOC = 2
SHN_ABS = 0xFFF1
SHN_COMMON = 0xFFF2


def _name(names, off):
    end = names.index(0, off)
    return names[off:end].decode("utf-8", "replace")


def link(raw, cave, limit, entry):
    require(raw[:6] == b"\x7fELF\x02\x01", "not an ELF64 little-endian object")
    e_type, e_machine = struct.unpack_from("<HH", raw, 16)
    require(e_type == 1, "not an ET_REL object")
    require(e_machine == 183, "not an AArch64 object")
    shoff = struct.unpack_from("<Q", raw, 40)[0]
    shentsize, shnum, shstrndx = struct.unpack_from("<HHH", raw, 58)
    sections = [struct.unpack_from("<IIQQQQIIQQ", raw, shoff + i * shentsize)
                for i in range(shnum)]
    names = raw[sections[shstrndx][4]:sections[shstrndx][4] + sections[shstrndx][5]]

    def sec_name(s):
        return _name(names, s[0])

    placed = [i for i, s in enumerate(sections)
              if s[2] & SHF_ALLOC and s[5] != 0]
    placed.sort(key=lambda i: (0 if sec_name(sections[i]) == ".text.entry" else 1, i))
    out = bytearray()
    where = {}
    placed_info = []
    for i in placed:
        s = sections[i]
        require(s[1] == 1, ("allocatable section is not PROGBITS", sec_name(s)))
        require(not (s[2] & SHF_WRITE), ("writable section rejected", sec_name(s)))
        # R14: the proven 16-byte alignment is kept for every large section
        # (the hook .text image, the three model blobs, the ABI tables).  The
        # hundreds of small per-function/per-literal sections only need
        # AArch64's 4-byte instruction alignment; packing them at 4 instead of
        # 16 reclaims the cave padding that pushed R14 over the 128 KiB limit.
        alignment = 16 if s[5] >= 1024 else max(4, s[8])
        at = (len(out) + alignment - 1) & -alignment
        out.extend(bytes(at - len(out)))
        where[i] = cave + at
        out.extend(raw[s[4]:s[4] + s[5]])
        placed_info.append({
            "index": i, "name": sec_name(s), "va": cave + at,
            "bytes": s[5], "executable": bool(s[2] & 4),
            "alignment": alignment,
        })
    for i, s in enumerate(sections):
        if s[2] & SHF_ALLOC and s[5] != 0:
            require(i in where, ("unplaced allocatable section", sec_name(s)))

    # Symbol tables (there is normally one after `ld -r`).
    symbols = {}
    undef = []
    for s in sections:
        if s[1] != SHT_SYMTAB:
            continue
        strtab = sections[s[6]]
        strings = raw[strtab[4]:strtab[4] + strtab[5]]
        for at in range(s[4], s[4] + s[5], s[9]):
            nm, info, other, shndx, value, size = struct.unpack_from("<IBBHQQ", raw, at)
            st_type = info & 0xF
            if nm == 0 and shndx == 0:
                continue
            if st_type in (3, 4):  # STT_SECTION / STT_FILE
                continue
            name = _name(strings, nm)
            if name == "":
                # Section symbols and file symbols carry no name; relocations
                # that reference them use st_shndx/st_value directly below.
                continue
            if shndx == SHN_ABS:
                va = value
            elif shndx == 0:
                va = 0
                undef.append(name)
            elif shndx == SHN_COMMON:
                raise LinkError(("common symbol", name))
            elif shndx in where:
                va = where[shndx] + value
            else:
                raise LinkError(("symbol in unplaced section", name))
            if name:
                symbols[name] = {
                    "va": va, "section": shndx, "size": size,
                    "absolute": shndx == SHN_ABS,
                }

    relocations = []
    for s in sections:
        if s[1] != SHT_RELA or s[5] == 0:
            continue
        target = s[7]
        if target not in where:
            continue
        symtab = sections[s[6]]
        sym_strings = raw[sections[symtab[6]][4]:sections[symtab[6]][4] + sections[symtab[6]][5]]
        for at in range(s[4], s[4] + s[5], s[9]):
            off, info, addend = struct.unpack_from("<QQq", raw, at)
            typ, idx = info & 0xFFFFFFFF, info >> 32
            sym_at = symtab[4] + idx * symtab[9]
            nm, sinfo, sother, shndx, value, ssize = struct.unpack_from("<IBBHQQ", raw, sym_at)
            sym_name = _name(sym_strings, nm)
            if shndx == SHN_ABS:
                base = value
            elif shndx in where:
                base = where[shndx] + value
            else:
                raise LinkError(("unresolved symbol", sym_name, shndx))
            p = where[target] + off
            o = p - cave
            require(o + 4 <= len(out), "relocation outside output")
            before = struct.unpack_from("<I", out, o)[0]
            w = before
            if typ in (282, 283):  # JUMP26 / CALL26
                d = base + addend - p
                require(d % 4 == 0 and -(1 << 27) <= d < (1 << 27),
                        ("branch out of range", sym_name, d))
                w = (w & 0xFC000000) | ((d // 4) & 0x03FFFFFF)
            elif typ in (275, 276):
                # ADR_PREL_PG_HI21[_NC]: the instruction encodes the signed
                # *page count* (delta >> 12) in immhi:immlo, not the byte
                # delta.  Stage 4C caught this: the old encoder wrote the byte
                # delta, sending z8_probe_slim_blob to 0x47BA05D0.
                d = ((base + addend) & ~4095) - (p & ~4095)
                require(-(1 << 31) <= d < (1 << 31), ("adrp out of range", sym_name))
                imm = d >> 12
                w = (w & ~0x60FFFFE0) | (((imm & 3) << 29) |
                                         (((imm >> 2) & 0x7FFFF) << 5))
            elif typ == 274:  # ADR_PREL_LO21 (byte offset, ADR encoding)
                d = base + addend - p
                require(-(1 << 20) <= d < (1 << 20), ("adr out of range", sym_name))
                w = (w & ~(0x7FFFF << 5)) | (((d // 4) & 0x7FFFF) << 5)
            elif typ == 277:  # LDST16/32/64_ABS_LO12_NC
                w = (w & ~0x003FFC00) | (((base + addend) & 4095) << 10)
            elif typ in (278, 284, 285, 286, 299):  # ADD_ABS_LO12_NC family
                shift = {278: 0, 284: 1, 285: 2, 286: 3, 299: 4}[typ]
                v = base + addend
                require(v % (1 << shift) == 0, ("misaligned add", sym_name))
                w = (w & ~0x003FFC00) | ((((v & 4095) >> shift) << 10))
            elif typ in (280, 279):  # ADR_PREL_LO21 / ADR_PREL_PG_HI21_NC?
                d = base + addend - p
                require(d % 4 == 0, ("unaligned adr", sym_name))
                if typ == 280:
                    require(-(1 << 20) <= d < (1 << 20), ("adr out of range", sym_name))
                    w = (w & ~(0x7FFFF << 5)) | (((d // 4) & 0x7FFFF) << 5)
                else:
                    require(-(1 << 15) <= d < (1 << 15), ("adr out of range", sym_name))
                    w = (w & ~(0x3FFF << 5)) | (((d // 4) & 0x3FFF) << 5)
            elif typ in (257, 258, 261):  # ABS64 / ABS32 / PREL32
                value_w = (base + addend - p) if typ == 261 else (base + addend)
                if typ == 257:
                    struct.pack_into("<Q", out, o, value_w & 0xFFFFFFFFFFFFFFFF)
                else:
                    struct.pack_into("<I", out, o, value_w & 0xFFFFFFFF)
                relocations.append({
                    "va": p, "type": typ, "symbol": sym_name,
                    "resolved": value_w, "addend": addend,
                })
                continue
            else:
                raise LinkError(("unsupported relocation", typ, sym_name))
            struct.pack_into("<I", out, o, w)
            relocations.append({
                "va": p, "type": typ, "symbol": sym_name,
                "resolved": base + addend, "addend": addend,
                "before": before, "after": w,
            })

    require(entry in symbols, ("missing entry symbol", entry))
    require(symbols[entry]["va"] == cave, ("entry is not at cave", entry,
                                            hex(symbols[entry]["va"])))
    require(cave + len(out) <= limit, ("linked image exceeds limit", len(out),
                                       hex(cave + len(out)), hex(limit)))
    return {
        "bin": bytes(out),
        "sections": placed_info,
        "symbols": symbols,
        "relocations": relocations,
        "undef": undef,
        "base": cave,
        "limit": limit,
        "size": len(out),
    }
