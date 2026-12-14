import struct, sys, re, pickle, os
BIN = r"C:\Users\chyfa\.gemini\antigravity\scratch\z8-311-expeed7-models\selftrain\z8_probe\.re_cache\main-stock.bin"
DATA = open(BIN, "rb").read()
ELF = 0x1635120
hdr = DATA[ELF:ELF+52]
(e_ident, e_type, e_machine, e_version, e_entry, e_phoff, e_shoff, e_flags,
 e_ehsize, e_phentsize, e_phnum, e_shentsize, e_shnum, e_shstrndx) = struct.unpack("<16sHHIIIIIHHHHHH", hdr)

secs = []
for i in range(e_shnum):
    o = ELF + e_shoff + i * 40
    name, typ, flags, addr, offset, size, link, info, align, entsize = struct.unpack("<IIIIIIIIII", DATA[o:o+40])
    secs.append(dict(i=i, name=name, typ=typ, flags=flags, addr=addr, off=offset, size=size,
                     link=link, info=info, align=align, entsize=entsize))
shstr = secs[e_shstrndx]
def cstr(absoff):
    e = DATA.index(b"\0", absoff)
    return DATA[absoff:e].decode('latin1')
for s in secs:
    s['nm'] = cstr(ELF + shstr['off'] + s['name']) if s['name'] else ""
    print(f"[{s['i']:2d}] {s['nm']:28s} type={s['typ']:2d} addr=0x{s['addr']:08X} off=0x{s['off']:X} size=0x{s['size']:X} link={s['link']} entsize={s['entsize']}")

symtab = secs[17]; strtab = secs[18]
strbase = ELF + strtab['off']
strend = strbase + strtab['size']
def strz(off):
    p = strbase + off
    if p >= strend:
        return "<BAD:%x>" % off
    e = DATA.find(b"\0", p, strend)
    if e < 0:
        return "<NONUL:%x>" % off
    return DATA[p:e].decode('latin1', 'replace')

syms = []
n = symtab['size'] // 16
base = ELF + symtab['off']
for i in range(n):
    o = base + i * 16
    nm, val, sz, info, other, shndx = struct.unpack("<IIIBBH", DATA[o:o+16])
    syms.append(dict(i=i, nm=strz(nm) if nm else "", val=val, size=sz,
                     info=info, bind=info >> 4, typ=info & 0xF, other=other, shndx=shndx))
print("nsyms", len(syms))
pickle.dump(dict(secs=secs, syms=syms), open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "elf3.pkl"), "wb"))
for kw in ["Postprocess", "PostProcess", "DecodeBBox", "DecodeBoundingBox", "DetectionOutput", "AnimalDetection",
           "VehicleDetection", "CDNNNetworkInference", "NP2K", "Yolo", "AccessBuffer", "ConvLayer", "getSupportedLayerSize"]:
    hits = [s for s in syms if kw.lower() in s['nm'].lower()]
    print(f"{kw}: {len(hits)}")
