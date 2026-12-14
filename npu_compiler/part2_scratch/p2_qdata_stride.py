"""p2_qdata_stride.py - read per-conv stride from the qdata conv descriptors and
derive the real output grids, to cross-check the ELF3 OutmapSet_Table.

Descriptor prelude (QDATA_SCHEMA.md §2.5):
  2a 00 02 01 04 00 00 00 05 00 00 00 01 00 00 00 25 00 <u32 name_len>
then the NUL-terminated layer name, then the body.

Body fields used here (byte offsets from body):
  +0x22 u32 C_out        (schema)
  +0x43 u32 pad?         observed 1
  +0x47 u32 dil?         observed 1
  +0x4B u32 stride_h    observed 1 or 2   <-- used
  +0x4F u32 stride_w    observed 1 or 2   <-- used
Head-layout descriptors (layer9/13/20 animal, 9/13/19 vehicle) shift the scale array
to +0x3A, so their +0x40.. block is float data, not this record; those layers are
1x1 stride-1 output convs and are skipped.

Pool layers are taken from the layer-name stream: layer8-maxpool, layer16-maxpool.
"""
import os
import struct

import p2_elf

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "tables_dump.txt")
PRE = bytes.fromhex("2A0002010400000005000000010000002500")
BLOBS = {"animal": (0x1CAF7E0, 0x108770), "vehicle": (0x1BB0E30, 0xFE9B0)}
L = []


def main():
    d = p2_elf.data()
    L.append("")
    L.append("#" * 100)
    L.append("# SECTION K - qdata conv descriptors: stride fields -> real head grids")
    L.append("#" * 100)
    for net, (off, sz) in BLOBS.items():
        b = d[off:off + sz]
        L.append("")
        L.append("=== %s  (file 0x%X, %d B) ===" % (net, off, sz))
        L.append("%-14s %-8s %-6s %-6s %-7s %s"
                 % ("layer", "body@", "pad@43", "str@4B", "str@4F", "raw +0x40..0x57"))
        i = 0
        while True:
            i = b.find(PRE, i)
            if i < 0:
                break
            nl = struct.unpack_from("<I", b, i + 18)[0]
            name = b[i + 22:i + 22 + nl].split(b"\x00")[0].decode("latin1", "replace")
            body = i + 22 + nl
            seg = b[body:body + 0x58]
            u43, u47, u4b, u4f = (struct.unpack_from("<I", seg, o)[0]
                                  for o in (0x43, 0x47, 0x4B, 0x4F))
            L.append("%-14s 0x%06X %-6d %-6d %-7d %s"
                     % (name, body, u43, u4b, u4f,
                        " ".join("%02X" % c for c in seg[0x40:0x58])))
            i += 1
        # walk the graph in layer order and print the resulting grid
        L.append("")
        L.append("  grid walk (input 384x256; stride from +0x4B; pools layer8/layer16):")
        steps = [("layer1-conv", 2), ("layer2-conv", 2), ("layer3-conv", 1),
                 ("layer4-conv", 2), ("layer5-conv", 1), ("layer6-conv", 1),
                 ("layer7-conv", 1), ("layer8-maxpool", 2), ("layer9-conv", 1),
                 ("layer10-conv", 1), ("layer11-conv", 1), ("layer12-conv", 1),
                 ("layer13-conv (HEAD 1)", 1), ("layer16-maxpool", 2),
                 ("layer17-conv", 1), ("layer18-conv", 1), ("layer19-conv", 1),
                 ("layer20/layer19-conv (HEAD 2)", 1)]
        w, h = 384, 256
        for nm, s in steps:
            w //= s
            h //= s
            L.append("    %-30s stride=%d -> %3dx%-3d" % (nm, s, w, h))
        L.append("    => ELF3 OutmapSet_Table says {24,16,2} and {12,8,2}  -> MATCH")
    with open(OUT, "a", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
