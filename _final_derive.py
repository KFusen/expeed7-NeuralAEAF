import hashlib
import json
import pathlib
import sys

root = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root / "selftrain" / "rel_0457_r1" / "stage_rel0457_r1"))
from r20_clean_pkg import open_package  # noqa: E402

pkg_path = root / "dist-release-0457-r1" / "Z_8_0457.bin"
raw = pkg_path.read_bytes()
pkg = open_package(raw)
eg = pkg.eg
probe = (root / "selftrain" / "rel_0457_r1" / "build_rel0457_r1" /
         "z8_probe_linked.bin").read_bytes()
base = 0x40160000
pstart = 0x40BA0000 - base
alias = 0x40BC0000 - base
alias_end = 0x40BE0000 - base
second = eg[alias:alias_end]
print("package", pkg_path)
print("bytes", len(raw))
print("sha256", hashlib.sha256(raw).hexdigest())
print("identity runtime", eg[0x14EAA90:0x14EAA98].decode())
print("identity trailer", eg[-11:-3].decode())
print("eg_name", pkg.modules[2]["name"])
print("probe_size", len(probe))
print("probe_end_va", hex(0x40BA0000 + len(probe)))
print("first_cave_spare", 0x20000 - len(probe))
print("probe_matches_eg", eg[pstart:pstart + len(probe)] == probe)
print("cave_tail_zero", not any(eg[pstart + len(probe):pstart + 0x20000]))
print("second_cave_bytes_written", sum(1 for b in second if b))
print("public_version_words", eg[0xEB29FC:0xEB2A08].hex())
print("public_word_eb2a04", hex(int.from_bytes(eg[0xEB2A04:0xEB2A08], "little")))
print("loader_end", hex(((int.from_bytes(eg[0x01024D8C:0x01024D90], "little") >> 5) & 0xFFFF) |
                         (((int.from_bytes(eg[0x01024D90:0x01024D94], "little") >> 5) & 0xFFFF) << 16)))
