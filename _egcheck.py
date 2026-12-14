import sys, pathlib, struct
sys.path.insert(0, 'stage_rel0458_r1')
import r20_clean_pkg
p = r20_clean_pkg.open_package('../../dist-release-0458-r1/Z_8_0458.bin')
eg = p.eg
for va in (0x40E1F854, 0x40DFFC78, 0x40E0EB30):
    print(hex(va), eg[va-0x40160000:va-0x40160000+4].hex())
print('probe', struct.unpack_from('<I', eg, 0x40BA0010-0x40160000)[0])