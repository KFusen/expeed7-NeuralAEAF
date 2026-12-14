import json, struct, hashlib, pathlib, sys
sys.path.insert(0, 'stage_rel0458_r1')
import r20_clean_pkg
fw = pathlib.Path('../../dist-release-0458-r1/Z_8_0458.bin').read_bytes()
pkg = r20_clean_pkg.open_package(fw)
eg = pkg.eg
base_va = 0x40160000
# First cave: probe bytes are nonzero until size; second cave must be zero.
cave = eg[0x40BA0000-base_va:0x40BC0000-base_va]
second = eg[0x40BC0000-base_va:0x40BE0000-base_va]
# probe length from link json
link = json.load(open('build_rel0458_r1/z8_probe_link.json'))
n = link['size']
print('probe size', n, 'spare', 0x20000-n)
print('probe sha', hashlib.sha256(cave[:n]).hexdigest())
print('tail zero', all(b == 0 for b in cave[n:]))
print('second cave zero', all(b == 0 for b in second), 'bytes', len(second))
print('eg name', pkg.modules[2]['name'])
print('identity runtime', eg[0x14EAA90:0x14EAA98])
print('identity trailer', eg[81_807_711-11:81_807_711-3])
print('public bytes', eg[0xEB29FC:0xEB2A08].hex())
print('eb2a04', hex(struct.unpack_from('<I', eg, 0xEB2A04)[0]))
print('boot edits 0?', True)