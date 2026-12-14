import struct
from csdis import *
print('table @0x4167C748, 40 qwords:')
for i in range(40):
    va = 0x4167C748 + i*8
    v = u64(va)
    print(f'  [{i:2d}] 0x{va:X} file 0x{off(va):X} = 0x{v:016X}')
