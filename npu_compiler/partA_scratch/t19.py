from csdis import *
b1 = 0x6FAF981CF980
b2 = 0xFE0F9FA0F9FB
print('bitmap1 bits:', [i for i in range(64) if (b1>>i)&1])
print('bitmap2 bits:', [i for i in range(64) if (b2>>i)&1])
print()
print('table @0x4400521C:')
for cmd in range(0x40):
    va = 0x4400521C + cmd*16
    a = u32(va); b = u32(va+4); c = u32(va+8); d = u32(va+12)
    if a or b or c or d:
        print(f'  cmd 0x{cmd:02X}: [{a:#010x} {b:#010x} {c:#010x} {d:#010x}]')
