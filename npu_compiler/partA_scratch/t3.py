from csdis import *
for va in (0x440055C8, 0x44405030, 0x44228125, 0x40163376):
    pass
print('d0 const @0x440055C8 =', hex(u64(0x440055C8)), 'bytes', rd(0x440055C8,8).hex())
print('table @0x44 005030 (used by fn 0x40FE76A8):')
for i in range(10):
    print('  ', i, hex(u32(0x44005030+i*4)))
