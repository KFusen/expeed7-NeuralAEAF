import struct
from csdis import DATA, BASE
# 46-entry switch table
va = 0x42228000
off = 0x1635120 + 0x43c620 + (va - 0x421f0000)
print('table off', hex(off))
vals = struct.unpack_from('<46I', DATA, off)
for i,v in enumerate(vals):
    print(f'{i:2d} 0x{v:08X}  {v}')
print()
# pointer to UserInputBuffer string
for target in (0x4221D4D8,):
    b = struct.pack('<I', target)
    s=0; hits=[]
    while True:
        i=DATA.find(b,s)
        if i<0: break
        hits.append(i); s=i+1
    print('u32 refs to', hex(target), [hex(h) for h in hits])
