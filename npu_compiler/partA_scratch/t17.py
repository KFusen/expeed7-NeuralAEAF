import struct
from csdis import DATA
for name,lo,sz in (('vehicle',0x1BB0E30,1042864),('animal',0x1CAF7E0,1083248)):
    print('====',name)
    b=DATA[lo:lo+0xB0]
    for i in range(0,0xB0,16):
        row=b[i:i+16]
        hx=' '.join(f'{x:02x}' for x in row)
        asc=''.join(chr(x) if 32<=x<127 else '.' for x in row)
        print(f'+0x{i:03X} {hx:<48} {asc}')
    print('u32s at start:', [hex(struct.unpack_from("<I",b,i)[0]) for i in range(0,0x54,4)])
