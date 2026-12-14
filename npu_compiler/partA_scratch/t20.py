import re
from csdis import DATA
for k in [b'YUV',b'yuv',b'NV12',b'NV21',b'YUV420',b'YUV422',b'I420',b'Planar',b'planar',b'RGB',b'MONO',b'BAYER',b'Bayer',b'GRAY']:
    s=0; offs=[]
    while True:
        i=DATA.find(k,s)
        if i<0: break
        offs.append(i); s=i+1
        if len(offs)>8: break
    print(k, len(offs), [hex(x) for x in offs])
print()
import struct
from csdis import DATA
lo=0x1CAF7E0
b=DATA[lo:lo+0x180]
for i in range(0x60,0x180,16):
    row=b[i:i+16]
    print(f'+0x{i:03X} ' + ' '.join(f'{x:02x}' for x in row) + '  ' + ''.join(chr(x) if 32<=x<127 else '.' for x in row))
