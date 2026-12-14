import struct
from csdis import DATA, BASE, off
def findq(v):
    b = struct.pack('<Q', v)
    out=[]
    s=0
    while True:
        i = DATA.find(b, s)
        if i<0: break
        out.append(i); s=i+1
    return out
for v in (0x40C91684, 0x40FE73C8, 0x40FE7B84, 0x40FE86F8, 0x40FE74F4, 0x40FE7CB0, 0x40C909A8):
    hs = findq(v)
    print(hex(v), 'qword hits:', [(hex(h), hex(h+BASE)) for h in hs][:20])
