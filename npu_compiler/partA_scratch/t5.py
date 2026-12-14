import struct
from csdis import DATA
ELF=0x1635120
e_shoff=struct.unpack_from('<I',DATA,ELF+0x20)[0]
e_shentsize=struct.unpack_from('<H',DATA,ELF+0x2E)[0]
e_shnum=struct.unpack_from('<H',DATA,ELF+0x30)[0]
e_shstrndx=struct.unpack_from('<H',DATA,ELF+0x32)[0]
print(hex(e_shoff), e_shentsize, e_shnum, e_shstrndx)
for i in range(e_shnum):
    o=ELF+e_shoff+i*40
    f=struct.unpack('<IIIIIIIIII',DATA[o:o+40])
    print(i, [hex(x) for x in f])
