import struct
from csdis import DATA
ELF=0x1635120
# read shstrtab
o=ELF+0x57b8e8
s=DATA[o:o+0xfe]
print(repr(s))
