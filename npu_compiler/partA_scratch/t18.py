from csdis import *
print('table @0x44005140:')
for i in range(8):
    va=0x44005140+i*8
    print(' ', i, hex(u64(va)))
