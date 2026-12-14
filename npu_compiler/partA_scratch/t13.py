import re
from csdis import DATA
lo = 0x1635120+0x43c620+0x2c000
hi = lo+0x2600
s = DATA[lo:hi]
for m in re.finditer(rb'[ -~]{3,}', s):
    print(hex(lo+m.start()), 'VA 0x%08X'%(0x421f0000+(lo-0x1635120-0x43c620)+m.start()), repr(m.group().decode('latin1')[:100]))
