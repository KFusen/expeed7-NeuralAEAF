import re
from csdis import DATA
def dump(off, n, base=None):
    s=DATA[off:off+n]
    print('=== region', hex(off), 'len', n)
    for m in re.finditer(rb'[ -~]{3,}', s):
        print(f'  +0x{m.start():05X} (off 0x{off+m.start():X}) {m.group().decode("latin1")!r}')
dump(0x1A9EB00, 0x500)
dump(0x1BB0E30, 0x300)
