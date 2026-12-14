import re
from csdis import DATA
blobs = {'vehicle':(0x1BB0E30,1042864), 'animal':(0x1CAF7E0,1083248)}
for name,(lo,sz) in blobs.items():
    s=DATA[lo:lo+sz]
    print('==========',name)
    seen=[]
    for m in re.finditer(rb'[ -~]{4,}', s):
        t=m.group().decode('latin1')
        if re.match(r'^layer\d+', t) or t in ('data','conv','pool'):
            seen.append((m.start(), t))
    print('count', len(seen))
    for o,t in seen[:12]: print('  +0x%05X'%o, repr(t))
    print('  ...')
    for o,t in seen[-14:]: print('  +0x%05X'%o, repr(t))
    # last 0x120 bytes hexdump-ish strings
    print('  tail strings:')
    for m in re.finditer(rb'[ -~]{3,}', s[-0x200:]):
        print('   +end-0x%X'%(0x200-m.start()), repr(m.group().decode('latin1')[:80]))
