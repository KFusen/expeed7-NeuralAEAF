import re
from csdis import DATA
lo = 0x1635120+0x43c620
hi = lo+0x4f9b8
s = DATA[lo:hi]
pats = re.compile(rb'[ -~]{4,}')
interesting=[]
for m in pats.finditer(s):
    t=m.group().decode('latin1')
    if any(k in t for k in ('UserInput','Buffer','layer','Detection','output','Output','anchor','Anchor','NMS','nms','postprocess','Postprocess','prob','Prob','box','Box','cls','Class')):
        interesting.append((lo+m.start(), t))
print(len(interesting))
for o,t in interesting[:180]:
    print(hex(o), 'VA 0x%08X'%(0x421f0000+(o-lo)), repr(t[:110]))
