import re
from csdis import DATA
s = DATA
pat = re.compile(rb'[ -~]{4,}')
hits = []
for m in pat.finditer(s):
    t = m.group().decode('latin1')
    if 'NP2K' in t or 'np2k' in t or 'Np2k' in t:
        hits.append((m.start(), t))
print(len(hits))
for o,t in hits[:120]:
    print(hex(o), repr(t[:160]))
