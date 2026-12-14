import re
from csdis import DATA
pat = re.compile(rb'[ -~]{4,}')
for m in pat.finditer(DATA):
    t = m.group().decode('latin1')
    if any(k in t for k in ('IPCU','CDNN','NPU','NeuPro','NEUPRO','np2k','NP2K','npu_','Dsp','DSP_')):
        print(hex(m.start()), repr(t[:150]))
