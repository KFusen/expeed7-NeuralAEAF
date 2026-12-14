import sys, numpy as np
sys.path.insert(0,r"C:\Users\chyfa\.gemini\antigravity\scratch\z8-311-expeed7-models\selftrain\stage_r20_npu_smallbird\scripts")
import r20_common as C
wv,bv,_=C.unpack_weights(C.load_container_body(C.V2_BIN,0x40)[0])
ws,bs,_=C.unpack_weights(C.load_container_body(C.S2B_BIN,0)[0])
we,be,_=C.unpack_weights(C.load_container_body(C.PROJ/"selftrain/sony_research/stage_s2b_npu_distill/checkpoints/s2bA_e0.bin",0)[0])
def rep(name,wa,wb,ba,bb):
    d=wa-wb
    frac=np.mean(np.abs(d)>1e-7,axis=(1,2))
    print(f"{name}: |d|max={np.abs(d).max():.4e} mean={np.abs(d).mean():.3e} frac_changed={frac.mean():.3f} blocks_all_changed={np.mean(frac>0.9):.3f} biasmax={np.abs(ba-bb).max():.4e}")
rep("s2bA_e0 - v2",we,wv,be,bv)
rep("s2b(0.12 soup) - v2",ws,wv,bs,bv)
rep("s2bA_e0 - s2b",we,ws,be,bs)
# effective alpha implied
a=(ws-wv)/(we-wv+1e-12)
print("implied alpha median", np.median(a), "mean", np.mean(a[np.abs(we-wv)>1e-6]))
