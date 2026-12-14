import sys, numpy as np
sys.path.insert(0,r"scripts")
import r20_common as C, r20_exact as X, r20_mirror as M
body=X.load_body("s2b")
print("s2b sha",C.sha256_bytes(body),len(body))
m=M.PhysicalMirror(body,device="cpu")
out=m.repack()
print("repack bytes",len(out),"sha",C.sha256_bytes(out),"identical",out==body)
w,b,_=C.unpack_weights(body)
back=C.repack_weights(w,b,body)
print("unpack/repack identical",back==body,"maxdiff",np.abs(w-np.float16(w)).max())
