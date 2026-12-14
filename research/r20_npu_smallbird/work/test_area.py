import sys, numpy as np
sys.path.insert(0,r"scripts")
import r20_common as C, r20_data as D
rows=C.read_jsonl(C.BIRD_HEAD_ROOT/"bird_head_train.jsonl")
neg,_=D._coco_index()
rng=np.random.default_rng(3)
for mode in ("distant_perch","distant_flight","distant_branch","lowlight"):
    areas=[]
    for k in range(12):
        row=rows[k*7]
        got=D.compose_distant(row,100+k,mode,neg[k][1],np.random.default_rng(100+k))
        if got is None: continue
        nat,objs=got
        oc=D._scale_labels(objs)
        b=[o for o in oc if o["cls"]==4]
        if b: areas.append(100*(b[0]["box"][2]-b[0]["box"][0])*(b[0]["box"][3]-b[0]["box"][1])/(384*256))
    print(mode, "areas", [round(a,2) for a in areas])
