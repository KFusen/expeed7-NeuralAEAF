import sys, numpy as np
sys.path.insert(0,r"C:\Users\chyfa\.gemini\antigravity\scratch\z8-311-expeed7-models\selftrain\stage_r20_npu_smallbird\scripts")
import r20_common as C, r20_data as D
from PIL import Image
rows=C.read_jsonl(C.BIRD_HEAD_ROOT/"bird_head_train.jsonl")
fly=[r for r in rows if any(t in r["class_name"].lower() for t in D.FLIGHT_TAGS)]
neg,_=D._coco_index()
row=fly[0]
bp=D._bird_patch(row,0.03,np.random.default_rng(1))
patch,crop,p=bp
print("patch",patch.size,"im",Image.open(C.PROJ/row["image_path"]).size, "head",p["head"])
bg=D._background(neg[0][1],np.random.default_rng(2))
canvas,objs=D._paste_patch(bg,patch,crop,p,(100,100),mask="ellipse")
canvas.save("work/dbg_ellipse.png")
canvas2,objs2=D._paste_patch(bg,patch,crop,p,(100,100),mask="rect")
canvas2.save("work/dbg_rect.png")
print("objs",[(o["cls"],[round(v,1) for v in o["box"]]) for o in objs])
