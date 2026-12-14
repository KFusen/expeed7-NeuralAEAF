import sys, json, numpy as np
sys.path.insert(0,r"scripts")
import r20_common as C
from PIL import Image, ImageDraw, ImageFont
for split in ("train","val"):
    meta=json.load(open(C.CACHE/split/"meta.json",encoding="utf-8"))
    imgs=np.load(C.CACHE/split/"images_u8.npy",mmap_mode="r")
    picks=[]
    kinds={}
    for i,e in enumerate(meta):
        k=e["kind"]
        kinds.setdefault(k,[]).append(i)
    sel=[]
    for k,idx in kinds.items():
        for j in idx[:2]: sel.append((k,j))
    sheet=Image.new("RGB",(6*384,((len(sel)+5)//6)*(256+14)),(16,16,16))
    d=ImageDraw.Draw(sheet)
    for n,(k,i) in enumerate(sel):
        im=Image.fromarray(np.asarray(imgs[i],np.uint8)).resize((768,512),Image.Resampling.NEAREST)
        dd=ImageDraw.Draw(im)
        for o in meta[i]["objects"]:
            bb=[v*2 for v in o["box"]]
            col={4:(0,255,60),1:(255,170,0),3:(255,0,220)}[o["cls"]]
            dd.rectangle(bb,outline=col,width=2)
        x=(n%6)*384; y=(n//6)*(256+14)
        sheet.paste(im.resize((384,256)),(x,y))
        d.text((x+2,y+257),f"{k} #{i}",fill=(230,230,230))
    p=C.HERE/"work"/f"cache_preview_{split}.png"; sheet.save(p); print(p,len(sel))
