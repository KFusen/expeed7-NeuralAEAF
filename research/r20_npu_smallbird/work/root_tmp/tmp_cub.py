from PIL import Image, ImageDraw
import pathlib, json, numpy as np
proj=pathlib.Path(r"C:\Users\chyfa\.gemini\antigravity\scratch\z8-311-expeed7-models")
rows=[json.loads(l) for l in open(proj/"selftrain/datasets/bird_head_zoom/bird_head_train.jsonl",encoding="utf-8")]
sel=[r for r in rows if any(t in r["class_name"].lower() for t in ("albatross","tern","frigate","gull"))]
rng=np.random.default_rng(7)
idx=rng.choice(len(sel),12,replace=False)
sheet=Image.new("RGB",(4*320,3*(240+14)),(20,20,20)); d=ImageDraw.Draw(sheet)
for k,i in enumerate(idx):
    r=sel[int(i)]; im=Image.open(proj/r["image_path"]).convert("RGB"); im.thumbnail((320,240))
    x=(k%4)*320; y=(k//4)*(240+14)
    sheet.paste(im,(x+(320-im.size[0])//2,y+(240-im.size[1])//2))
    d.text((x+2,y+241),r["class_name"][:30]+f" {im.size}",fill=(230,230,230))
p=proj/"selftrain/stage_r20_npu_smallbird/work/montage_cub_seabirds.png"; sheet.save(p); print(p)
