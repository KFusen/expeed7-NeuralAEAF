from PIL import Image
import pathlib
root=pathlib.Path(r"C:\Users\chyfa\.gemini\antigravity\scratch\z8-311-expeed7-models\selftrain\sony_research\stage_s1_bench\frames")
outdir=pathlib.Path(r"C:\Users\chyfa\.gemini\antigravity\scratch\z8-311-expeed7-models\selftrain\stage_r20_npu_smallbird\work")
outdir.mkdir(parents=True,exist_ok=True)
for env in ("7_small_gull","9_ferry_scene"):
    files=sorted((root/env).glob("*.png"))[:60]
    sheet=Image.new("RGB",(6*384,10*(256+14)),(20,20,20))
    from PIL import ImageDraw
    d=ImageDraw.Draw(sheet)
    for i,f in enumerate(files):
        im=Image.open(f).convert("RGB")
        x=(i%6)*384; y=(i//6)*(256+14)
        sheet.paste(im,(x,y))
        d.text((x+3,y+257),f"{env} f{i}",fill=(230,230,230))
    p=outdir/f"montage_{env}.png"
    sheet.save(p); print(p)
