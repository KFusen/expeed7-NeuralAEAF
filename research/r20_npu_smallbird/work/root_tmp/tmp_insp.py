from PIL import Image
import pathlib, json
d=pathlib.Path(r"C:\Users\chyfa\.gemini\antigravity\scratch\z8-311-expeed7-models\selftrain\datasets")
for p in ["bird_negatives/cub_bg/00002.png","bird_negatives/coco/000000000139_0.png","bird_negatives/fly/fly-bird_0.png","bird_negatives/fly/fly-bird_1.png","bird_roi/00002.png"]:
    im=Image.open(d/p); print(p, im.size, im.mode)
# rows for gull classes
rows=[json.loads(l) for l in open(d/"bird_head_zoom/bird_head_train.jsonl",encoding="utf-8")]
from collections import Counter
c=Counter(r["class_name"] for r in rows)
print("n rows",len(rows),"classes",len(c))
for k,v in c.items():
    if any(t in k.lower() for t in ("gull","albatross","tern","frigate","pelican","booby","cormorant")):
        print(f"{k:40s} {v}")
