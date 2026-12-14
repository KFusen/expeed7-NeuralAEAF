import sys
sys.path.insert(0,r"scripts")
import r20_common as C
rows=C.read_jsonl(C.BIRD_HEAD_ROOT/"bird_head_train.jsonl")
names=sorted({r["class_name"] for r in rows})
for n in names:
    if any(t in n.lower() for t in ("eagle","hawk","kite","osprey","vulture","falcon","caracara","buteo","accipiter")):
        print(n, sum(1 for r in rows if r["class_name"]==n))
