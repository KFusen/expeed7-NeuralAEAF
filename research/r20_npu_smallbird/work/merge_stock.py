import json, pathlib
main=json.load(open("eval/r20_bench_645.json",encoding="utf-8"))
st=json.load(open("eval/r20_bench_stock.json",encoding="utf-8"))
for k in ("raw","cascade"): main[k]["stock"]=st[k]["stock"]
for k in ("models","rows","frame_verdicts"): main[k]["stock"]=st[k]["stock"]
main.setdefault("rescue_loss_vs_v2",{})["stock"]=st.get("rescue_loss_vs_v2",{}).get("stock")
main["stock_note"]="stock added after the finalist sweep on the identical evaluator"
json.dump(main,open("eval/r20_bench_645_all.json","w",encoding="utf-8"),indent=1)
cub=json.load(open("eval/r20_cub_test.json",encoding="utf-8"))
cs=json.load(open("eval/r20_cub_stock.json",encoding="utf-8"))
cub["raw"]["stock"]=cs["raw"]["stock"]; cub["models"]["stock"]=cs["models"]["stock"]
json.dump(cub,open("eval/r20_cub_all.json","w",encoding="utf-8"),indent=1)
# candidates manifest: add stock
cm=json.load(open("eval/r20_candidates.json",encoding="utf-8"))
cm["models"]["stock"]={"recipe":"Nikon stock pcnnp_744 baseline",
  "body":"repos/expeed7-models/e7_weights/ipu/pcnnp_744_bird.bin (body@0xB0)",
  "sha":main["models"]["stock"]["body_sha256"]}
json.dump(cm,open("eval/r20_candidates.json","w",encoding="utf-8"),indent=2)
print("merged. stock cas",main["cascade"]["stock"]["score"],"cub eye12",cub["raw"]["stock"]["eye_hit12_pct"])
