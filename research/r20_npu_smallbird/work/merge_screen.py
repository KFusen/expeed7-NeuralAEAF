import json, pathlib
files=["eval/r20_screen_all.json","eval/r20_screen_C.json","eval/r20_screen_N.json"]
envs=("5_branch_gull","7_small_gull","8_flying_eagle","9_ferry_scene")
out={"schema":"stage-r20/screen-merged-v1","envs":list(envs),"models":{}}
for f in files:
    d=json.load(open(f,encoding="utf-8"))
    for n,r in d["raw"].items():
        if n in out["models"]: continue
        out["models"][n]={"score":r["score"],"pos_avg":r["pos_avg"],"eye_pct":r["eye_pct"],
                          "neg_fp_frames":r["neg_fp_frames"],
                          "per_env":{e:r["per_env"][e]["pos_avg"] for e in envs}}
json.dump(out,open("eval/r20_screen_merged.json","w",encoding="utf-8"),indent=2)
print("models",len(out["models"]))
