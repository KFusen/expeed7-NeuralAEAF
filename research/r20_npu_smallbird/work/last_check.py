import json, pathlib, hashlib
m=json.load(open("r20_npu_metrics.json",encoding="utf-8"))
print("json ok, keys",len(m),"verdict",m["verdict"])
print("deliverables:")
for f in ("r20_npu_metrics.json","r20_npu_report.md"):
    p=pathlib.Path(f); print(" ",f,p.stat().st_size,"bytes")
print("no r20 bin:", not pathlib.Path("pcnnp744_r20.bin").exists())
print("best candidate body sha:",m["candidates"]["M_a0100_b0100"]["body_sha256"])
print("gate pass/fail:",sum(m["gate"].values()),"/",len(m["gate"]))
print("fails:",[k for k,v in m["gate"].items() if not v])
print("leakage:",{g:v["exact_overlap"] for g,v in m["isolation"]["leakage_probe"]["groups"].items()})
print("write guard violations:",m["isolation"]["write_guard"]["n_violations"])
print("attributable protected hits:",m["isolation"]["n_hits_attributable"])
print("s2b cas:",m["candidates"]["s2b"]["cascade"]["score"],"stock:",m["candidates"]["stock"]["cascade"]["score"],"v2:",m["candidates"]["v2"]["cascade"]["score"])
