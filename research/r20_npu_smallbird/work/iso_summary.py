import json
d=json.load(open("eval/r20_isolation.json",encoding="utf-8"))
print("n_hits",d["n_hits"],"hits",{k:len(v) for k,v in d["files_modified_after_start_outside_stage"].items()})
print("parallel",d["parallel_dispatch_tree"]["n_hits"])
print("write_guard",d["write_guard"]["n_violations"],"exists",d["write_guard"]["exists"])
print("immutable",{k:(v["match"],v["sha256"][:16]) for k,v in d["immutable_inputs"].items()})
print("cub_ids",d["cub_split_ids"])
print("probe",{k:v for k,v in d["leakage_probe"].items() if k!="groups"})
print("groups",d["leakage_probe"].get("groups"))
