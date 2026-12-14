import json
import pathlib

root = pathlib.Path("/mnt/c/Users/chyfa/.gemini/antigravity/scratch/z8-311-expeed7-models")
stage = root / "selftrain/rel_0464_np2k/stage_rel0464_np2k"
build = root / "selftrain/rel_0464_np2k/build_rel0464_np2k"
dist = root / "dist-probe-0464-np2k"

man = json.loads((dist / "MANIFEST.json").read_text())
print("man keys:", sorted(man.keys()))
print("boot_edits:", man.get("boot_edits"), man.get("package", {}).get("boot_edits"))
pa = json.loads((dist / "packer_audit.json").read_text())
print("audit keys:", sorted(pa.keys()))
for k in ("identity", "eg_name", "eg_bytes", "package_bytes", "public_display",
          "boot_edits", "hooks", "cave", "probe"):
    v = pa.get(k)
    print("audit", k, json.dumps(v)[:600] if v is not None else None)
pc = json.loads((stage / "r20_clean_partC_card.json").read_text())
print("partC keys:", sorted(pc.keys()))
print(json.dumps({k: pc[k] for k in pc if k not in ("checks",)}, indent=1)[:3000])
print("partC checks passed/total:", len(pc.get("checks", {})),
      sum(1 for v in pc.get("checks", {}).values() if v is True))
pb = json.loads((stage / "r20_clean_partB_el1.json").read_text())
print("partB keys:", sorted(pb.keys()))
print("partB new checks:", [k for k in pb.get("checks", {}) if k.startswith("r461")])
