import json
p = "/tmp/r19_partC_out/l2af_parse.json"
d = json.load(open(p))
print(d.get("verdict"), d.get("checks", {}).get("table09_snapshot_patched"),
      d.get("count"), d.get("bytes"))
print([k for k, v in d.get("checks", {}).items() if not v])
