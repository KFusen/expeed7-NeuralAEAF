import hashlib
import json
import pathlib
import sys

d = pathlib.Path(sys.argv[1])
p = (d / "z8_probe_linked.bin").read_bytes()
link = json.loads((d / "z8_probe_link.json").read_text())
asm = json.loads((d / "stage_rel0464_np2k_asm_audit.json").read_text())
lnk = json.loads((d / "stage_rel0464_np2k_link_audit.json").read_text())
print("bytes", len(p))
print("sha", hashlib.sha256(p).hexdigest())
print("spare", lnk["probe"]["spare_bytes"])
print("link_size", link["size"], "link_spare", link.get("spare"))
print("asm", asm.get("full_instructions"), asm["elf"].get("instructions"))
print("asm_status", asm["status"], "link_status", lnk["status"])
print("asm_checks", json.dumps(asm["checks"], sort_keys=True))
print("elf", json.dumps({k: v for k, v in asm["elf"].items()
                         if isinstance(v, (int, str))}, sort_keys=True))
