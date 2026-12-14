import json
import pathlib

root = pathlib.Path("/mnt/c/Users/chyfa/.gemini/antigravity/scratch/z8-311-expeed7-models")
stage = root / "selftrain/rel_0464_np2k/stage_rel0464_np2k"
build = root / "selftrain/rel_0464_np2k/build_rel0464_np2k"
dist = root / "dist-probe-0464-np2k"

man = json.loads((dist / "MANIFEST.json").read_text())
print("== MANIFEST")
for k in ("schema", "stage", "identity", "package", "probe", "hooks", "boot_edits"):
    print(k, json.dumps(man.get(k))[:500])
print("modules", [m["name"] for m in man.get("package_modules", [])] if man.get("package_modules") else "n/a")
print("outputs", json.dumps(man.get("outputs"))[:400])

ver = json.loads((stage / "stage_rel0464_np2k_verify.json").read_text())
print("== VERIFY", ver.get("status"), ver.get("passed"), ver.get("total"))

link = json.loads((build / "z8_probe_link.json").read_text())
print("== LINK", {k: link[k] for k in ("size", "sha256", "undef") if k in link})
aud = json.loads((build / "stage_rel0464_np2k_link_audit.json").read_text())
print("== LINK AUDIT", aud["status"], aud["probe"]["bytes"], aud["probe"]["spare_bytes"],
      aud["probe"]["end_va"], aud["probe"]["second_cave_bytes_written"])
asm = json.loads((build / "stage_rel0464_np2k_asm_audit.json").read_text())
print("== ASM", asm["status"], "insns", asm["elf"]["instructions"],
      "at", asm["elf"]["at_s1e1r_count"], "par", asm["elf"]["par_el1_count"],
      "neon", asm["neon_worker"]["instructions"], asm["neon_worker"]["fp_count"],
      asm["neon_worker"]["sdot_udot_count"])
print("r20 div", asm["r20_geometry_division"]["count"],
      "r19 div", asm["r19_vote_division"]["count"])

pb = json.loads((stage / "r20_clean_partB_el1.json").read_text())
print("== PARTB", pb.get("status"), pb.get("passed"), pb.get("total"))
pc = json.loads((stage / "r20_clean_partC_card.json").read_text())
print("== PARTC", pc.get("status"), pc.get("passed"), pc.get("total"))
for k in ("fsck_exit", "card_entries", "slim_tid", "veto_tid", "p0_warm_false",
          "p0_dup_spawn", "three_core", "cpu_count", "rtos_seconds"):
    if k in pc:
        print(" pc", k, pc[k])
fc = json.loads((stage / "stage_rel0464_np2k_final_checks.json").read_text())
print("== FINAL", fc.get("status"), fc.get("passed"), fc.get("total"))
print("== PROBE sha", link.get("sha256"))
