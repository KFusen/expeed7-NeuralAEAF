import json

for p in [
    "build_rel0457_r1/stage_rel0457_r1_link_audit.json",
    "stage_rel0457_r1/r20_clean_partB_el1.json",
    "stage_rel0457_r1/r20_clean_partC_card.json",
    "stage_rel0457_r1/stage_rel0457_r1_verify.json",
    "stage_rel0457_r1/stage_rel0457_r1_final_checks.json",
]:
    d = json.load(open(p))
    checks = d.get("checks", {})
    print(p, d.get("status"), d.get("passed"), d.get("total"), len(checks))
