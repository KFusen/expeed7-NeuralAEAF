import json
d=json.load(open("eval/r20_screen_all.json"))
for n in ("s2b","A384_a0300","AF_a0200","W3_a0200_b0200"):
    pe=d["raw"][n]["per_env"]["8_flying_eagle"]
    print(n, {k:pe.get(k) for k in ("eye","head","body","miss","eye_pct","pos_avg")})
