import json
d=json.load(open("eval/r20_bench_645.json"))
envs=("1_clean_gull","2_lowlight_gull","3_extremedark_gull","4_blur_gull","5_branch_gull","6_backlit_gull","7_small_gull","8_flying_eagle","9_ferry_scene")
base={e:d["cascade"]["s2b"]["per_env"][e]["pos_avg"] for e in envs}
models=["s2b","M_a0100_b0100","W3_a0200_b0200","A384_a0220","A384_a0300","AF_a0300","W3_a0200_b0100","A288_a0200","CF_a0200"]
print(f"{'model':18s} {'cas':>7s} {'neg':>3s} " + " ".join(f"{e[:6]:>7s}" for e in envs))
for n in models:
    c=d["cascade"][n]
    print(f"{n:18s} {c['score']:7.3f} {c['neg_fp_frames']:3d} " + " ".join(f"{c['per_env'][e]['pos_avg']:7.1f}" for e in envs))
print("\ndeltas vs s2b:")
for n in models[1:]:
    c=d["cascade"][n]
    print(f"{n:18s} " + " ".join(f"{c['per_env'][e]['pos_avg']-base[e]:+6.1f}" for e in envs))
print("\nM_a0100_b0100 vs s2b detail:")
for e in envs:
    a=d["cascade"]["s2b"]["per_env"][e]; b=d["cascade"]["M_a0100_b0100"]["per_env"][e]
    print(f"  {e:18s} pos {a['pos_avg']:6.2f} -> {b['pos_avg']:6.2f}  eye {a['eye']:2d}->{b['eye']:2d} head {a['head']:2d}->{b['head']:2d} body {a['body']:2d}->{b['body']:2d} miss {a['miss']:2d}->{b['miss']:2d}")
print("\nraw:")
for n in models:
    r=d["raw"][n]; print(f"  {n:18s} raw={r['score']:7.3f} pos={r['pos_avg']:6.2f} eye={r['eye_pct']:5.2f} neg={r['neg_fp_frames']}")
