import json, sys
sys.path.insert(0,"scripts")
import r20_report as R
print("const low",R.S2B_PER_ENV_CAS["2_lowlight_gull"],"blur",R.S2B_PER_ENV_CAS["4_blur_gull"])
bench=json.load(open("eval/r20_bench_645.json",encoding="utf-8"))
c=bench["cascade"]["M_a0100_b0100"]["per_env"]
print("low",c["2_lowlight_gull"]["pos_avg"], "compare", c["2_lowlight_gull"]["pos_avg"] >= R.S2B_PER_ENV_CAS["2_lowlight_gull"]-2.0)
print("blur",c["4_blur_gull"]["pos_avg"], "compare", c["4_blur_gull"]["pos_avg"] >= R.S2B_PER_ENV_CAS["4_blur_gull"]-2.0)
