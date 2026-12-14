import json, pathlib
bench=json.load(open("eval/r20_bench_645.json",encoding="utf-8"))
def info(n):
    p=pathlib.Path("checkpoints")/f"{n}.bin"
    return {"body":str(p),"sha":bench["models"][n]["body_sha256"]}
models={
 "v2":{"recipe":"PCNNP744_V2 baseline","body":"(vendor PCNNP744_V2.BIN body@0x40)","sha":bench["models"]["v2"]["body_sha256"]},
 "s2b":{"recipe":"shipped pcnnp744_s2b.bin baseline","body":"selftrain/sony_research/stage_s2b_npu_distill/pcnnp744_s2b.bin","sha":bench["models"]["s2b"]["body_sha256"]},
}
specs={
 "M_a0100_b0100":("s2b + 0.10*(r20A_final-s2b) + 0.10*(r20C_final-s2b)",0.10),
 "W3_a0200_b0200":("0.60*v2 + 0.20*s2b + 0.20*r20C_final",0.20),
 "W3_a0200_b0100":("0.70*v2 + 0.20*s2b + 0.10*r20C_final",0.10),
 "A384_a0220":("s2b + 0.22*(r20A_s0384-s2b)",0.22),
 "A384_a0300":("s2b + 0.30*(r20A_s0384-s2b)",0.30),
 "AF_a0300":("s2b + 0.30*(r20A_final-s2b)",0.30),
 "A288_a0200":("s2b + 0.20*(r20A_s0288-s2b)",0.20),
 "CF_a0200":("s2b + 0.20*(r20C_final-s2b)",0.20),
}
for n,(rec,a) in specs.items():
    models[n]={"recipe":rec,"alpha":a,**info(n)}
out={"schema":"stage-r20/candidates-v1","init":"pcnnp744_s2b.bin","primary":"M_a0100_b0100","models":models}
json.dump(out,open("eval/r20_candidates.json","w",encoding="utf-8"),indent=2)
print(json.dumps({k:v["recipe"] for k,v in models.items()},indent=2))
