import pathlib
p=pathlib.Path("scripts/r20_isolation_audit.py"); s=p.read_text(encoding="utf-8")
old='''    # the parallel firmware dispatch owns this tree; count but do not attribute
    parallel = {}
    zp = C.PROJ / "selftrain/z8_probe"
    if zp.exists():
        h = scan(zp, since)
        if h:
            parallel[str(zp)] = h
'''
new='''    # the parallel firmware dispatch owns z8_probe and publishes dist-release-*;
    # count those but do not attribute them to this stage (the write guard below
    # independently proves that no R20 process wrote outside its own tree)
    parallel = {}
    zp = C.PROJ / "selftrain/z8_probe"
    if zp.exists():
        h = scan(zp, since)
        if h:
            parallel[str(zp)] = h
    for d in sorted(C.PROJ.glob("dist-release-*")):
        h = scan(d, since)
        if h:
            parallel[str(d)] = h
    # attributable hits = protected trees this stage could write
    attrib = {k: v for k, v in hits.items() if not any(
        k.startswith(str(d)) for d in sorted(C.PROJ.glob("dist-release-*")))}
'''
assert old in s
s=s.replace(old,new,1)
old2='''        "files_modified_after_start_outside_stage": hits,
        "n_hits": sum(len(v) for v in hits.values()),'''
new2='''        "files_modified_after_start_outside_stage": hits,
        "n_hits": sum(len(v) for v in hits.values()),
        "n_hits_attributable": sum(len(v) for v in attrib.values()),
        "files_modified_attributable": attrib,
        "n_hits_parallel_dispatch": sum(len(v) for v in parallel.values()),'''
assert old2 in s
s=s.replace(old2,new2,1)
old3='''        "n_hits_outside": payload["n_hits"],
        "hits": {k: len(v) for k, v in hits.items()},'''
new3='''        "n_hits_outside": payload["n_hits"],
        "n_hits_attributable": payload["n_hits_attributable"],
        "hits": {k: len(v) for k, v in hits.items()},'''
assert old3 in s
s=s.replace(old3,new3,1)
p.write_text(s,encoding="utf-8")
print("patched isolation")
