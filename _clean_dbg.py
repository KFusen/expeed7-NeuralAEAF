import pathlib

p = pathlib.Path('selftrain/rel_0458_r1/stage_rel0458_r1/r20_clean_partB_el1_stub.c')
t = p.read_text(encoding='utf-8')
start = t.index('    st[1016] = get32m(res);')
end = t.index('    st[S_R458_P3_FLAGS] = (flags == 2u)')
t = t[:start] + t[end:]
p.write_text(t, encoding='utf-8', newline='')

d = pathlib.Path('selftrain/rel_0458_r1/stage_rel0458_r1/r20_clean_partB_el1_wsl_direct.py')
s = d.read_text(encoding='utf-8')
s = s.replace('PROD_PROBE_INSNS = 15_032', 'PROD_PROBE_INSNS = 14_955')
old = '''    "dbg_r458_mode": 1016, "dbg_r458_type": 1017,
    "dbg_r458_class": 1018, "dbg_r458_valid": 1019,
    "dbg_r458_score": 1020, "dbg_r458_p3w": 1021,
    "dbg_r458_p4w": 1022,
    "dbg_r458_p3h": 1023, "dbg_r458_p4h": 1024,
    "dbg_r458_p3flag": 1025, "dbg_r458_gy0": 1026,
    "dbg_r458_gy1": 1027, "dbg_r458_l5eye": 1028,
    "dbg_r458_ex": 1029, "dbg_r458_ey": 1030,
    "dbg_r458_stage": 1031,
'''
if old not in s:
    raise SystemExit('driver dbg block not found')
s = s.replace(old, '')
d.write_text(s, encoding='utf-8', newline='')
print('cleaned')
