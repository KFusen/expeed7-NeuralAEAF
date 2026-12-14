import pathlib

p = pathlib.Path('selftrain/rel_0458_r1/stage_rel0458_r1/r20_clean_partB_el1_stub.c')
lines = p.read_text(encoding='utf-8').splitlines()
out = [ln for ln in lines if 'st[108' not in ln]
p.write_text('\n'.join(out) + '\n', encoding='utf-8', newline='')

d = pathlib.Path('selftrain/rel_0458_r1/stage_rel0458_r1/r20_clean_partB_el1_wsl_direct.py')
lines = d.read_text(encoding='utf-8').splitlines()
out = [ln for ln in lines if '"dbg_r458_' not in ln]
d.write_text('\n'.join(out) + '\n', encoding='utf-8', newline='')
print('debug removed')
