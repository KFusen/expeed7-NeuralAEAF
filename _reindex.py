import pathlib
import re

maps = {
    1000: 1060, 1001: 1061, 1002: 1062, 1003: 1063, 1004: 1064,
    1005: 1065, 1006: 1066, 1007: 1067, 1008: 1068, 1009: 1069,
    1010: 1070, 1011: 1071, 1012: 1072, 1013: 1073, 1014: 1074,
    1015: 1075,
}

p = pathlib.Path('selftrain/rel_0458_r1/stage_rel0458_r1/r20_clean_partB_el1_stub.c')
lines = p.read_text(encoding='utf-8').splitlines()
out = []
for line in lines:
    if 'S_R458_' in line:
        line = re.sub(r'\b(\d{4})u\b',
                      lambda m: str(maps.get(int(m.group(1)), int(m.group(1)))) + 'u',
                      line)
    out.append(line)
p.write_text('\n'.join(out) + '\n', encoding='utf-8', newline='')

p = pathlib.Path('selftrain/rel_0458_r1/stage_rel0458_r1/r20_clean_partB_el1_wsl_direct.py')
lines = p.read_text(encoding='utf-8').splitlines()
out = []
for line in lines:
    if '"r458_' in line:
        line = re.sub(r'(:\s*)(\d{4})(,)',
                      lambda m: m.group(1) + str(maps.get(int(m.group(2)), int(m.group(2)))) + m.group(3),
                      line)
    out.append(line)
p.write_text('\n'.join(out) + '\n', encoding='utf-8', newline='')
print('reindexed')
