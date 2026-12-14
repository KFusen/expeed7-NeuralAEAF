import pathlib

base = pathlib.Path('selftrain/rel_0458_r1/stage_rel0458_r1')
OLD_SHA = '1d4eba240e2d2e9abf8062c9d67b1affe5dbe47bb9cf79161d0ca03e33f20074'
NEW_SHA = '4843c863a7c4d2a533232a1286e214ce75999b4b60931d3052dd7fc28011fe22'

for name in ['pack_r20_clean.py', 'verify_r20_clean_fw.py',
             'r20_clean_final_checks.py', 'r20_clean_partB_el1_wsl_direct.py']:
    p = base / name
    t = p.read_text(encoding='utf-8')
    t = t.replace('130_488', '130_520').replace('130488', '130520')
    t = t.replace('584', '552') if name in ('pack_r20_clean.py', 'verify_r20_clean_fw.py') else t
    t = t.replace(OLD_SHA, NEW_SHA)
    p.write_text(t, encoding='utf-8', newline='')
    print('updated', name)
