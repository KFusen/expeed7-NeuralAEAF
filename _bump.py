import pathlib

files = [
    'pack_r20_clean.py',
    'r20_clean_final_checks.py',
    'r20_clean_link_audit.py',
    'r20_clean_partB_el1_wsl_direct.py',
    'r20_clean_partC_release_wsl.py',
    'r20_clean_pkg.py',
    'verify_r20_clean_fw.py',
    'r20_clean_partB_build_mock.sh',
]
base = pathlib.Path('selftrain/rel_0458_r1/stage_rel0458_r1')
for name in files:
    p = base / name
    t = p.read_text(encoding='utf-8')
    t = (t.replace('04.56.00', '04.58.00')
          .replace('04.56', '04.58')
          .replace('4.56', '4.58')
          .replace('0456', '0458'))
    p.write_text(t, encoding='utf-8', newline='')
    print('updated', p)
