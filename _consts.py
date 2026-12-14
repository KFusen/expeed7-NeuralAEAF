import pathlib

base = pathlib.Path('selftrain/rel_0458_r1/stage_rel0458_r1')
PROBE_SHA = '1d4eba240e2d2e9abf8062c9d67b1affe5dbe47bb9cf79161d0ca03e33f20074'
PROBE_BYTES = '130_488'
PROBE_SPARE = '584'
INSNS = '15_000'   # replaced after the asm audit

def sub(name, pairs):
    p = base / name
    t = p.read_text(encoding='utf-8')
    for a, b in pairs:
        if a not in t:
            raise SystemExit(f'{name}: missing {a!r}')
        t = t.replace(a, b)
    p.write_text(t, encoding='utf-8', newline='')
    print('updated', name)

sub('pack_r20_clean.py', [
    ('EXPECTED_PROBE_BYTES = 130_840', f'EXPECTED_PROBE_BYTES = {PROBE_BYTES}'),
    ('EXPECTED_PROBE_SHA = \\\n    "1745795828045498f8ff1dbdd5ec18b19557bf49c27e7d86e9cd677a454e7f3a"',
     f'EXPECTED_PROBE_SHA = \\\n    "{PROBE_SHA}"'),
    ('EXPECTED_PROBE_SPARE = 232', f'EXPECTED_PROBE_SPARE = {PROBE_SPARE}'),
    ('EXPECTED_PROBE_INSNS = 15_032', f'EXPECTED_PROBE_INSNS = {INSNS}'),
])
sub('verify_r20_clean_fw.py', [
    ('PROBE_BYTES = 130_840', f'PROBE_BYTES = {PROBE_BYTES}'),
    ('PROBE_SPARE = 232', f'PROBE_SPARE = {PROBE_SPARE}'),
    ('PROBE_INSNS = 15_032', f'PROBE_INSNS = {INSNS}'),
    ('EXPECTED_PROBE_SHA = \\\n    "1745795828045498f8ff1dbdd5ec18b19557bf49c27e7d86e9cd677a454e7f3a"',
     f'EXPECTED_PROBE_SHA = \\\n    "{PROBE_SHA}"'),
])
sub('r20_clean_final_checks.py', [
    ('PROBE_BYTES = 130_840', f'PROBE_BYTES = {PROBE_BYTES}'),
    ('PROBE_SHA = "1745795828045498f8ff1dbdd5ec18b19557bf49c27e7d86e9cd677a454e7f3a"',
     f'PROBE_SHA = "{PROBE_SHA}"'),
    ('PROBE_INSNS = 15_032', f'PROBE_INSNS = {INSNS}'),
])
sub('r20_clean_partB_el1_wsl_direct.py', [
    ('PROD_PROBE_BYTES = 130_840', f'PROD_PROBE_BYTES = {PROBE_BYTES}'),
    ('PROD_PROBE_SHA = "1745795828045498f8ff1dbdd5ec18b19557bf49c27e7d86e9cd677a454e7f3a"',
     f'PROD_PROBE_SHA = "{PROBE_SHA}"'),
])
